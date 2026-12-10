from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Literal

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    Header,
    HTTPException,
    Request,
    Response,
    UploadFile,
)
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.security.api_key import (
    has_valid_api_key,
    require_api_key,
    require_spatial_dataset_read_access,
)
from app.spatial.age import growth_model_registry, with_presentation_age
from app.spatial.analysis import build_dataset_analysis
from app.spatial.association import scene_observations
from app.spatial.e57 import E57IngestionError, validate_e57_file
from app.spatial.pipeline import read_status, run_dataset_pipeline, update_status
from app.spatial.sam_prompt import Sam2PromptService
from app.spatial.trees import SpatialRepository

router = APIRouter(
    prefix="/spatial",
    tags=["Spatial intelligence"],
    dependencies=[Depends(require_spatial_dataset_read_access)],
)


class RegisterDataset(BaseModel):
    dataset_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,99}$")
    source_path: str
    max_visualization_points: int = Field(default=750_000, ge=10_000, le=5_000_000)
    original_filename: str | None = Field(default=None, max_length=255)
    expected_sha256: str | None = Field(default=None, pattern=r"^[A-Fa-f0-9]{64}$")
    auto_process: bool = True


class ProcessDatasetRequest(BaseModel):
    max_visualization_points: int = Field(default=750_000, ge=10_000, le=5_000_000)
    expected_sha256: str | None = Field(default=None, pattern=r"^[A-Fa-f0-9]{64}$")
    force: bool = False


class TreeSelection(BaseModel):
    bounds_min_m: list[float] = Field(min_length=3, max_length=3)
    bounds_max_m: list[float] = Field(min_length=3, max_length=3)
    scan_indices: list[int] | None = None
    notes: str | None = Field(default=None, max_length=4000)


class AssistedTreeSelection(BaseModel):
    seed_m: list[float] | None = Field(default=None, min_length=3, max_length=3)
    scan_indices: list[int] | None = None
    max_height_m: float = Field(default=15.0, ge=1.0, le=40.0)
    crown_radius_m: float = Field(default=2.5, ge=0.3, le=8.0)
    image_prompt_id: str | None = Field(default=None, pattern=r"^prompt-[A-Za-z0-9]+$")
    allow_ambiguous: bool = False
    notes: str | None = Field(default=None, max_length=4000)


class ImagePrompt(BaseModel):
    scan_index: int = Field(ge=0)
    face: Literal["f", "r", "b", "l", "u", "d"]
    positive_points_px: list[list[float]] = Field(default_factory=list, max_length=20)
    negative_points_px: list[list[float]] = Field(default_factory=list, max_length=20)
    box_px: list[float] | None = Field(default=None, min_length=4, max_length=4)


class LinkImagePrompt(BaseModel):
    scene_id: str
    prompt_id: str = Field(pattern=r"^prompt-[a-f0-9]{12}$")


class TreeRefinement(BaseModel):
    operation: Literal["add", "remove"]
    center_m: list[float] = Field(min_length=3, max_length=3)
    radius_m: float = Field(default=0.2, ge=0.01, le=5.0)
    scan_indices: list[int] | None = None
    allow_ambiguous: bool = False


class TreeSplit(BaseModel):
    center_m: list[float] = Field(min_length=3, max_length=3)
    radius_m: float = Field(default=0.5, ge=0.01, le=5.0)


class TreeMerge(BaseModel):
    source_tree_ids: list[str] = Field(min_length=1, max_length=20)


class TreeUpdate(BaseModel):
    notes: str | None = Field(default=None, max_length=4000)
    validation_status: (
        Literal[
            "manually_segmented_unverified",
            "assisted_segmentation_unverified",
            "manually_refined_unverified",
            "operator_verified",
            "rejected",
        ]
        | None
    ) = None


class SpeciesAssignment(BaseModel):
    name: str | None = Field(default=None, max_length=200)
    scientific_name: str | None = Field(default=None, max_length=200)
    common_name: str | None = Field(default=None, max_length=200)
    taxonomic_level: Literal["species", "genus", "unknown"] = "unknown"
    identification_method: Literal[
        "manual_visual_assessment",
        "expert_confirmed_identification",
        "verified_aerial_association",
        "unknown",
    ] = "manual_visual_assessment"
    identification_status: Literal["provisional", "confirmed", "unknown"] = "provisional"
    qualitative_confidence: Literal["high", "medium", "low", "not_applicable"] = "low"
    visual_evidence: list[str] = Field(default_factory=list, max_length=20)
    image_references: list[str] = Field(default_factory=list, max_length=20)
    notes: str | None = Field(default=None, max_length=4000)
    verification_status: Literal[
        "unverified", "operator_verified", "field_verified", "unidentified"
    ] = "unverified"
    source: Literal["manual", "field_record", "aerial_association", "unknown"] = "manual"


class HeightRequest(BaseModel):
    base_endpoint_m: list[float] | None = Field(default=None, min_length=3, max_length=3)
    top_endpoint_m: list[float] | None = Field(default=None, min_length=3, max_length=3)
    coverage_reviewed: bool = False


class DiameterRequest(BaseModel):
    height_above_base_m: float | None = Field(default=None, ge=0.1, le=5.0)
    elevation_m: float | None = Field(default=None, allow_inf_nan=False)
    search_sections: bool = False


def repository(request: Request) -> SpatialRepository:
    return request.app.state.spatial_repository


def sam_service(request: Request) -> Sam2PromptService:
    service = getattr(request.app.state, "spatial_sam", None)
    if service is None:
        settings = request.app.state.settings
        service = Sam2PromptService(
            settings.spatial_sam_model_path.resolve(), device=settings.spatial_sam_device
        )
        request.app.state.spatial_sam = service
    return service


def _processing_path(root: Path, dataset_id: str) -> Path:
    return root / "datasets" / dataset_id / "manifests" / "processing-status.json"


def _allowed_source_roots(request: Request) -> list[Path]:
    settings = request.app.state.settings
    roots = [settings.spatial_dataset_root.resolve()]
    extra = getattr(settings, "spatial_allowed_storage_roots", "")
    for item in str(extra).split(","):
        cleaned = item.strip()
        if cleaned:
            candidate = Path(cleaned)
            if candidate.exists():
                roots.append(candidate.resolve())
    return roots


def _run_ingestion(
    spatial_root: Path,
    dataset_id: str,
    source: Path,
    maximum: int,
    original_filename: str | None = None,
    expected_sha256: str | None = None,
) -> None:
    try:
        run_dataset_pipeline(
            spatial_root=spatial_root,
            dataset_id=dataset_id,
            source_path=source,
            max_visualization_points=maximum,
            original_filename=original_filename,
            expected_sha256=expected_sha256,
        )
    except Exception:
        # Failure status and message are persisted inside run_dataset_pipeline.
        pass


@router.get("/datasets")
async def list_datasets(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict[str, Any]:
    datasets = repository(request).list_datasets()
    if has_valid_api_key(request, x_api_key):
        return {"datasets": datasets}
    if x_api_key:
        await require_api_key(request, x_api_key)
    public_ids = request.app.state.settings.spatial_public_dataset_id_values
    return {"datasets": [item for item in datasets if item.get("dataset_id") in public_ids]}


@router.post("/datasets", dependencies=[Depends(require_api_key)], status_code=202)
async def register_dataset(
    body: RegisterDataset,
    background: BackgroundTasks,
    request: Request,
) -> dict[str, Any]:
    allowed_roots = _allowed_source_roots(request)
    raw_source = Path(body.source_path)
    source = raw_source if raw_source.is_absolute() else (allowed_roots[0] / raw_source)
    try:
        source = source.resolve(strict=True)
    except FileNotFoundError:
        raise HTTPException(404, "The E57 source file was not found") from None
    if source.suffix.lower() != ".e57" or not source.is_file():
        raise HTTPException(415, "Only existing E57 files may be registered")
    if not any(source.is_relative_to(root) for root in allowed_roots):
        raise HTTPException(
            403,
            "The E57 source must be inside SPATIAL_DATASET_ROOT or SPATIAL_ALLOWED_STORAGE_ROOTS",
        )
    repo = repository(request)
    output = repo.dataset_path(body.dataset_id)
    if (output / "dataset-manifest.json").exists():
        raise HTTPException(409, "Dataset is already ingested")
    source_dir = output / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    staged = source_dir / "source.e57"
    if not staged.exists():
        try:
            os.link(source, staged)
        except OSError:
            shutil.copy2(source, staged)
    update_status(
        output,
        dataset_id=body.dataset_id,
        status="queued" if body.auto_process else "uploaded",
        stage="queued" if body.auto_process else "uploaded",
        message=(
            "E57 source registered and queued for spatial pipeline execution"
            if body.auto_process
            else "E57 source uploaded and awaiting processing"
        ),
        extra={
            "original_filename": body.original_filename or source.name,
            "max_visualization_points": body.max_visualization_points,
        },
    )
    if body.auto_process:
        background.add_task(
            _run_ingestion,
            request.app.state.settings.spatial_dir,
            body.dataset_id,
            staged,
            body.max_visualization_points,
            body.original_filename or source.name,
            body.expected_sha256,
        )
    return {
        "dataset_id": body.dataset_id,
        "status": "queued" if body.auto_process else "uploaded",
    }


@router.post("/datasets/upload", dependencies=[Depends(require_api_key)], status_code=202)
async def upload_dataset(
    background: BackgroundTasks,
    request: Request,
    dataset_id: str = Form(..., pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,99}$"),
    file: UploadFile = File(...),
    max_visualization_points: int = Form(default=750_000, ge=10_000, le=5_000_000),
    expected_sha256: str | None = Form(default=None),
    auto_process: bool = Form(default=True),
) -> dict[str, Any]:
    settings = request.app.state.settings
    filename = Path(file.filename or "dataset.e57").name
    if Path(filename).suffix.lower() != ".e57":
        raise HTTPException(415, "Only .e57 lidar archives are supported")

    repo = repository(request)
    output = repo.dataset_path(dataset_id)
    if (output / "dataset-manifest.json").exists():
        raise HTTPException(409, "Dataset is already ingested")

    source_dir = output / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    staged = source_dir / "source.e57"
    tmp_path = source_dir / ".source.e57.uploading"
    max_bytes = int(getattr(settings, "spatial_max_upload_size_mb", 5120)) * 1024 * 1024

    digest = hashlib.sha256()
    written = 0
    try:
        with tmp_path.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(413, "Uploaded E57 file exceeds spatial size limit")
                digest.update(chunk)
                out.write(chunk)
        os.replace(tmp_path, staged)
        validate_e57_file(staged)
    except HTTPException:
        tmp_path.unlink(missing_ok=True)
        staged.unlink(missing_ok=True)
        raise
    except E57IngestionError as exc:
        tmp_path.unlink(missing_ok=True)
        staged.unlink(missing_ok=True)
        raise HTTPException(422, str(exc)) from exc

    sha256 = digest.hexdigest()
    if expected_sha256 and sha256.lower() != expected_sha256.strip().lower():
        staged.unlink(missing_ok=True)
        raise HTTPException(422, "Uploaded E57 file checksum does not match expected_sha256")

    status_value = "queued" if auto_process else "uploaded"
    update_status(
        output,
        dataset_id=dataset_id,
        status=status_value,
        stage=status_value,
        message=(
            "E57 source uploaded and queued for processing"
            if auto_process
            else "E57 source uploaded"
        ),
        extra={
            "original_filename": filename,
            "size_bytes": written,
            "fingerprint_sha256": sha256,
            "max_visualization_points": max_visualization_points,
        },
    )
    if auto_process:
        background.add_task(
            _run_ingestion,
            settings.spatial_dir,
            dataset_id,
            staged,
            max_visualization_points,
            filename,
            sha256,
        )
    return {
        "dataset_id": dataset_id,
        "status": status_value,
        "sha256": sha256,
        "size_bytes": written,
        "original_filename": filename,
    }


@router.post("/datasets/{dataset_id}/process", dependencies=[Depends(require_api_key)], status_code=202)
async def process_dataset(
    dataset_id: str,
    background: BackgroundTasks,
    request: Request,
    body: ProcessDatasetRequest | None = None,
) -> dict[str, Any]:
    repo = repository(request)
    try:
        output = repo.dataset_path(dataset_id)
    except ValueError:
        raise HTTPException(404, "Dataset was not found") from None

    source = output / "source" / "source.e57"
    if not source.is_file():
        legacy = output / "source.e57"
        if legacy.is_file():
            source = legacy
        else:
            raise HTTPException(404, "Dataset E57 source file was not found")

    current = read_status(output)
    force = body.force if body else False
    if current and current.get("status") not in {"uploaded", "failed", "ready"} and not force:
        return {"dataset_id": dataset_id, "status": current.get("status")}
    if (output / "dataset-manifest.json").is_file() and not force:
        return {"dataset_id": dataset_id, "status": "ready"}

    max_points = body.max_visualization_points if body else int(
        (current or {}).get("max_visualization_points", 750_000)
    )
    expected_sha256 = body.expected_sha256 if body else None
    original_filename = (current or {}).get("original_filename") or source.name
    update_status(
        output,
        dataset_id=dataset_id,
        status="queued",
        stage="queued",
        message="Spatial processing queued",
        extra={"error": None, "max_visualization_points": max_points},
    )
    background.add_task(
        _run_ingestion,
        request.app.state.settings.spatial_dir,
        dataset_id,
        source,
        max_points,
        original_filename,
        expected_sha256,
    )
    return {"dataset_id": dataset_id, "status": "queued"}


@router.delete("/datasets/{dataset_id}", dependencies=[Depends(require_api_key)], status_code=204)
async def delete_dataset(dataset_id: str, request: Request) -> Response:
    if dataset_id == "site-001":
        raise HTTPException(403, "Built-in baseline dataset cannot be deleted")
    try:
        repository(request).delete_dataset(dataset_id)
        return Response(status_code=204)
    except FileNotFoundError:
        raise HTTPException(404, "Dataset was not found") from None
    except ValueError:
        raise HTTPException(404, "Dataset was not found") from None


@router.get("/datasets/{dataset_id}/status")
async def dataset_status(dataset_id: str, request: Request) -> dict[str, Any]:
    try:
        output = repository(request).dataset_path(dataset_id)
    except ValueError:
        raise HTTPException(404, "Dataset was not found") from None
    current = read_status(output)
    if current is None:
        raise HTTPException(404, "Dataset was not found")
    return current


@router.get("/datasets/{dataset_id}/manifest")
async def dataset_manifest_bundle(dataset_id: str, request: Request) -> dict[str, Any]:
    repo = repository(request)
    try:
        dataset = repo.dataset(dataset_id)
        validation_report = repo.manifest(dataset_id, "validation-report.json")
        point_cloud_manifest = repo.manifest(dataset_id, "point-cloud-manifest.json")
        scene_manifest = repo.manifest(dataset_id, "scene-manifest.json")
        scan_manifest = repo.manifest(dataset_id, "scan-manifest.json")
        status_doc = read_status(repo.dataset_path(dataset_id))
        return {
            "dataset": dataset,
            "processing_status": status_doc,
            "validation": validation_report,
            "point_cloud": point_cloud_manifest,
            "scans": scan_manifest.get("scans", []),
            "scenes": scene_manifest.get("scenes", []),
        }
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, "Dataset manifest was not found") from None


@router.get("/datasets/{dataset_id}/analysis")
async def dataset_analysis(dataset_id: str, request: Request) -> dict[str, Any]:
    repo = repository(request)
    try:
        repo.dataset(dataset_id)
        dataset_dir = repo.dataset_path(dataset_id)
        cached = dataset_dir / "analysis" / "analysis-manifest.json"
        if cached.is_file():
            data = json.loads(cached.read_text(encoding="utf-8"))
            if (
                isinstance(data, dict)
                and data.get("dataset_id") == dataset_id
                and "dataset_analysis" in data
                and "profile" in data
            ):
                return data
        return build_dataset_analysis(
            dataset_dir,
            dataset_id,
            point_cloud_manifest=repo.manifest(dataset_id, "point-cloud-manifest.json"),
            persist=True,
        )
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, "Dataset analysis was not found") from None


@router.get("/datasets/{dataset_id}")
async def get_dataset(dataset_id: str, request: Request) -> dict[str, Any]:
    try:
        return repository(request).dataset(dataset_id)
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, "Dataset was not found") from None


@router.get("/datasets/{dataset_id}/scenes")
async def scenes(dataset_id: str, request: Request) -> dict[str, Any]:
    try:
        return repository(request).manifest(dataset_id, "scene-manifest.json")
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, "Dataset or scene manifest was not found") from None


@router.get("/datasets/{dataset_id}/scenes/{scene_id}/tree-observations")
def tree_observations(dataset_id: str, scene_id: str, request: Request) -> dict[str, Any]:
    try:
        return scene_observations(repository(request), dataset_id, scene_id)
    except (KeyError, FileNotFoundError):
        raise HTTPException(404, "Scene or required E57 assets were not found") from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/datasets/{dataset_id}/point-cloud")
async def point_cloud(dataset_id: str, request: Request) -> dict[str, Any]:
    try:
        return repository(request).manifest(dataset_id, "point-cloud-manifest.json")
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, "Dataset or point cloud was not found") from None


@router.get("/datasets/{dataset_id}/validation")
async def validation(dataset_id: str, request: Request) -> dict[str, Any]:
    try:
        return repository(request).manifest(dataset_id, "validation-report.json")
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, "Dataset validation was not found") from None


@router.get("/datasets/{dataset_id}/trees")
async def trees(
    dataset_id: str,
    request: Request,
    species: str | None = None,
    age_available: bool | None = None,
    sort_by: Literal["tree_id", "species", "height", "age"] = "tree_id",
    descending: bool = False,
) -> dict[str, Any]:
    try:
        repo = repository(request)
        repo.dataset(dataset_id)
        profile_id = repo.dataset_profile_id(dataset_id)
        records = repo.trees(dataset_id)
        if species:
            wanted = species.casefold()
            records = [
                tree
                for tree in records
                if (tree.get("species", {}).get("scientific_name") or "").casefold()
                == wanted
            ]
        if age_available is not None:
            records = [
                tree
                for tree in records
                if (tree.get("age", {}).get("value_years") is not None) == age_available
            ]
        key = {
            "tree_id": lambda tree: tree["tree_id"],
            "species": lambda tree: tree.get("species", {}).get("scientific_name") or "",
            "height": lambda tree: tree.get("measurements", {})
            .get("height", {})
            .get("value_m")
            or -1,
            "age": lambda tree: tree.get("age", {}).get("value_years") or -1,
        }[sort_by]
        return {
            "trees": [
                with_presentation_age(dataset_id, tree, profile_id=profile_id)
                for tree in sorted(records, key=key, reverse=descending)
            ],
        }
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, "Dataset was not found") from None


@router.get("/datasets/{dataset_id}/tree-instances-preview")
async def tree_instances_preview(dataset_id: str, request: Request) -> dict[str, Any]:
    try:
        return repository(request).preview_instances(dataset_id)
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, "Dataset or tree memberships were not found") from None


@router.get("/datasets/{dataset_id}/sam-status")
async def sam_status(dataset_id: str, request: Request) -> dict[str, Any]:
    try:
        repository(request).dataset(dataset_id)
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, "Dataset was not found") from None
    service = sam_service(request)
    return {
        "available": service.available(),
        "model": service.model_path.name,
        "device": service.device,
        "purpose": "prompted operator assistance on original E57 cubemap images",
    }


@router.post("/datasets/{dataset_id}/image-prompts", dependencies=[Depends(require_api_key)])
async def create_image_prompt(
    dataset_id: str, body: ImagePrompt, request: Request
) -> dict[str, Any]:
    try:
        return sam_service(request).prompt(
            repository(request).dataset_path(dataset_id), **body.model_dump()
        )
    except FileNotFoundError:
        raise HTTPException(404, "Dataset was not found") from None
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/datasets/{dataset_id}/image-prompts/{prompt_id}/preview")
async def image_prompt_preview(dataset_id: str, prompt_id: str, request: Request) -> Response:
    try:
        dataset = repository(request).dataset_path(dataset_id)
        if not prompt_id.startswith("prompt-") or not prompt_id[7:].isalnum():
            raise ValueError("Invalid prompt id")
        path = dataset / "segmentation-prompts" / f"{prompt_id}.jpg"
        if not path.is_file():
            raise FileNotFoundError(path)
        return FileResponse(path, media_type="image/jpeg")
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, "Image prompt preview was not found") from None


@router.get("/datasets/{dataset_id}/export")
async def export_tree_data(dataset_id: str, request: Request) -> dict[str, Any]:
    try:
        repo = repository(request)
        dataset = repo.dataset(dataset_id)
        profile_id = repo.dataset_profile_id(dataset_id)
        return {
            "schema_version": "3.0.0",
            "dataset": dataset,
            "trees": [
                with_presentation_age(dataset_id, tree, profile_id=profile_id)
                for tree in repo.trees(dataset_id)
            ],
        }
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, "Dataset was not found") from None


@router.post("/datasets/{dataset_id}/trees", dependencies=[Depends(require_api_key)])
async def create_tree(dataset_id: str, body: TreeSelection, request: Request) -> dict[str, Any]:
    try:
        return repository(request).create_tree(
            dataset_id,
            bounds_min=body.bounds_min_m,
            bounds_max=body.bounds_max_m,
            scan_indices=body.scan_indices,
            notes=body.notes,
        )
    except FileNotFoundError:
        raise HTTPException(404, "Dataset was not found") from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post(
    "/datasets/{dataset_id}/trees/assisted-segmentation",
    dependencies=[Depends(require_api_key)],
)
async def create_segmented_tree(
    dataset_id: str, body: AssistedTreeSelection, request: Request
) -> dict[str, Any]:
    try:
        return repository(request).create_segmented_tree(dataset_id, **body.model_dump())
    except FileNotFoundError:
        raise HTTPException(404, "Dataset or image prompt was not found") from None
    except ValueError as exc:
        status = (
            409
            if any(
                message in str(exc)
                for message in ("overlaps existing", "cross-station duplicate", "already linked")
            )
            else 422
        )
        raise HTTPException(status, str(exc)) from exc


@router.get("/datasets/{dataset_id}/trees/{tree_id}")
async def get_tree(dataset_id: str, tree_id: str, request: Request) -> dict[str, Any]:
    try:
        repo = repository(request)
        return with_presentation_age(
            dataset_id,
            repo.tree(dataset_id, tree_id),
            profile_id=repo.dataset_profile_id(dataset_id),
        )
    except (KeyError, FileNotFoundError, ValueError):
        raise HTTPException(404, "Tree was not found") from None


@router.post(
    "/datasets/{dataset_id}/trees/{tree_id}/image-observations",
    dependencies=[Depends(require_api_key)],
)
def link_image_observation(
    dataset_id: str, tree_id: str, body: LinkImagePrompt, request: Request
) -> dict[str, Any]:
    repo = repository(request)
    try:
        repo.tree(dataset_id, tree_id)
        checked = scene_observations(
            repo, dataset_id, body.scene_id, candidate_prompt=body.prompt_id
        )
        accepted = checked["observations"]
        if len(accepted) != 1 or accepted[0]["tree_id"] != tree_id:
            raise HTTPException(409, "The mask lacks unique visible E57 support for this tree")
        repo.link_image_observation(dataset_id, accepted[0])
        return accepted[0]
    except (KeyError, FileNotFoundError):
        raise HTTPException(404, "Tree, scene, or prompt was not found") from None
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.patch("/datasets/{dataset_id}/trees/{tree_id}", dependencies=[Depends(require_api_key)])
async def update_tree(
    dataset_id: str, tree_id: str, body: TreeUpdate, request: Request
) -> dict[str, Any]:
    changes = body.model_dump(exclude_none=True)
    try:
        return repository(request).update_tree(dataset_id, tree_id, changes)
    except KeyError:
        raise HTTPException(404, "Tree was not found") from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post(
    "/datasets/{dataset_id}/trees/{tree_id}/refine", dependencies=[Depends(require_api_key)]
)
async def refine_tree(
    dataset_id: str, tree_id: str, body: TreeRefinement, request: Request
) -> dict[str, Any]:
    try:
        return repository(request).refine_tree(dataset_id, tree_id, **body.model_dump())
    except KeyError:
        raise HTTPException(404, "Tree was not found") from None
    except ValueError as exc:
        raise HTTPException(409 if "assigned" in str(exc) else 422, str(exc)) from exc


@router.post(
    "/datasets/{dataset_id}/trees/{tree_id}/split", dependencies=[Depends(require_api_key)]
)
async def split_tree(
    dataset_id: str, tree_id: str, body: TreeSplit, request: Request
) -> dict[str, Any]:
    try:
        original, created = repository(request).split_tree(dataset_id, tree_id, **body.model_dump())
        return {"original": original, "created": created}
    except KeyError:
        raise HTTPException(404, "Tree was not found") from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post(
    "/datasets/{dataset_id}/trees/{tree_id}/merge", dependencies=[Depends(require_api_key)]
)
async def merge_trees(
    dataset_id: str, tree_id: str, body: TreeMerge, request: Request
) -> dict[str, Any]:
    try:
        return repository(request).merge_trees(dataset_id, tree_id, body.source_tree_ids)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.delete("/datasets/{dataset_id}/trees/{tree_id}", dependencies=[Depends(require_api_key)])
async def remove_tree(dataset_id: str, tree_id: str, request: Request) -> dict[str, Any]:
    try:
        return repository(request).remove_tree(dataset_id, tree_id)
    except KeyError:
        raise HTTPException(404, "Tree was not found") from None


@router.post(
    "/datasets/{dataset_id}/trees/{tree_id}/measure-height", dependencies=[Depends(require_api_key)]
)
async def measure_height(
    dataset_id: str, tree_id: str, body: HeightRequest, request: Request
) -> dict[str, Any]:
    try:
        return repository(request).measure_height(
            dataset_id,
            tree_id,
            base=body.base_endpoint_m,
            top=body.top_endpoint_m,
            coverage_reviewed=body.coverage_reviewed,
        )
    except KeyError:
        raise HTTPException(404, "Tree was not found") from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post(
    "/datasets/{dataset_id}/trees/{tree_id}/measure-diameter",
    dependencies=[Depends(require_api_key)],
)
def measure_diameter(
    dataset_id: str, tree_id: str, body: DiameterRequest, request: Request
) -> dict[str, Any]:
    try:
        return repository(request).measure_diameter(
            dataset_id,
            tree_id,
            height_above_base_m=body.height_above_base_m,
            elevation_m=body.elevation_m,
            search_sections=body.search_sections,
        )
    except KeyError:
        raise HTTPException(404, "Tree was not found") from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.put(
    "/datasets/{dataset_id}/trees/{tree_id}/species", dependencies=[Depends(require_api_key)]
)
async def assign_species(
    dataset_id: str, tree_id: str, body: SpeciesAssignment, request: Request
) -> dict[str, Any]:
    try:
        assignment = body.model_dump(exclude={"name", "source"})
        assignment["scientific_name"] = body.scientific_name or body.name
        if not assignment["scientific_name"]:
            assignment.update(
                taxonomic_level="unknown",
                identification_method="unknown",
                identification_status="unknown",
                qualitative_confidence="not_applicable",
                verification_status="unidentified",
            )
        return repository(request).assign_species(
            dataset_id, tree_id, source=body.source, assignment=assignment
        )
    except KeyError:
        raise HTTPException(404, "Tree was not found") from None


@router.post("/datasets/{dataset_id}/trees/{tree_id}/age", dependencies=[Depends(require_api_key)])
async def approximate_age(dataset_id: str, tree_id: str, request: Request) -> dict[str, Any]:
    try:
        return repository(request).recalculate_age(dataset_id, tree_id)
    except KeyError:
        raise HTTPException(404, "Tree was not found") from None


@router.get("/growth-models")
async def growth_model_list() -> dict[str, Any]:
    return {"models": growth_model_registry.list_models()}


@router.get("/species-taxonomy")
async def species_taxonomy() -> dict[str, Any]:
    return {
        "taxa": [
            {
                "scientific_name": "Avicennia spp.",
                "level": "genus",
                "common_name": None,
            },
            {
                "scientific_name": "Bruguiera spp.",
                "level": "genus",
                "common_name": None,
            },
            {
                "scientific_name": "Ceriops spp.",
                "level": "genus",
                "common_name": None,
            },
            {"scientific_name": "Nypa fruticans", "level": "species", "common_name": "Nipa palm"},
            {
                "scientific_name": "Rhizophora spp.",
                "level": "genus",
                "common_name": None,
            },
            {
                "scientific_name": "Sonneratia spp.",
                "level": "genus",
                "common_name": None,
            },
        ],
        "source": (
            "Genus-level classes embedded in the existing aerial model; terrestrial use "
            "is manual only."
        ),
    }
