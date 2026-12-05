from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.security.api_key import require_api_key
from app.spatial.age import growth_model_registry, with_presentation_age
from app.spatial.association import scene_observations
from app.spatial.e57 import ingest
from app.spatial.sam_prompt import Sam2PromptService
from app.spatial.trees import SpatialRepository

router = APIRouter(prefix="/spatial", tags=["Spatial intelligence"])


class RegisterDataset(BaseModel):
    dataset_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,99}$")
    source_path: str
    max_visualization_points: int = Field(default=750_000, ge=10_000, le=5_000_000)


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
    return root / dataset_id / "processing-status.json"


def _write_status(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _run_ingestion(source: Path, output: Path, maximum: int) -> None:
    status = output / "processing-status.json"
    _write_status(status, {"status": "running", "source": str(source)})
    try:
        result = ingest(source, output, max_visualization_points=maximum)
        _write_status(status, {"status": "completed", "result": result})
    except Exception as exc:
        _write_status(status, {"status": "failed", "error": str(exc)})


@router.get("/datasets")
async def list_datasets(request: Request) -> dict[str, Any]:
    return {"datasets": repository(request).list_datasets()}


@router.post("/datasets", dependencies=[Depends(require_api_key)], status_code=202)
async def register_dataset(
    body: RegisterDataset,
    background: BackgroundTasks,
    request: Request,
) -> dict[str, Any]:
    settings = request.app.state.settings
    root = settings.spatial_dataset_root.resolve(strict=True)
    source = Path(body.source_path)
    if not source.is_absolute():
        source = root / source
    source = source.resolve(strict=True)
    if source.suffix.lower() != ".e57" or not source.is_file():
        raise HTTPException(415, "Only existing E57 files may be registered")
    if not source.is_relative_to(root):
        raise HTTPException(403, "The E57 source must be inside SPATIAL_DATASET_ROOT")
    output = repository(request).dataset_path(body.dataset_id)
    if (output / "dataset-manifest.json").exists():
        raise HTTPException(409, "Dataset is already ingested")
    background.add_task(_run_ingestion, source, output, body.max_visualization_points)
    return {"dataset_id": body.dataset_id, "status": "queued"}


@router.get("/datasets/{dataset_id}/status")
async def dataset_status(dataset_id: str, request: Request) -> dict[str, Any]:
    path = _processing_path(request.app.state.settings.spatial_dir, dataset_id)
    if not path.exists():
        manifest = repository(request).dataset_path(dataset_id) / "dataset-manifest.json"
        if manifest.exists():
            return {"status": "completed"}
        raise HTTPException(404, "Dataset was not found")
    return json.loads(path.read_text(encoding="utf-8"))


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
        repository(request).dataset(dataset_id)
        records = repository(request).trees(dataset_id)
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
                with_presentation_age(dataset_id, tree)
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
        dataset = repository(request).dataset(dataset_id)
        return {
            "schema_version": "3.0.0",
            "dataset": dataset,
            "trees": [
                with_presentation_age(dataset_id, tree)
                for tree in repository(request).trees(dataset_id)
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
        return with_presentation_age(dataset_id, repository(request).tree(dataset_id, tree_id))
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
