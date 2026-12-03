from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app.security.api_key import require_api_key
from app.spatial.e57 import ingest
from app.spatial.trees import GrowthModelRegistry, SpatialRepository

router = APIRouter(prefix="/spatial", tags=["Spatial intelligence"])
growth_models = GrowthModelRegistry()


class RegisterDataset(BaseModel):
    dataset_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,99}$")
    source_path: str
    max_visualization_points: int = Field(default=750_000, ge=10_000, le=5_000_000)


class TreeSelection(BaseModel):
    bounds_min_m: list[float] = Field(min_length=3, max_length=3)
    bounds_max_m: list[float] = Field(min_length=3, max_length=3)
    scan_indices: list[int] | None = None
    notes: str | None = Field(default=None, max_length=4000)


class TreeUpdate(BaseModel):
    notes: str | None = Field(default=None, max_length=4000)
    validation_status: (
        Literal[
            "manually_segmented_unverified",
            "operator_verified",
            "rejected",
        ]
        | None
    ) = None


class SpeciesAssignment(BaseModel):
    name: str | None = Field(default=None, max_length=200)
    source: Literal["manual", "field_record", "aerial_association"] = "manual"


class HeightRequest(BaseModel):
    base_endpoint_m: list[float] | None = Field(default=None, min_length=3, max_length=3)
    top_endpoint_m: list[float] | None = Field(default=None, min_length=3, max_length=3)


class DiameterRequest(BaseModel):
    height_above_base_m: float = Field(default=1.3, ge=0.1, le=5.0)


def repository(request: Request) -> SpatialRepository:
    return SpatialRepository(request.app.state.settings.spatial_dir)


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
async def trees(dataset_id: str, request: Request) -> dict[str, Any]:
    try:
        repository(request).dataset(dataset_id)
        return {"trees": repository(request).trees(dataset_id)}
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, "Dataset was not found") from None


@router.get("/datasets/{dataset_id}/export")
async def export_tree_data(dataset_id: str, request: Request) -> dict[str, Any]:
    try:
        dataset = repository(request).dataset(dataset_id)
        return {
            "schema_version": "1.0.0",
            "dataset": dataset,
            "trees": repository(request).trees(dataset_id),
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


@router.get("/datasets/{dataset_id}/trees/{tree_id}")
async def get_tree(dataset_id: str, tree_id: str, request: Request) -> dict[str, Any]:
    try:
        return repository(request).tree(dataset_id, tree_id)
    except (KeyError, FileNotFoundError, ValueError):
        raise HTTPException(404, "Tree was not found") from None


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
        )
    except KeyError:
        raise HTTPException(404, "Tree was not found") from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post(
    "/datasets/{dataset_id}/trees/{tree_id}/measure-diameter",
    dependencies=[Depends(require_api_key)],
)
async def measure_diameter(
    dataset_id: str, tree_id: str, body: DiameterRequest, request: Request
) -> dict[str, Any]:
    try:
        return repository(request).measure_diameter(
            dataset_id,
            tree_id,
            height_above_base_m=body.height_above_base_m,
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
        return repository(request).assign_species(dataset_id, tree_id, body.name, body.source)
    except KeyError:
        raise HTTPException(404, "Tree was not found") from None


@router.post("/datasets/{dataset_id}/trees/{tree_id}/age", dependencies=[Depends(require_api_key)])
async def approximate_age(dataset_id: str, tree_id: str, request: Request) -> dict[str, Any]:
    try:
        tree = repository(request).tree(dataset_id, tree_id)
    except KeyError:
        raise HTTPException(404, "Tree was not found") from None
    return growth_models.estimate(tree["species"]["name"], tree["measurements"])


@router.get("/growth-models")
async def growth_model_list() -> dict[str, Any]:
    return {"models": growth_models.list_models()}
