from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MANIFEST_SCHEMA_VERSION = "1.0.0"


def utc_now() -> datetime:
    return datetime.now(UTC)


class ContractModel(BaseModel):
    """Strict base for persisted spatial contracts."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class SpatialJobStatus(StrEnum):
    """Status values that map without translation to Laravel processing jobs."""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class StageStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    BLOCKED = "blocked"
    SKIPPED = "skipped"
    CANCELLED = "cancelled"


class SpatialStage(StrEnum):
    INVENTORY = "inventory"
    RAW_DECODE = "raw_decode"
    CAMERA_CALIBRATION = "camera_calibration"
    VIEW_GENERATION = "view_generation"
    SPARSE_RECONSTRUCTION = "sparse_reconstruction"
    SCALE_ALIGNMENT = "scale_alignment"
    DENSE_RECONSTRUCTION = "dense_reconstruction"
    SCENE_NORMALIZATION = "scene_normalization"
    TREE_SEGMENTATION = "tree_segmentation"
    STRUCTURAL_MEASUREMENT = "structural_measurement"
    SPECIES_FUSION = "species_fusion"
    AGE_ESTIMATION = "age_estimation"
    VISUALIZATION = "visualization"
    PUBLISH = "publish"
    # Direct E57 stages. The older reconstruction stages remain for loading and
    # resuming legacy DNG manifests, but are not used for new E57 datasets.
    E57_INGESTION = "e57_ingestion"
    PANORAMA_EXTRACTION = "panorama_extraction"
    POINT_CLOUD_PROCESSING = "point_cloud_processing"


DEFAULT_STAGE_ORDER: tuple[SpatialStage, ...] = tuple(
    stage
    for stage in SpatialStage
    if stage
    not in {
        SpatialStage.E57_INGESTION,
        SpatialStage.PANORAMA_EXTRACTION,
        SpatialStage.POINT_CLOUD_PROCESSING,
    }
)

DEFAULT_STAGE_DEPENDENCIES: dict[SpatialStage, tuple[SpatialStage, ...]] = {
    SpatialStage.INVENTORY: (),
    SpatialStage.RAW_DECODE: (SpatialStage.INVENTORY,),
    SpatialStage.CAMERA_CALIBRATION: (SpatialStage.RAW_DECODE,),
    SpatialStage.VIEW_GENERATION: (SpatialStage.CAMERA_CALIBRATION,),
    SpatialStage.SPARSE_RECONSTRUCTION: (SpatialStage.VIEW_GENERATION,),
    SpatialStage.SCALE_ALIGNMENT: (SpatialStage.SPARSE_RECONSTRUCTION,),
    SpatialStage.DENSE_RECONSTRUCTION: (SpatialStage.SCALE_ALIGNMENT,),
    SpatialStage.SCENE_NORMALIZATION: (SpatialStage.DENSE_RECONSTRUCTION,),
    SpatialStage.TREE_SEGMENTATION: (SpatialStage.SCENE_NORMALIZATION,),
    SpatialStage.STRUCTURAL_MEASUREMENT: (SpatialStage.TREE_SEGMENTATION,),
    SpatialStage.SPECIES_FUSION: (SpatialStage.TREE_SEGMENTATION,),
    SpatialStage.AGE_ESTIMATION: (
        SpatialStage.STRUCTURAL_MEASUREMENT,
        SpatialStage.SPECIES_FUSION,
    ),
    SpatialStage.VISUALIZATION: (
        SpatialStage.TREE_SEGMENTATION,
        SpatialStage.STRUCTURAL_MEASUREMENT,
    ),
    SpatialStage.PUBLISH: (SpatialStage.VISUALIZATION,),
}

E57_STAGE_ORDER: tuple[SpatialStage, ...] = (
    SpatialStage.INVENTORY,
    SpatialStage.E57_INGESTION,
    SpatialStage.PANORAMA_EXTRACTION,
    SpatialStage.POINT_CLOUD_PROCESSING,
    SpatialStage.TREE_SEGMENTATION,
    SpatialStage.STRUCTURAL_MEASUREMENT,
    SpatialStage.SPECIES_FUSION,
    SpatialStage.AGE_ESTIMATION,
    SpatialStage.VISUALIZATION,
    SpatialStage.PUBLISH,
)

E57_STAGE_DEPENDENCIES: dict[SpatialStage, tuple[SpatialStage, ...]] = {
    SpatialStage.INVENTORY: (),
    SpatialStage.E57_INGESTION: (SpatialStage.INVENTORY,),
    SpatialStage.PANORAMA_EXTRACTION: (SpatialStage.E57_INGESTION,),
    SpatialStage.POINT_CLOUD_PROCESSING: (SpatialStage.E57_INGESTION,),
    SpatialStage.TREE_SEGMENTATION: (SpatialStage.POINT_CLOUD_PROCESSING,),
    SpatialStage.STRUCTURAL_MEASUREMENT: (SpatialStage.TREE_SEGMENTATION,),
    SpatialStage.SPECIES_FUSION: (SpatialStage.TREE_SEGMENTATION,),
    SpatialStage.AGE_ESTIMATION: (
        SpatialStage.STRUCTURAL_MEASUREMENT,
        SpatialStage.SPECIES_FUSION,
    ),
    SpatialStage.VISUALIZATION: (
        SpatialStage.PANORAMA_EXTRACTION,
        SpatialStage.POINT_CLOUD_PROCESSING,
    ),
    SpatialStage.PUBLISH: (SpatialStage.VISUALIZATION,),
}


class InputAsset(ContractModel):
    asset_id: str = Field(min_length=1, max_length=200)
    uri: str = Field(min_length=1, max_length=4096)
    file_name: str = Field(min_length=1, max_length=255)
    media_type: str = Field(min_length=1, max_length=150)
    size_bytes: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    metadata: dict[str, Any] = Field(default_factory=dict)


class CoordinateReference(ContractModel):
    """Definition of one named frame used by an artifact."""

    frame_id: str = Field(min_length=1, max_length=100)
    kind: Literal[
        "reconstruction",
        "local_enu",
        "projected",
        "geographic",
        "ecef",
        "camera",
        "gltf",
    ]
    axis_order: tuple[str, str, str]
    linear_unit: Literal["meter", "unscaled", "mixed_degrees_meters"]
    epsg: int | None = Field(default=None, gt=0)
    origin_longitude_deg: float | None = Field(default=None, ge=-180.0, le=180.0)
    origin_latitude_deg: float | None = Field(default=None, ge=-90.0, le=90.0)
    origin_ellipsoidal_height_m: float | None = None
    scale_status: Literal["unscaled", "metric", "georeferenced"]
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_units_and_epsg(self) -> CoordinateReference:
        if self.kind == "geographic" and self.linear_unit != "mixed_degrees_meters":
            raise ValueError("A geographic frame must declare mixed degree/degree/meter units")
        if (
            self.kind != "geographic"
            and self.scale_status == "unscaled"
            and self.linear_unit != "unscaled"
        ):
            raise ValueError("An unscaled frame must use the 'unscaled' linear unit")
        if (
            self.kind != "geographic"
            and self.scale_status != "unscaled"
            and self.linear_unit != "meter"
        ):
            raise ValueError("Metric and georeferenced frames must use meters")
        if self.kind in {"projected", "geographic", "ecef"} and self.epsg is None:
            raise ValueError("An EPSG code is required for a geospatial frame")
        return self


class TransformRecord(ContractModel):
    """Homogeneous transform using p_target = T_target_from_source @ p_source."""

    transform_id: str = Field(min_length=1, max_length=150)
    source_frame_id: str = Field(min_length=1, max_length=100)
    target_frame_id: str = Field(min_length=1, max_length=100)
    matrix_4x4_row_major: tuple[float, ...]
    method: str = Field(min_length=1, max_length=150)
    rms_residual_m: float | None = Field(default=None, ge=0.0)
    control_count: int | None = Field(default=None, ge=0)

    @field_validator("matrix_4x4_row_major")
    @classmethod
    def validate_matrix_size(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        if len(value) != 16:
            raise ValueError("matrix_4x4_row_major must contain exactly 16 values")
        return value


class ArtifactRef(ContractModel):
    artifact_id: str = Field(min_length=1, max_length=200)
    kind: str = Field(min_length=1, max_length=100)
    uri: str = Field(min_length=1, max_length=4096)
    media_type: str = Field(min_length=1, max_length=150)
    size_bytes: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    producer_stage: SpatialStage
    coordinate_frame_id: str | None = Field(default=None, max_length=100)
    created_at: datetime = Field(default_factory=utc_now)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ErrorRecord(ContractModel):
    code: str = Field(pattern=r"^SPATIAL_[A-Z0-9_]+$")
    message: str = Field(min_length=1, max_length=2000)
    stage: SpatialStage
    retryable: bool
    occurred_at: datetime = Field(default_factory=utc_now)
    details: dict[str, Any] = Field(default_factory=dict)
    log_uri: str | None = Field(default=None, max_length=4096)


class ToolRecord(ContractModel):
    name: str = Field(min_length=1, max_length=100)
    version: str = Field(min_length=1, max_length=100)
    configuration_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    command_summary: list[str] = Field(default_factory=list)


class StageRecord(ContractModel):
    stage: SpatialStage
    status: StageStatus = StageStatus.PENDING
    depends_on: tuple[SpatialStage, ...] = ()
    attempt_count: int = Field(default=0, ge=0)
    started_at: datetime | None = None
    completed_at: datetime | None = None
    input_artifact_ids: list[str] = Field(default_factory=list)
    output_artifact_ids: list[str] = Field(default_factory=list)
    parameter_fingerprint: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    tool: ToolRecord | None = None
    metrics: dict[str, int | float | str | bool | None] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    error: ErrorRecord | None = None


class SpatialJobManifest(ContractModel):
    schema_version: Literal["1.0.0"] = MANIFEST_SCHEMA_VERSION
    revision: int = Field(default=0, ge=0)
    job_id: UUID
    mission_id: UUID | None = None
    flight_session_id: UUID | None = None
    status: SpatialJobStatus = SpatialJobStatus.QUEUED
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    input_assets: list[InputAsset] = Field(min_length=1)
    coordinate_frames: dict[str, CoordinateReference] = Field(default_factory=dict)
    transforms: dict[str, TransformRecord] = Field(default_factory=dict)
    stages: dict[SpatialStage, StageRecord]
    artifacts: dict[str, ArtifactRef] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    terminal_error: ErrorRecord | None = None

    @model_validator(mode="after")
    def validate_stage_keys_and_references(self) -> SpatialJobManifest:
        for key, record in self.stages.items():
            if key != record.stage:
                raise ValueError(f"Stage key {key} does not match record {record.stage}")
        for key, frame in self.coordinate_frames.items():
            if key != frame.frame_id:
                raise ValueError(f"Coordinate frame key {key} does not match {frame.frame_id}")
        for key, artifact in self.artifacts.items():
            if key != artifact.artifact_id:
                raise ValueError(f"Artifact key {key} does not match {artifact.artifact_id}")
            if (
                artifact.coordinate_frame_id is not None
                and artifact.coordinate_frame_id not in self.coordinate_frames
            ):
                raise ValueError(f"Artifact {key} references an unknown coordinate frame")
        return self


def new_manifest(
    *,
    job_id: UUID,
    input_assets: list[InputAsset],
    mission_id: UUID | None = None,
    flight_session_id: UUID | None = None,
) -> SpatialJobManifest:
    is_e57 = any(
        asset.media_type in {"model/e57", "application/vnd.astm.e57"}
        or asset.file_name.lower().endswith(".e57")
        for asset in input_assets
    )
    order = E57_STAGE_ORDER if is_e57 else DEFAULT_STAGE_ORDER
    dependencies = E57_STAGE_DEPENDENCIES if is_e57 else DEFAULT_STAGE_DEPENDENCIES
    stages = {
        stage: StageRecord(
            stage=stage,
            depends_on=dependencies[stage],
        )
        for stage in order
    }
    return SpatialJobManifest(
        job_id=job_id,
        mission_id=mission_id,
        flight_session_id=flight_session_id,
        input_assets=input_assets,
        stages=stages,
    )
