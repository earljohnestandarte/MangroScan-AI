from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable
from uuid import UUID

from pydantic import Field

from app.spatial.contracts import ArtifactRef, ContractModel, SpatialStage


class StageContext(ContractModel):
    job_id: UUID
    workspace: Path
    input_artifacts: list[ArtifactRef] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)


class StageResult(ContractModel):
    stage: SpatialStage
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    metrics: dict[str, int | float | str | bool | None] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


@runtime_checkable
class DngDecoder(Protocol):
    """Inspect and decode a supported Realsee DNG layout without losing provenance."""

    def decode(self, context: StageContext) -> StageResult: ...


@runtime_checkable
class E57Ingestor(Protocol):
    """Validate E57 metadata and extract point/image assets without reconstruction."""

    def ingest(self, context: StageContext) -> StageResult: ...


@runtime_checkable
class CameraCalibrator(Protocol):
    """Produce camera models and documented calibration quality statistics."""

    def calibrate(self, context: StageContext) -> StageResult: ...


@runtime_checkable
class Reconstructor(Protocol):
    """Run sparse or dense reconstruction for the stage named by the context."""

    def reconstruct(self, context: StageContext) -> StageResult: ...


@runtime_checkable
class ScaleCalibrator(Protocol):
    """Resolve metric scale/georeferencing from explicit control observations."""

    def align(self, context: StageContext) -> StageResult: ...


@runtime_checkable
class TreeSegmenter(Protocol):
    """Partition reconstructed geometry into evidence-backed tree instances."""

    def segment(self, context: StageContext) -> StageResult: ...


@runtime_checkable
class StructuralMeasurer(Protocol):
    """Estimate structural values and uncertainty from metric tree geometry."""

    def measure(self, context: StageContext) -> StageResult: ...


@runtime_checkable
class SpeciesFusion(Protocol):
    """Associate separately sourced species evidence with 3D tree instances."""

    def fuse(self, context: StageContext) -> StageResult: ...


@runtime_checkable
class AgeEstimator(Protocol):
    """Apply an approved, cited species/site growth model or return no estimate."""

    def estimate(self, context: StageContext) -> StageResult: ...


@runtime_checkable
class VisualizationBuilder(Protocol):
    """Build browser delivery assets without changing scientific source geometry."""

    def build(self, context: StageContext) -> StageResult: ...
