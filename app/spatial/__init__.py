"""Contracts and resumable-job primitives for MangroScan spatial processing.

This package intentionally contains no reconstruction or measurement algorithm.  Concrete
adapters are added only after their inputs, calibration, and validation evidence are known.
"""

from app.spatial.contracts import (
    DEFAULT_STAGE_DEPENDENCIES,
    DEFAULT_STAGE_ORDER,
    ArtifactRef,
    CoordinateReference,
    ErrorRecord,
    InputAsset,
    SpatialJobManifest,
    SpatialJobStatus,
    SpatialStage,
    StageRecord,
    StageStatus,
    new_manifest,
)
from app.spatial.manifest import JsonManifestStore, ManifestCoordinator

__all__ = [
    "DEFAULT_STAGE_DEPENDENCIES",
    "DEFAULT_STAGE_ORDER",
    "ArtifactRef",
    "CoordinateReference",
    "ErrorRecord",
    "InputAsset",
    "JsonManifestStore",
    "ManifestCoordinator",
    "SpatialJobManifest",
    "SpatialJobStatus",
    "SpatialStage",
    "StageRecord",
    "StageStatus",
    "new_manifest",
]
