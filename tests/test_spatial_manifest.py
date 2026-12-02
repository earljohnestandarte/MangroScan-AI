from __future__ import annotations

from uuid import uuid4

import pytest

from app.spatial.contracts import (
    ErrorRecord,
    InputAsset,
    SpatialJobStatus,
    SpatialStage,
    StageStatus,
    new_manifest,
)
from app.spatial.manifest import (
    JsonManifestStore,
    ManifestCoordinator,
    ManifestTransitionError,
)

FINGERPRINT = "a" * 64


def input_asset() -> InputAsset:
    return InputAsset(
        asset_id="dng-1",
        uri="media://dng-1",
        file_name="1.dng",
        media_type="image/x-adobe-dng",
        size_bytes=593_673_842,
        sha256="b" * 64,
    )


def test_manifest_round_trip_and_stage_resume(tmp_path) -> None:
    manifest = new_manifest(job_id=uuid4(), input_assets=[input_asset()])
    store = JsonManifestStore(tmp_path / "jobs")
    path = store.create(manifest)

    assert path.is_file()
    loaded = store.load(manifest.job_id)
    assert loaded == manifest
    assert ManifestCoordinator.prepare_for_resume(loaded) == SpatialStage.INVENTORY

    ManifestCoordinator.start_stage(
        loaded,
        SpatialStage.INVENTORY,
        parameter_fingerprint=FINGERPRINT,
    )
    ManifestCoordinator.succeed_stage(
        loaded,
        SpatialStage.INVENTORY,
        metrics={"input_asset_count": 1},
    )
    store.save(loaded)

    persisted = store.load(manifest.job_id)
    assert persisted.revision == 1
    assert persisted.status == SpatialJobStatus.RUNNING
    assert persisted.stages[SpatialStage.INVENTORY].status == StageStatus.SUCCEEDED
    assert ManifestCoordinator.prepare_for_resume(persisted) == SpatialStage.RAW_DECODE
    assert not list(path.parent.glob("*.tmp"))


def test_dependency_order_is_enforced() -> None:
    manifest = new_manifest(job_id=uuid4(), input_assets=[input_asset()])

    with pytest.raises(ManifestTransitionError, match="incomplete dependencies"):
        ManifestCoordinator.start_stage(
            manifest,
            SpatialStage.SPARSE_RECONSTRUCTION,
            parameter_fingerprint=FINGERPRINT,
        )


def test_interrupted_stage_becomes_retryable_failure() -> None:
    manifest = new_manifest(job_id=uuid4(), input_assets=[input_asset()])
    ManifestCoordinator.start_stage(
        manifest,
        SpatialStage.INVENTORY,
        parameter_fingerprint=FINGERPRINT,
    )

    resumed_stage = ManifestCoordinator.prepare_for_resume(manifest)

    assert resumed_stage == SpatialStage.INVENTORY
    assert manifest.status == SpatialJobStatus.FAILED
    record = manifest.stages[SpatialStage.INVENTORY]
    assert record.status == StageStatus.FAILED
    assert record.error is not None
    assert record.error.code == "SPATIAL_STAGE_INTERRUPTED"
    assert record.error.retryable is True


def test_blocked_scale_stage_records_stable_error() -> None:
    manifest = new_manifest(job_id=uuid4(), input_assets=[input_asset()])
    for stage in (
        SpatialStage.INVENTORY,
        SpatialStage.RAW_DECODE,
        SpatialStage.CAMERA_CALIBRATION,
        SpatialStage.VIEW_GENERATION,
        SpatialStage.SPARSE_RECONSTRUCTION,
    ):
        ManifestCoordinator.start_stage(
            manifest,
            stage,
            parameter_fingerprint=FINGERPRINT,
        )
        ManifestCoordinator.succeed_stage(manifest, stage)

    ManifestCoordinator.start_stage(
        manifest,
        SpatialStage.SCALE_ALIGNMENT,
        parameter_fingerprint=FINGERPRINT,
    )
    error = ErrorRecord(
        code="SPATIAL_SCALE_CONTROL_REQUIRED",
        message="Metric control is required before structural measurements.",
        stage=SpatialStage.SCALE_ALIGNMENT,
        retryable=True,
    )
    ManifestCoordinator.fail_stage(
        manifest,
        SpatialStage.SCALE_ALIGNMENT,
        error,
        blocked=True,
    )

    assert manifest.status == SpatialJobStatus.FAILED
    assert manifest.stages[SpatialStage.SCALE_ALIGNMENT].status == StageStatus.BLOCKED
