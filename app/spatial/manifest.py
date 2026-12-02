from __future__ import annotations

import json
import os
import threading
import uuid
from pathlib import Path
from uuid import UUID

from app.spatial.contracts import (
    DEFAULT_STAGE_ORDER,
    ArtifactRef,
    ErrorRecord,
    SpatialJobManifest,
    SpatialJobStatus,
    SpatialStage,
    StageStatus,
    utc_now,
)


class ManifestTransitionError(ValueError):
    """Raised when a requested manifest transition violates the stage graph."""


class JsonManifestStore:
    """Atomic, single-writer JSON persistence for resumable spatial jobs."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._lock = threading.RLock()

    def manifest_path(self, job_id: UUID) -> Path:
        return self.root / str(job_id) / "manifest.json"

    def create(self, manifest: SpatialJobManifest) -> Path:
        path = self.manifest_path(manifest.job_id)
        with self._lock:
            if path.exists():
                raise FileExistsError(f"Spatial manifest already exists for {manifest.job_id}")
            path.parent.mkdir(parents=True, exist_ok=False)
            self._write(path, manifest)
        return path

    def load(self, job_id: UUID) -> SpatialJobManifest:
        path = self.manifest_path(job_id)
        with self._lock, path.open("r", encoding="utf-8") as handle:
            return SpatialJobManifest.model_validate(json.load(handle))

    def save(self, manifest: SpatialJobManifest) -> Path:
        path = self.manifest_path(manifest.job_id)
        with self._lock:
            if not path.is_file():
                raise FileNotFoundError(f"Spatial manifest does not exist for {manifest.job_id}")
            manifest.revision += 1
            manifest.updated_at = utc_now()
            self._write(path, manifest)
        return path

    @staticmethod
    def _write(path: Path, manifest: SpatialJobManifest) -> None:
        payload = manifest.model_dump_json(indent=2).encode("utf-8") + b"\n"
        temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temp.open("xb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


class ManifestCoordinator:
    """Enforce deterministic stage transitions while keeping I/O separate."""

    OPTIONAL_STAGES = {SpatialStage.SPECIES_FUSION, SpatialStage.AGE_ESTIMATION}

    @staticmethod
    def start_stage(
        manifest: SpatialJobManifest,
        stage: SpatialStage,
        *,
        parameter_fingerprint: str,
    ) -> None:
        if manifest.status in {SpatialJobStatus.COMPLETED, SpatialJobStatus.CANCELLED}:
            raise ManifestTransitionError(
                f"Cannot start {stage} for terminal job {manifest.status}"
            )
        record = manifest.stages[stage]
        if record.status not in {
            StageStatus.PENDING,
            StageStatus.FAILED,
            StageStatus.BLOCKED,
        }:
            raise ManifestTransitionError(
                f"Cannot start {stage} from stage status {record.status}"
            )
        incomplete = [
            dependency
            for dependency in record.depends_on
            if manifest.stages[dependency].status
            not in {StageStatus.SUCCEEDED, StageStatus.SKIPPED}
        ]
        if incomplete:
            joined = ", ".join(item.value for item in incomplete)
            raise ManifestTransitionError(
                f"Cannot start {stage}; incomplete dependencies: {joined}"
            )
        record.status = StageStatus.RUNNING
        record.attempt_count += 1
        record.started_at = utc_now()
        record.completed_at = None
        record.parameter_fingerprint = parameter_fingerprint
        record.output_artifact_ids = []
        record.metrics = {}
        record.warnings = []
        record.error = None
        manifest.status = SpatialJobStatus.RUNNING
        manifest.terminal_error = None

    @staticmethod
    def succeed_stage(
        manifest: SpatialJobManifest,
        stage: SpatialStage,
        *,
        artifacts: list[ArtifactRef] | None = None,
        metrics: dict[str, int | float | str | bool | None] | None = None,
        warnings: list[str] | None = None,
    ) -> None:
        record = manifest.stages[stage]
        if record.status != StageStatus.RUNNING:
            raise ManifestTransitionError(
                f"Cannot succeed {stage} from stage status {record.status}"
            )
        for artifact in artifacts or []:
            if artifact.producer_stage != stage:
                raise ManifestTransitionError(
                    f"Artifact {artifact.artifact_id} has the wrong producer stage"
                )
            if artifact.artifact_id in manifest.artifacts:
                raise ManifestTransitionError(
                    f"Artifact {artifact.artifact_id} already exists"
                )
            if (
                artifact.coordinate_frame_id is not None
                and artifact.coordinate_frame_id not in manifest.coordinate_frames
            ):
                raise ManifestTransitionError(
                    f"Artifact {artifact.artifact_id} references an unknown coordinate frame"
                )
            manifest.artifacts[artifact.artifact_id] = artifact
            record.output_artifact_ids.append(artifact.artifact_id)
        record.metrics = metrics or {}
        record.warnings = warnings or []
        record.status = StageStatus.SUCCEEDED
        record.completed_at = utc_now()

    @staticmethod
    def fail_stage(
        manifest: SpatialJobManifest,
        stage: SpatialStage,
        error: ErrorRecord,
        *,
        blocked: bool = False,
    ) -> None:
        record = manifest.stages[stage]
        if record.status != StageStatus.RUNNING:
            raise ManifestTransitionError(
                f"Cannot fail {stage} from stage status {record.status}"
            )
        if error.stage != stage:
            raise ManifestTransitionError("Error stage does not match the failed stage")
        record.status = StageStatus.BLOCKED if blocked else StageStatus.FAILED
        record.completed_at = utc_now()
        record.error = error
        manifest.status = SpatialJobStatus.FAILED
        manifest.terminal_error = error

    @staticmethod
    def skip_stage(
        manifest: SpatialJobManifest,
        stage: SpatialStage,
        *,
        reason: str,
    ) -> None:
        record = manifest.stages[stage]
        if stage not in ManifestCoordinator.OPTIONAL_STAGES:
            raise ManifestTransitionError(f"Core stage {stage} cannot be skipped")
        if record.status not in {StageStatus.PENDING, StageStatus.BLOCKED}:
            raise ManifestTransitionError(
                f"Cannot skip {stage} from stage status {record.status}"
            )
        record.status = StageStatus.SKIPPED
        record.completed_at = utc_now()
        record.warnings = [reason]
        manifest.warnings.append(f"{stage.value}: {reason}")

    @staticmethod
    def prepare_for_resume(manifest: SpatialJobManifest) -> SpatialStage | None:
        """Convert an interrupted running stage to a retryable failure and select it."""

        for stage in DEFAULT_STAGE_ORDER:
            record = manifest.stages[stage]
            if record.status == StageStatus.RUNNING:
                error = ErrorRecord(
                    code="SPATIAL_STAGE_INTERRUPTED",
                    message="The worker stopped while this stage was running.",
                    stage=stage,
                    retryable=True,
                )
                record.status = StageStatus.FAILED
                record.completed_at = utc_now()
                record.error = error
                manifest.status = SpatialJobStatus.FAILED
                manifest.terminal_error = error
                return stage
            if record.status in {
                StageStatus.PENDING,
                StageStatus.FAILED,
                StageStatus.BLOCKED,
            }:
                return stage
        return None

    @staticmethod
    def complete_job(manifest: SpatialJobManifest) -> None:
        incomplete = [
            stage.value
            for stage, record in manifest.stages.items()
            if record.status not in {StageStatus.SUCCEEDED, StageStatus.SKIPPED}
        ]
        if incomplete:
            raise ManifestTransitionError(
                "Cannot complete job with unfinished stages: " + ", ".join(incomplete)
            )
        manifest.status = SpatialJobStatus.COMPLETED
        manifest.terminal_error = None
