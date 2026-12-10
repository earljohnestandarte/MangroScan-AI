"""Dataset-aware E57 spatial pipeline with fingerprint validation and caching."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.spatial.analysis import build_dataset_analysis
from app.spatial.e57 import E57IngestionError, ingest, validate_e57_file
from app.spatial.profiles import (
    apply_predefined_profile,
    resolve_profile_for_fingerprint,
    unsupported_profile_metadata,
)

PIPELINE_VERSION = "2026.12.10.1"

STAGE_PROGRESS: dict[str, int] = {
    "uploaded": 5,
    "queued": 10,
    "validating": 18,
    "extracting_scans": 32,
    "generating_panoramas": 48,
    "processing_point_cloud": 65,
    "applying_segmentation": 78,
    "calculating_measurements": 88,
    "generating_analysis": 95,
    "ready": 100,
    "failed": 0,
}

PIPELINE_LOCK = threading.RLock()


def _utc() -> str:
    return datetime.now(UTC).isoformat()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _link_or_copy(src: Path, dst: Path) -> None:
    if src.resolve() == dst.resolve(strict=False):
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def status_file(dataset_dir: Path) -> Path:
    return dataset_dir / "manifests" / "processing-status.json"


def read_status(dataset_dir: Path) -> dict[str, Any] | None:
    for candidate in (status_file(dataset_dir), dataset_dir / "processing-status.json"):
        if candidate.is_file():
            return json.loads(candidate.read_text(encoding="utf-8"))
    if (dataset_dir / "dataset-manifest.json").is_file():
        return {
            "status": "ready",
            "stage": "ready",
            "progress_percent": 100,
            "completed_at": None,
        }
    return None


def update_status(
    dataset_dir: Path,
    *,
    dataset_id: str,
    status: str,
    stage: str | None = None,
    progress_percent: int | None = None,
    message: str | None = None,
    error: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    current = read_status(dataset_dir) or {"dataset_id": dataset_id, "history": []}
    resolved_stage = stage or status
    pct = progress_percent if progress_percent is not None else STAGE_PROGRESS.get(resolved_stage, 0)
    history = list(current.get("history", []))
    now = _utc()
    history.append(
        {
            "stage": resolved_stage,
            "status": status,
            "progress_percent": pct,
            "message": message,
            "timestamp": now,
        }
    )
    payload = {
        **current,
        "dataset_id": dataset_id,
        "status": status,
        "stage": resolved_stage,
        "progress_percent": pct,
        "message": message,
        "error": error,
        "updated_at": now,
        "history": history[-30:],
    }
    if extra:
        payload.update(extra)
    _write_json(status_file(dataset_dir), payload)
    _write_json(dataset_dir / "processing-status.json", payload)
    return payload


def _cache_is_valid(cache_dir: Path, sha256: str, size_bytes: int, max_points: int) -> bool:
    manifest_path = cache_dir / "dataset-manifest.json"
    required = (
        manifest_path,
        cache_dir / "scan-manifest.json",
        cache_dir / "camera-manifest.json",
        cache_dir / "scene-manifest.json",
        cache_dir / "point-cloud-manifest.json",
        cache_dir / "validation-report.json",
        cache_dir / "point-cloud-preview.ply",
    )
    if not all(item.is_file() for item in required):
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source = manifest.get("source") or {}
    pc = json.loads((cache_dir / "point-cloud-manifest.json").read_text(encoding="utf-8"))
    return (
        manifest.get("pipeline_version") == PIPELINE_VERSION
        and str(source.get("sha256", "")).lower() == sha256.lower()
        and int(source.get("size_bytes", -1)) == size_bytes
        and int(pc.get("source_point_count", 0)) > 0
        and int(manifest.get("max_visualization_points", max_points)) == max_points
    )


def _populate_from_cache(cache_dir: Path, dataset_dir: Path, source: Path, dataset_id: str) -> dict[str, Any]:
    """Hydrate an isolated dataset directory from a validated content-addressed cache."""
    for folder in ("cubemaps", "scan-cache"):
        src_folder = cache_dir / folder
        if src_folder.is_dir():
            dst_folder = dataset_dir / folder
            dst_folder.mkdir(parents=True, exist_ok=True)
            for item in src_folder.iterdir():
                if item.is_file():
                    _link_or_copy(item, dst_folder / item.name)

    _link_or_copy(cache_dir / "point-cloud-preview.ply", dataset_dir / "point-cloud-preview.ply")
    for name in (
        "scan-manifest.json",
        "camera-manifest.json",
        "scene-manifest.json",
        "point-cloud-manifest.json",
        "validation-report.json",
    ):
        shutil.copy2(cache_dir / name, dataset_dir / name)

    source_dir = dataset_dir / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    preserved = source_dir / "source.e57"
    _link_or_copy(source, preserved)

    cached_manifest = json.loads((cache_dir / "dataset-manifest.json").read_text(encoding="utf-8"))
    dataset_manifest = {
        **cached_manifest,
        "dataset_id": dataset_id,
        "created_at": _utc(),
        "completed_at": _utc(),
        "cache_reused": True,
        "cache_key": cached_manifest["source"]["sha256"],
        "source": {
            **(cached_manifest.get("source") or {}),
            "path": str(source),
            "preserved_path": str(preserved),
        },
    }
    _write_json(dataset_dir / "dataset-manifest.json", dataset_manifest)
    return dataset_manifest


def _sync_organized_views(dataset_dir: Path) -> None:
    """Create organized subdirectories without breaking canonical root-relative manifest paths."""
    manifests_dir = dataset_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    for manifest_name in (
        "dataset-manifest.json",
        "scan-manifest.json",
        "camera-manifest.json",
        "scene-manifest.json",
        "point-cloud-manifest.json",
        "validation-report.json",
    ):
        src = dataset_dir / manifest_name
        if src.is_file():
            _link_or_copy(src, manifests_dir / manifest_name)

    pc = dataset_dir / "point-cloud-preview.ply"
    if pc.is_file():
        _link_or_copy(pc, dataset_dir / "pointclouds" / "point-cloud-preview.ply")


def run_dataset_pipeline(
    *,
    spatial_root: Path,
    dataset_id: str,
    source_path: Path,
    max_visualization_points: int = 500_000,
    original_filename: str | None = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Execute the full validated upload-to-analysis pipeline for one dataset."""
    dataset_dir = (spatial_root / "datasets" / dataset_id).resolve()
    dataset_dir.mkdir(parents=True, exist_ok=True)
    source = source_path.resolve(strict=True)

    try:
        update_status(
            dataset_dir,
            dataset_id=dataset_id,
            status="validating",
            stage="validating",
            message="Validating E57 file signature and SHA-256 fingerprint",
            extra={
                "pipeline_version": PIPELINE_VERSION,
                "original_filename": original_filename or source.name,
                "started_at": _utc(),
                "error": None,
            },
        )
        validate_e57_file(source)
        sha256 = _sha256_file(source)
        size_bytes = source.stat().st_size
        if expected_sha256 and sha256.lower() != expected_sha256.strip().lower():
            raise E57IngestionError(
                "Uploaded E57 SHA-256 checksum does not match expected fingerprint"
            )

        profile = resolve_profile_for_fingerprint(sha256, size_bytes)
        cache_dir = (spatial_root / "cache" / sha256).resolve()
        cache_hit = False

        with PIPELINE_LOCK:
            if _cache_is_valid(cache_dir, sha256, size_bytes, max_visualization_points):
                cache_hit = True
                update_status(
                    dataset_dir,
                    dataset_id=dataset_id,
                    status="processing_point_cloud",
                    stage="processing_point_cloud",
                    progress_percent=68,
                    message="Reusing verified content-addressed E57 extraction cache",
                    extra={"fingerprint_sha256": sha256, "size_bytes": size_bytes, "cache_reused": True},
                )
                dataset_manifest = _populate_from_cache(cache_dir, dataset_dir, source, dataset_id)
            else:
                def on_stage(stage: str, pct: int, msg: str) -> None:
                    update_status(
                        dataset_dir,
                        dataset_id=dataset_id,
                        status=stage,
                        stage=stage,
                        progress_percent=pct,
                        message=msg,
                        extra={"fingerprint_sha256": sha256, "size_bytes": size_bytes, "cache_reused": False},
                    )

                ingest_result = ingest(
                    source,
                    dataset_dir,
                    max_visualization_points=max_visualization_points,
                    resume=True,
                    progress_callback=on_stage,
                )
                dataset_manifest = json.loads(
                    (dataset_dir / "dataset-manifest.json").read_text(encoding="utf-8")
                )
                dataset_manifest["pipeline_version"] = PIPELINE_VERSION
                dataset_manifest["max_visualization_points"] = max_visualization_points
                dataset_manifest["cache_reused"] = False
                dataset_manifest["cache_key"] = sha256
                _write_json(dataset_dir / "dataset-manifest.json", dataset_manifest)

                # Store immutable validated extraction into content-addressed cache
                cache_dir.mkdir(parents=True, exist_ok=True)
                for folder in ("cubemaps", "scan-cache"):
                    src_folder = dataset_dir / folder
                    if src_folder.is_dir():
                        dst_folder = cache_dir / folder
                        dst_folder.mkdir(parents=True, exist_ok=True)
                        for item in src_folder.iterdir():
                            if item.is_file():
                                _link_or_copy(item, dst_folder / item.name)
                _link_or_copy(dataset_dir / "point-cloud-preview.ply", cache_dir / "point-cloud-preview.ply")
                for name in (
                    "scan-manifest.json",
                    "camera-manifest.json",
                    "scene-manifest.json",
                    "point-cloud-manifest.json",
                    "validation-report.json",
                ):
                    shutil.copy2(dataset_dir / name, cache_dir / name)
                _write_json(cache_dir / "dataset-manifest.json", dataset_manifest)

        # Stage: Segmentation profile resolution
        if profile is not None:
            update_status(
                dataset_dir,
                dataset_id=dataset_id,
                status="applying_segmentation",
                stage="applying_segmentation",
                message=f"Applying predefined segmentation profile ({profile['profile_id']})",
                extra={"profile_matched": True, "profile_id": profile["profile_id"]},
            )
            profile_result = apply_predefined_profile(
                dataset_dir,
                dataset_id,
                profile,
                source_sha256=sha256,
            )
        else:
            update_status(
                dataset_dir,
                dataset_id=dataset_id,
                status="applying_segmentation",
                stage="applying_segmentation",
                message="No predefined segmentation profile matches checksum; preserving empty tree list",
                extra={"profile_matched": False, "profile_id": None},
            )
            profile_result = unsupported_profile_metadata(sha256)
            _write_json(dataset_dir / "trees.json", {"schema_version": "3.0.0", "trees": []})

        update_status(
            dataset_dir,
            dataset_id=dataset_id,
            status="calculating_measurements",
            stage="calculating_measurements",
            message="Resolving full-resolution height, diameter, and scientific age outputs",
        )
        dataset_manifest["original_filename"] = original_filename or source.name
        dataset_manifest["profile"] = profile_result
        dataset_manifest["completed_at"] = _utc()
        _write_json(dataset_dir / "dataset-manifest.json", dataset_manifest)

        update_status(
            dataset_dir,
            dataset_id=dataset_id,
            status="generating_analysis",
            stage="generating_analysis",
            message="Generating authoritative dataset-level and tree-level analysis manifest",
        )
        _sync_organized_views(dataset_dir)
        analysis = build_dataset_analysis(dataset_dir, dataset_id, persist=True)

        return update_status(
            dataset_dir,
            dataset_id=dataset_id,
            status="ready",
            stage="ready",
            progress_percent=100,
            message="Spatial dataset ingestion and analysis ready for visualization",
            extra={
                "fingerprint_sha256": sha256,
                "size_bytes": size_bytes,
                "cache_reused": cache_hit,
                "profile_matched": bool(profile_result.get("matched")),
                "profile_id": profile_result.get("profile_id"),
                "completed_at": _utc(),
                "summary": {
                    "scan_count": analysis["dataset_analysis"]["scan_count"],
                    "recorded_point_count": analysis["dataset_analysis"]["recorded_point_count"],
                    "renderable_point_count": analysis["dataset_analysis"]["renderable_point_count"],
                    "scene_count": analysis["dataset_analysis"]["scene_count"],
                    "active_tree_count": analysis["dataset_analysis"]["active_tree_count"],
                },
            },
        )
    except Exception as exc:
        update_status(
            dataset_dir,
            dataset_id=dataset_id,
            status="failed",
            stage="failed",
            progress_percent=0,
            message="Spatial pipeline failed",
            error=str(exc),
        )
        raise

