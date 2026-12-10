"""Regression tests for dataset-aware E57 spatial pipeline, profiles, and analysis parity."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.spatial.analysis import build_dataset_analysis
from app.spatial.profiles import (
    DEMO_E57_SHA256,
    DEMO_E57_SIZE_BYTES,
    DEMO_PROFILE_ID,
    apply_predefined_profile,
    resolve_profile_for_fingerprint,
)

BASELINE_JSON = Path(__file__).resolve().parents[2] / "docs" / "spatial" / "BASELINE_SITE001.json"


def test_profile_resolution_uses_exact_fingerprint_only() -> None:
    matched = resolve_profile_for_fingerprint(DEMO_E57_SHA256, DEMO_E57_SIZE_BYTES)
    assert matched is not None
    assert matched["profile_id"] == DEMO_PROFILE_ID
    assert resolve_profile_for_fingerprint("0" * 64, DEMO_E57_SIZE_BYTES) is None
    assert resolve_profile_for_fingerprint(DEMO_E57_SHA256, 1234) is None


def test_upload_endpoint_rejects_corrupt_and_mismatched_e57(tmp_path: Path) -> None:
    settings = Settings(
        api_keys="test-spatial-key",
        output_dir=tmp_path / "outputs",
        spatial_output_dir=tmp_path / "spatial",
        model_warmup=False,
    )
    with TestClient(create_app(settings=settings)) as client:
        # Unauthenticated upload must fail with 401
        unauth = client.post(
            "/api/v1/spatial/datasets/upload",
            data={"dataset_id": "ds-unauth", "auto_process": "false"},
            files={"file": ("scan.e57", b"ASTM-E57" + b"\x00" * 64, "application/octet-stream")},
        )
        assert unauth.status_code == 401

        # Invalid magic header rejected with 422
        corrupt = client.post(
            "/api/v1/spatial/datasets/upload",
            headers={"X-API-Key": "test-spatial-key"},
            data={"dataset_id": "ds-corrupt", "auto_process": "false"},
            files={"file": ("bad.e57", b"NOT-E57!" + b"\x00" * 64, "application/octet-stream")},
        )
        assert corrupt.status_code == 422

        # Wrong extension rejected with 415
        wrong_ext = client.post(
            "/api/v1/spatial/datasets/upload",
            headers={"X-API-Key": "test-spatial-key"},
            data={"dataset_id": "ds-ext", "auto_process": "false"},
            files={"file": ("bad.txt", b"ASTM-E57" + b"\x00" * 64, "text/plain")},
        )
        assert wrong_ext.status_code == 415

        # Expected checksum mismatch rejected with 422
        bad_hash = client.post(
            "/api/v1/spatial/datasets/upload",
            headers={"X-API-Key": "test-spatial-key"},
            data={
                "dataset_id": "ds-hash",
                "expected_sha256": "f" * 64,
                "auto_process": "false",
            },
            files={"file": ("valid.e57", b"ASTM-E57" + b"\x00" * 64, "application/octet-stream")},
        )
        assert bad_hash.status_code == 422

        # Valid upload without auto_process saves uploaded status cleanly and supports delete
        ok = client.post(
            "/api/v1/spatial/datasets/upload",
            headers={"X-API-Key": "test-spatial-key"},
            data={"dataset_id": "ds-valid-1", "auto_process": "false"},
            files={"file": ("valid.e57", b"ASTM-E57" + b"\x00" * 64, "application/octet-stream")},
        )
        assert ok.status_code == 202
        body = ok.json()
        assert body["status"] == "uploaded"
        assert (tmp_path / "spatial" / "datasets" / "ds-valid-1" / "source" / "source.e57").is_file()

        unauth_status = client.get("/api/v1/spatial/datasets/ds-valid-1/status")
        assert unauth_status.status_code == 401

        status_resp = client.get(
            "/api/v1/spatial/datasets/ds-valid-1/status",
            headers={"X-API-Key": "test-spatial-key"},
        )
        assert status_resp.status_code == 200
        assert status_resp.json()["status"] == "uploaded"

        (tmp_path / "spatial" / "datasets" / "ds-valid-1" / "dataset-manifest.json").write_text(
            json.dumps({"dataset_id": "ds-valid-1"}), encoding="utf-8"
        )

        unauth_list = client.get("/api/v1/spatial/datasets")
        assert unauth_list.status_code == 200
        assert unauth_list.json() == {"datasets": []}

        authorized_list = client.get(
            "/api/v1/spatial/datasets", headers={"X-API-Key": "test-spatial-key"}
        )
        assert any(
            item["dataset_id"] == "ds-valid-1" for item in authorized_list.json()["datasets"]
        )

        deleted = client.delete(
            "/api/v1/spatial/datasets/ds-valid-1",
            headers={"X-API-Key": "test-spatial-key"},
        )
        assert deleted.status_code == 204
        assert not (tmp_path / "spatial" / "datasets" / "ds-valid-1").exists()


def test_applied_demo_profile_matches_site_001_baseline_parity(tmp_path: Path) -> None:
    site = Path(__file__).resolve().parents[1] / "outputs" / "spatial" / "site-001"
    if not (site / "dataset-manifest.json").is_file():
        pytest.skip("Built-in site-001 assets not available")

    dataset_id = "uploaded-parity-001"
    ds_dir = tmp_path / "spatial" / "datasets" / dataset_id
    ds_dir.mkdir(parents=True)
    for manifest_name in (
        "scan-manifest.json",
        "camera-manifest.json",
        "scene-manifest.json",
        "point-cloud-manifest.json",
        "validation-report.json",
    ):
        shutil.copy2(site / manifest_name, ds_dir / manifest_name)
    src_manifest = json.loads((site / "dataset-manifest.json").read_text(encoding="utf-8"))
    src_manifest["dataset_id"] = dataset_id
    profile = resolve_profile_for_fingerprint(DEMO_E57_SHA256, DEMO_E57_SIZE_BYTES)
    assert profile is not None
    profile_result = apply_predefined_profile(
        ds_dir, dataset_id, profile, source_sha256=DEMO_E57_SHA256
    )
    src_manifest["profile"] = profile_result
    (ds_dir / "dataset-manifest.json").write_text(
        json.dumps(src_manifest, indent=2), encoding="utf-8"
    )

    analysis = build_dataset_analysis(ds_dir, dataset_id, persist=True)
    assert analysis["profile"]["matched"] is True
    assert analysis["profile"]["profile_id"] == DEMO_PROFILE_ID
    assert analysis["dataset_analysis"]["scan_count"] == 14
    assert analysis["dataset_analysis"]["recorded_point_count"] == 5673634
    assert analysis["dataset_analysis"]["renderable_point_count"] == 472803
    assert analysis["dataset_analysis"]["scene_count"] == 14
    assert analysis["dataset_analysis"]["active_tree_count"] == 24

    if BASELINE_JSON.is_file():
        baseline = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
        baseline_by_id = {t["tree_id"]: t for t in baseline["trees"]["trees"]}
        analysis_by_id = {t["tree_id"]: t for t in analysis["trees"]}
        assert set(analysis_by_id) == set(baseline_by_id)
        for tid, ref in baseline_by_id.items():
            cur = analysis_by_id[tid]
            assert cur.get("lifecycle_status", "active") == ref.get("lifecycle_status", "active")
            assert cur.get("point_count") == ref.get("point_count")
            assert (cur.get("species") or {}).get("scientific_name") == (
                ref.get("species") or {}
            ).get("scientific_name")
            ref_h = (ref.get("measurements") or {}).get("height", {}).get("value_m")
            cur_h = (cur.get("measurements") or {}).get("height", {}).get("value_m")
            assert cur_h == ref_h
            ref_d = (ref.get("measurements") or {}).get("trunk_diameter", {}).get("value_m")
            cur_d = (cur.get("measurements") or {}).get("trunk_diameter", {}).get("value_m")
            assert cur_d == ref_d
            assert (cur.get("presentation_age") or {}).get("value_years") == (
                ref.get("presentation_age") or {}
            ).get("value_years")


def test_cache_populate_preserves_existing_source_file(tmp_path: Path) -> None:
    from app.spatial.pipeline import _artifact_hashes, _populate_from_cache

    sha = "a" * 64
    cache_dir = tmp_path / "spatial" / "cache" / sha
    cache_dir.mkdir(parents=True)
    (cache_dir / "point-cloud-preview.ply").write_bytes(b"ply\n")
    for manifest_name in (
        "scan-manifest.json",
        "camera-manifest.json",
        "scene-manifest.json",
        "point-cloud-manifest.json",
        "validation-report.json",
    ):
        (cache_dir / manifest_name).write_text("{}", encoding="utf-8")
    (cache_dir / "dataset-manifest.json").write_text(
        json.dumps({
            "dataset_id": "cached",
            "source": {"sha256": sha},
            "extraction_artifact_sha256": _artifact_hashes(cache_dir),
        }),
        encoding="utf-8",
    )

    dataset_dir = tmp_path / "spatial" / "datasets" / "ds-reuse-1"
    source_path = dataset_dir / "source" / "source.e57"
    source_path.parent.mkdir(parents=True)
    source_path.write_bytes(b"ASTM-E57-SOURCE")

    result = _populate_from_cache(cache_dir, dataset_dir, source_path, "ds-reuse-1")
    assert result["cache_reused"] is True
    assert source_path.is_file()
    assert source_path.read_bytes() == b"ASTM-E57-SOURCE"


def test_unsupported_point_cloud_only_e57_completes_without_fabricated_trees(tmp_path: Path) -> None:
    import numpy as np
    import pye57
    from app.spatial.pipeline import run_dataset_pipeline

    sample_e57 = tmp_path / "generic_only.e57"
    with pye57.E57(str(sample_e57), mode="w") as writer:
        writer.write_scan_raw(
            {
                "cartesianX": np.linspace(-1.0, 1.0, 40),
                "cartesianY": np.linspace(-1.0, 1.0, 40),
                "cartesianZ": np.linspace(0.0, 2.0, 40),
                "colorRed": np.full(40, 120, dtype=np.uint8),
                "colorGreen": np.full(40, 180, dtype=np.uint8),
                "colorBlue": np.full(40, 90, dtype=np.uint8),
            }
        )

    status_doc = run_dataset_pipeline(
        spatial_root=tmp_path / "spatial",
        dataset_id="ds-generic-1",
        source_path=sample_e57,
        max_visualization_points=500_000,
    )
    assert status_doc["status"] == "ready"
    assert status_doc["profile_matched"] is False
    analysis = json.loads(
        (tmp_path / "spatial" / "datasets" / "ds-generic-1" / "analysis" / "analysis-manifest.json").read_text(encoding="utf-8")
    )
    assert analysis["profile"]["matched"] is False
    assert analysis["dataset_analysis"]["scan_count"] == 1
    assert analysis["dataset_analysis"]["recorded_point_count"] == 40
    assert analysis["dataset_analysis"]["scene_count"] == 0
    assert analysis["trees"] == []

    spatial_root = tmp_path / "spatial"
    first = spatial_root / "datasets" / "ds-generic-1"
    manifest = json.loads((first / "dataset-manifest.json").read_text(encoding="utf-8"))
    cache = spatial_root / "cache" / manifest["extraction_parameter_fingerprint"]
    preview = "point-cloud-preview.ply"
    original = (cache / preview).read_bytes()
    assert manifest["extraction_identity"]["tools"]["pye57"]
    assert "scan-cache/scan-00.npz" in manifest["extraction_artifact_sha256"]

    # Mutating a dataset's preview cannot modify the shared extraction cache.
    (first / preview).write_bytes(b"changed only in first dataset")
    reused = run_dataset_pipeline(
        spatial_root=spatial_root, dataset_id="ds-generic-2", source_path=sample_e57,
    )
    assert reused["cache_reused"] is True
    assert (spatial_root / "datasets" / "ds-generic-2" / preview).read_bytes() == original

    # Failed verification rebuilds from the E57, even if an old dataset has an incomplete scan cache.
    (cache / "scan-cache" / "scan-00.npz").write_bytes(b"corrupt")
    (first / "scan-cache" / "scan-00.npz").write_bytes(b"stale dataset scan")
    rebuilt = run_dataset_pipeline(
        spatial_root=spatial_root, dataset_id="ds-generic-1", source_path=sample_e57,
    )
    assert rebuilt["cache_reused"] is False
    assert (cache / preview).read_bytes() == original
    assert (first / preview).read_bytes() == original

    different_parameters = run_dataset_pipeline(
        spatial_root=spatial_root, dataset_id="ds-generic-3", source_path=sample_e57,
        max_visualization_points=10,
    )
    assert different_parameters["cache_reused"] is False
    assert different_parameters["summary"]["renderable_point_count"] == 10



