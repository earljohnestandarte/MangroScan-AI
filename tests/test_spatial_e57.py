from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app.spatial.contracts import InputAsset, SpatialStage, new_manifest
from app.spatial.trees import GrowthModelRegistry, SpatialRepository


def test_e57_inputs_use_direct_ingestion_stage_graph() -> None:
    asset = InputAsset(
        asset_id="site",
        uri="dataset://site/point_cloud.e57",
        file_name="point_cloud.e57",
        media_type="model/e57",
        size_bytes=1,
        sha256="a" * 64,
    )
    manifest = new_manifest(job_id=__import__("uuid").uuid4(), input_assets=[asset])
    assert SpatialStage.E57_INGESTION in manifest.stages
    assert SpatialStage.SPARSE_RECONSTRUCTION not in manifest.stages
    assert manifest.stages[SpatialStage.PANORAMA_EXTRACTION].depends_on == (
        SpatialStage.E57_INGESTION,
    )


def test_tree_measurement_respects_negative_vertical_direction(tmp_path: Path) -> None:
    dataset = tmp_path / "site"
    cache = dataset / "scan-cache"
    cache.mkdir(parents=True)
    rng = np.random.default_rng(7)
    z = np.linspace(2.0, -3.0, 1000)
    xyz = np.column_stack(
        (rng.normal(0, 0.08, len(z)), rng.normal(0, 0.08, len(z)), z)
    ).astype(np.float32)
    np.savez_compressed(cache / "scan-00.npz", xyz=xyz, rgb=np.zeros_like(xyz, dtype=np.uint8))
    (dataset / "dataset-manifest.json").write_text(
        json.dumps({"dataset_id": "site"}), encoding="utf-8"
    )
    (dataset / "scan-manifest.json").write_text(
        json.dumps(
            {
                "scans": [
                    {
                        "index": 0,
                        "cache_asset": "scan-cache/scan-00.npz",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (dataset / "point-cloud-manifest.json").write_text(
        json.dumps(
            {
                "vertical_axis_index": 2,
                "vertical_direction_sign": -1,
            }
        ),
        encoding="utf-8",
    )
    repository = SpatialRepository(tmp_path)
    tree = repository.create_tree(
        "site", bounds_min=[-1, -1, -4], bounds_max=[1, 1, 3], scan_indices=[0]
    )
    tree = repository.measure_height("site", tree["tree_id"])
    assert tree["measurements"]["height"]["value_m"] == pytest.approx(4.95, abs=0.02)
    assert tree["measurements"]["height"]["status"] == "lower_bound"


def test_age_registry_refuses_unsupported_age_equations() -> None:
    result = GrowthModelRegistry().estimate("Rhizophora apiculata", {})
    assert result["status"] == "unavailable_due_to_unsupported_species"
    assert result["value_years"] is None


def test_actual_ingestion_manifests_match_source_when_available() -> None:
    root = Path("outputs/spatial/site-001")
    if not (root / "dataset-manifest.json").exists():
        pytest.skip("Actual E57 acceptance output is not present")
    scans = json.loads((root / "scan-manifest.json").read_text(encoding="utf-8"))["scans"]
    cameras = json.loads((root / "camera-manifest.json").read_text(encoding="utf-8"))[
        "cameras"
    ]
    validation = json.loads((root / "validation-report.json").read_text(encoding="utf-8"))
    assert validation["scan_count"] == len(scans)
    assert validation["recorded_point_count"] == sum(scan["point_count"] for scan in scans)
    assert len(cameras) == len(scans) * 6
    assert all((root / camera["asset"]).is_file() for camera in cameras)
    assert validation["max_face_orientation_error_deg"] < 0.01
    assert validation["vertical_axis"] == "Z"
