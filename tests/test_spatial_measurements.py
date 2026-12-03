from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from app.spatial.measurements import estimate_diameter, estimate_height
from app.spatial.projection import quaternion_matrix
from app.spatial.trees import SpatialRepository

SITE = Path("outputs/spatial/site-001")


def trunk(angles, center=0):
    z, angle = np.meshgrid(np.linspace(0, 3, 151), angles)
    return np.column_stack(
        (center + 0.18 * np.cos(angle.ravel()), 0.18 * np.sin(angle.ravel()), z.ravel())
    )


def test_height_uses_local_sloped_ground_and_rejects_disconnected_returns():
    stem = trunk(np.linspace(0, 2 * np.pi, 90, endpoint=False))
    xyz = np.vstack((stem, [[0, 0, 3.6], [0, 0, 6], [1.5, 1.5, 4]]))
    xy = np.stack(np.meshgrid(np.arange(-0.85, 0.86, 0.04), np.arange(-0.85, 0.86, 0.04)), axis=-1)
    xy = xy.reshape(-1, 2)
    context = np.column_stack((xy, 0.22 * xy[:, 0] - 0.11 * xy[:, 1]))
    options = {"axis": 2, "direction": 1, "seed": [0, 0, 0.3]}
    result = estimate_height(xyz, context, base=None, top=None, coverage_reviewed=False, **options)
    assert result["status"] == "lower_bound"
    assert result["value_m"] == pytest.approx(3, abs=0.04)
    assert result["top_endpoint_m"][2] == 3
    assert result["diagnostics"]["excluded_returns"] == 3
    assert result["observed_segment_vertical_span_m"] == pytest.approx(2.72, abs=0.02)
    unsupported = estimate_height(
        xyz, np.empty((0, 3)), base=None, top=None, coverage_reviewed=False, **options
    )
    assert unsupported["value_m"] is None
    assert unsupported["observed_segment_vertical_span_m"] == result["observed_segment_vertical_span_m"]
    with pytest.raises(ValueError, match="full-resolution return"):
        estimate_height(xyz, context, base=[0, 0, -5], top=None, coverage_reviewed=False, **options)
    verified = estimate_height(
        xyz, context, base=[0, 0, 0], top=stem[150], coverage_reviewed=True, **options
    )
    assert verified["status"] == "complete_estimate"
    assert verified["value_m"] == pytest.approx(3, abs=0.01)


def test_diameter_residual_coverage_and_multiple_stems():
    angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    clean = trunk(angles)
    result = estimate_diameter(clean, [0, 0, 0], 1.57, 2, 1)
    assert result["status"] == "experimental"
    assert result["value_m"] == pytest.approx(0.36, abs=0.003)
    assert result["measurement_coordinate_m"] == pytest.approx(1.57)
    assert result["diagnostics"]["stable_neighbor_sections"] == 2
    assert estimate_diameter(trunk(angles[:25]), [0, 0, 0], 1.57, 2, 1)["value_m"] is None
    co_stems = np.vstack((clean, trunk(angles, center=0.5)))
    assert estimate_diameter(co_stems, [0, 0, 0], 1.57, 2, 1)["value_m"] is None
    oval = clean * [1.7, 1, 1]
    assert estimate_diameter(oval, [0, 0, 0], 1.57, 2, 1)["value_m"] is None


@pytest.mark.skipif(
    os.getenv("SPATIAL_BROWSER_ACCEPTANCE") != "1" or not SITE.is_dir(),
    reason="requires the local Site 001 source and full-resolution caches",
)
def test_actual_metric_frame_and_manual_height_comparison():
    from pye57 import E57

    repo = SpatialRepository(SITE.parent)
    source = Path("datasets/realsee/site-001/point_cloud.e57")
    scans = repo.manifest(SITE.name, "scan-manifest.json")["scans"]
    cameras = repo.manifest(SITE.name, "camera-manifest.json")["cameras"]
    frame = repo._measurement_frame(SITE.name)
    axis = frame["vertical_axis_index"]
    assert axis == np.ptp([scan["translation_m"] for scan in scans], axis=0).argmin() == 2
    vectors = [
        -quaternion_matrix(camera["rotation_wxyz"])[:, 2]
        for camera in cameras
        if camera["face"] == "u"
    ]
    assert len(vectors) == 14
    assert min(vector[axis] for vector in vectors) > 0.98
    assert frame["vertical_direction_sign"] == 1 and frame["unit"] == "m"
    with E57(str(source.resolve())) as e57:
        for index in (0, 7, 13):
            raw = e57.read_scan_raw(index, ignore_unsupported_fields=True)
            rows = np.arange(0, len(raw["cartesianX"]), 1000)
            local = np.column_stack(
                [raw[key][rows] for key in ("cartesianX", "cartesianY", "cartesianZ")]
            )
            scan = scans[index]
            world = local @ quaternion_matrix(scan["rotation_wxyz"]).T + scan["translation_m"]
            with np.load(SITE / scan["cache_asset"]) as cache:
                np.testing.assert_allclose(cache["xyz"][rows], world, atol=2e-6, rtol=0)
    measured = {
        "tree-a14e2c5a0fd7": (96077, 203148, 3.428),
        "tree-ed8f95b5e1c3": (95698, 47925, 2.702),
    }
    with np.load(SITE / scans[0]["cache_asset"]) as cache:
        all_points = cache["xyz"]
    for tree_id, (base, top, expected) in measured.items():
        tree = repo.tree(SITE.name, tree_id)
        xyz, stations = repo._tree_points(SITE.name, tree)
        context, seed = repo._measurement_context(SITE.name, tree, xyz, stations, frame)
        automated = estimate_height(
            xyz,
            context,
            axis=2,
            direction=1,
            seed=seed,
            base=None,
            top=None,
            coverage_reviewed=False,
        )
        manual = estimate_height(
            xyz,
            context,
            axis=2,
            direction=1,
            seed=seed,
            coverage_reviewed=False,
            base=all_points[base],
            top=all_points[top],
        )
        assert manual["status"] == "lower_bound"
        assert manual["value_m"] == pytest.approx(expected)
        if tree_id == "tree-ed8f95b5e1c3":
            assert automated["value_m"] - manual["value_m"] == pytest.approx(0.265, abs=0.02)
        section = estimate_diameter(xyz, manual["base_endpoint_m"], 1.3, 2, 1)
        assert section["status"] == "unavailable"
