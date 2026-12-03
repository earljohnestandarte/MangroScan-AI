from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

from app.spatial.association import scene_observations
from app.spatial.projection import project_points, quaternion_matrix, station_projection
from app.spatial.segmentation import PointMembership, write_membership
from app.spatial.trees import SpatialRepository

SITE = Path("outputs/spatial/site-001")


def test_wxyz_inverse_and_separate_pixel_pitches():
    rotation = [np.sqrt(0.5), 0, np.sqrt(0.5), 0]
    matrix = quaternion_matrix(rotation)
    position = [11, 2, 3]
    # An explicit 90-degree active turn about +Y sends camera -Z to world -X.
    world = np.array([[8, 2, 3], [8, 3, 2], [14, 2, 3]])
    camera = {
        "rotation_wxyz": rotation,
        "translation_m": position,
        "focal_length_m": 0.003,
        "pixel_width_m": 0.001,
        "pixel_height_m": 0.0005,
        "principal_point_px": [13, 17],
    }
    u, v, depth = project_points(world, camera)
    np.testing.assert_allclose(u, [13, 14, 13])
    np.testing.assert_allclose(v, [17, 15, 17])
    np.testing.assert_allclose(depth, [3, 3, -3])
    np.testing.assert_allclose(matrix, quaternion_matrix([-2 * x for x in rotation]))
    with pytest.raises(ValueError, match="quaternion"):
        quaternion_matrix([0, 0, 0, 0])


def make_site(root: Path):
    dataset = root / "test-site"
    dataset.mkdir()
    repo = SpatialRepository(root)

    def write(name, data):
        repo._write(dataset / name, data)

    def stem(x):
        return np.array([[x, y, -2] for y in np.linspace(-0.55, 0.55, 94)])

    first, second = stem(-0.25), stem(0.25)
    reference = np.concatenate((first, second))
    camera = {
        "face": "f",
        "rotation_wxyz": [1, 0, 0, 0],
        "translation_m": [0, 0, 0],
        "width": 512,
        "height": 512,
        "focal_length_m": 0.256,
        "pixel_width_m": 0.001,
        "pixel_height_m": 0.001,
        "principal_point_px": [256, 256],
    }
    # Closer foreground and deeper background lie along the same rays as the
    # first tree. Slightly displaced neighboring station returns are real rows.
    other = np.concatenate((reference + [0.01, 0, 0], first[::13] * 0.75, first * 1.4))
    write(
        "scan-manifest.json",
        {
            "scans": [
                {"index": i, "guid": f"scan-guid-{i}", "cache_asset": f"{i}.npz"} for i in range(3)
            ]
        },
    )
    write(
        "scene-manifest.json",
        {"scenes": [{"scan_index": i, "scene_id": f"scan-{i}"} for i in range(3)]},
    )
    write(
        "camera-manifest.json",
        {
            "cameras": [
                {**camera, "scan_index": i, "guid": f"camera-{i}", "asset": f"{i}.jpg"}
                for i in range(3)
            ]
        },
    )
    np.savez(dataset / "0.npz", xyz=reference)
    np.savez(dataset / "1.npz", xyz=other)
    np.savez(dataset / "2.npz", xyz=other[len(reference) :])
    write(
        "trees.json",
        {
            "trees": [
                {
                    "tree_id": f"tree-{i}",
                    "selection": {},
                    "display_color": "#abcdef",
                    "membership": write_membership(
                        dataset,
                        f"tree-{i}",
                        PointMembership(
                            np.zeros(94, dtype=np.uint16),
                            np.arange(i * 94, (i + 1) * 94, dtype=np.uint32),
                        ),
                    ),
                }
                for i in range(2)
            ]
        },
    )
    (dataset / "segmentation-prompts").mkdir()
    for name, interval in [("left", slice(220, 230)), ("both", slice(210, 310))]:
        mask = np.zeros((512, 512), dtype=bool)
        mask[:, interval] = True
        write(
            f"segmentation-prompts/prompt-{name}.json", {"source_image": "1.jpg", "scan_index": 1}
        )
        np.savez(
            dataset / f"segmentation-prompts/prompt-{name}.npz",
            mask=np.packbits(mask),
            mask_shape=mask.shape,
        )
    return repo


def test_cross_station_visibility_link_persistence_and_ambiguity(tmp_path):
    repo = make_site(tmp_path)
    primary = scene_observations(repo, "test-site", "scan-0")
    secondary = scene_observations(repo, "test-site", "scan-1")
    assert {item["tree_id"] for item in primary["observations"]} == {"tree-0", "tree-1"}
    left = next(item for item in secondary["observations"] if item["tree_id"] == "tree-0")
    assert left["confidence"]["occluded_returns"] > 0
    assert 25 < left["confidence"]["cross_station_returns"] < 94
    assert left["confidence"]["direct_returns"] == 0
    assert left["provenance"]["reference_scan_indices"] == [0]
    assert scene_observations(repo, "test-site", "scan-2")["observations"] == []
    membership = PointMembership(np.ones(94, np.uint16), np.arange(94, dtype=np.uint32))
    assert repo._cross_scan_duplicate("test-site", membership) == "tree-0"

    validated = scene_observations(repo, "test-site", "scan-1", candidate_prompt="prompt-left")
    assert [row["tree_id"] for row in validated["observations"]] == ["tree-0"]
    ambiguous = scene_observations(repo, "test-site", "scan-1", candidate_prompt="prompt-both")
    assert ambiguous["observations"] == []
    assert all("competing" in row["reason"] for row in ambiguous["insufficient"])
    repo.link_image_observation("test-site", validated["observations"][0])
    stored = SpatialRepository(tmp_path).tree("test-site", "tree-0")
    assert stored["image_observations"]["1.jpg"]["prompt_id"] == "prompt-left"
    linked = scene_observations(repo, "test-site", "scan-1")["observations"]
    assert next(row for row in linked if row["tree_id"] == "tree-0")["confidence"]["mode"] == (
        "mask_and_surface"
    )
    assert repo.tree_membership("test-site", stored).count == 94


@pytest.mark.skipif(
    os.getenv("SPATIAL_BROWSER_ACCEPTANCE") != "1" or not SITE.is_dir(),
    reason="requires the actual E57 dataset and SPATIAL_BROWSER_ACCEPTANCE=1",
)
def test_site_001_camera_conventions_and_landmark_alignment():
    repo = SpatialRepository(SITE.parent)
    scans = repo.manifest(SITE.name, "scan-manifest.json")["scans"]
    cameras = repo.manifest(SITE.name, "camera-manifest.json")["cameras"]
    # Face vectors in scanner coordinates. Image-right and image-down also
    # verify face roll around the optical axis, including both poles.
    face_frames = {
        "f": ([0, 0, 1], [1, 0, 0], [0, 1, 0]),
        "r": ([1, 0, 0], [0, 0, -1], [0, 1, 0]),
        "b": ([0, 0, -1], [-1, 0, 0], [0, 1, 0]),
        "l": ([-1, 0, 0], [0, 0, 1], [0, 1, 0]),
        "u": ([0, -1, 0], [1, 0, 0], [0, 0, 1]),
        "d": ([0, 1, 0], [1, 0, 0], [0, 0, -1]),
    }
    assert len(cameras) == 84
    for camera in cameras:
        scan = scans[camera["scan_index"]]
        assert camera["associated_scan_guid"] == scan["guid"]
        np.testing.assert_allclose(camera["translation_m"], scan["translation_m"], atol=1e-7)
        relative = quaternion_matrix(scan["rotation_wxyz"]).T @ quaternion_matrix(
            camera["rotation_wxyz"]
        )
        forward, right, down = face_frames[camera["face"]]
        np.testing.assert_allclose(
            relative, np.column_stack([right, -np.array(down), -np.array(forward)]), atol=1e-6
        )

    # Independently selected landmark rectangles on the original JPEGs.
    # Search local translation using matching E57 RGB returns and blurred JPEG
    # colors. The argmin is a patch alignment residual, not a pointwise RMSE.
    landmarks = [
        (0, "f", "White sack", (720, 1350, 1000, 1775)),
        (0, "f", "Dark trunk knot", (1080, 660, 1220, 925)),
        (1, "f", "Wooden platform", (1350, 1240, 1710, 1390)),
        (7, "l", "Foreground bamboo platform", (30, 1220, 575, 1580)),
        (7, "l", "White sack", (1400, 1220, 1770, 1590)),
        (0, "d", "Grey rock", (360, 555, 575, 795)),
    ]
    report = []
    for scan, face, label, (left, top, right, bottom) in landmarks:
        camera = next(c for c in cameras if c["scan_index"] == scan and c["face"] == face)
        with np.load(SITE / scans[scan]["cache_asset"]) as data:
            rows, pixels, _, visible = station_projection(data["xyz"], camera)
            u, v = pixels.astype(int).T
            keep = visible & (u >= left) & (u < right) & (v >= top) & (v < bottom)
            u, v, rgb = u[keep], v[keep], data["rgb"][rows[keep]].astype(float)
        with Image.open(SITE / camera["asset"]) as image:
            jpeg = np.asarray(image.filter(ImageFilter.GaussianBlur(4)))

        def error(dx, dy, jpeg=jpeg, u=u, v=v, rgb=rgb):
            return float(np.quantile(np.abs(jpeg[v + dy, u + dx] - rgb).mean(axis=1), 0.55))

        score, dx, dy = min(
            (error(dx, dy), dx, dy) for dx in range(-24, 25, 2) for dy in range(-24, 25, 2)
        )
        assert len(u) > 300
        assert np.hypot(dx, dy) <= 8, (label, dx, dy)
        report.append(
            {
                "label": label,
                "image": camera["asset"],
                "xyxy_px": [left, top, right, bottom],
                "visible_returns": len(u),
                "best_offset_px": [dx, dy],
                "residual_before": round(error(0, 0), 3),
                "residual_at_best": round(score, 3),
            }
        )
    destination = SITE.parent.parent / "spatial-validation" / "association-landmark-alignment.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
