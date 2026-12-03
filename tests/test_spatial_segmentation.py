from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from app.spatial.sam_prompt import Sam2PromptService
from app.spatial.segmentation import PointMembership, stem_seeded_membership
from app.spatial.trees import SpatialRepository


def write_dataset(root: Path, xyz: np.ndarray, *, stride: int = 2) -> Path:
    dataset = root / "site"
    (dataset / "scan-cache").mkdir(parents=True)
    np.savez_compressed(
        dataset / "scan-cache/scan-00.npz",
        xyz=xyz.astype(np.float32),
        rgb=np.zeros_like(xyz, dtype=np.uint8),
    )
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
                        "valid_finite_points": len(xyz),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (dataset / "point-cloud-manifest.json").write_text(
        json.dumps(
            {
                "sampling_stride": stride,
                "vertical_axis_index": 2,
                "vertical_direction_sign": 1,
            }
        ),
        encoding="utf-8",
    )
    return dataset


def cylinder(center_x: float) -> np.ndarray:
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    heights = np.linspace(0, 4, 81)
    return np.asarray(
        [
            [center_x + 0.14 * np.cos(angle), 0.14 * np.sin(angle), height]
            for height in heights
            for angle in angles
        ]
    )


def test_height_base_pick_below_truncated_stem(tmp_path: Path) -> None:
    stem = cylinder(0)
    stem = stem[stem[:, 2] >= 1.8]
    xyz = np.vstack((stem, [[0.14, 0, 0], [2, 0, 0]]))
    dataset = write_dataset(tmp_path, xyz)
    repository = SpatialRepository(tmp_path)
    membership = PointMembership(np.zeros(len(stem), dtype=np.uint16), np.arange(len(stem)))
    tree = repository._segmented_record(
        "site", "tree-truncated", membership,
        {"method": "manual", "seed_m": [0.14, 0, 2.0]},
        notes=None, ambiguous_with=[],
    )
    repository._write(dataset / "trees.json", {"schema_version": "2.0.0", "trees": [tree]})

    with pytest.raises(ValueError, match="full-resolution return"):
        repository.measure_height("site", tree["tree_id"], base=[2, 0, 0])
    saved = repository.measure_height("site", tree["tree_id"], base=[0.14, 0, 0])
    height = saved["measurements"]["height"]
    assert height["status"] == "lower_bound"
    assert height["value_m"] == pytest.approx(4.0)
    assert height["endpoint_cache_rows"]["base"] == {"scan_index": 0, "point_index": len(stem)}
    assert height["same_cloud_comparison"]["automation"]["value_m"] is None
    measured = repository.measure_diameter("site", tree["tree_id"], height_above_base_m=2.5)
    diameter = measured["measurements"]["trunk_diameter"]
    assert diameter["value_m"] == pytest.approx(0.28, abs=0.002)
    rows = diameter["section_source_rows"]
    assert len(rows) == 1 and rows[0]["scan_index"] == 0
    assert len(rows[0]["point_indices"]) >= 20
    assert np.all(np.abs(xyz[rows[0]["point_indices"], 2] - 2.5) <= 0.04)


def test_stem_segmentation_persists_provenance_and_rejects_overlap(tmp_path: Path) -> None:
    xyz = np.concatenate([cylinder(0), cylinder(1.5)])
    write_dataset(tmp_path, xyz)
    repository = SpatialRepository(tmp_path)
    first = repository.create_segmented_tree(
        "site",
        seed_m=[0.14, 0, 0.2],
        scan_indices=[0],
        max_height_m=5,
        crown_radius_m=0.65,
        notes="synthetic test stem",
    )
    assert first["point_count"] > 1_000
    assert first["membership"]["format"] == "npz_scan_id_and_full_resolution_point_index"
    assert (tmp_path / "site" / first["membership"]["asset"]).is_file()
    membership = repository.tree_membership("site", repository.tree("site", first["tree_id"]))
    assert membership.count == first["point_count"]
    assert set(membership.scan_ids.tolist()) == {0}
    assert membership.point_indices.max() < len(xyz)

    with pytest.raises(ValueError, match="overlaps existing tree assignments"):
        repository.create_segmented_tree(
            "site",
            seed_m=[0.14, 0, 0.2],
            scan_indices=[0],
            max_height_m=5,
            crown_radius_m=0.65,
        )

    second = repository.create_segmented_tree(
        "site",
        seed_m=[1.64, 0, 0.2],
        scan_indices=[0],
        max_height_m=5,
        crown_radius_m=0.65,
    )
    assert second["display_color"] != first["display_color"]
    preview = repository.preview_instances("site")
    assert {item["tree_id"] for item in preview["instances"]} == {
        first["tree_id"],
        second["tree_id"],
    }
    assert all(item["preview_point_indices"] for item in preview["instances"])


def test_manual_remove_and_merge_preserve_target_tree_id(tmp_path: Path) -> None:
    xyz = np.concatenate([cylinder(0), cylinder(1.5)])
    write_dataset(tmp_path, xyz)
    repository = SpatialRepository(tmp_path)
    first = repository.create_segmented_tree(
        "site", seed_m=[0.14, 0, 0.2], scan_indices=[0], max_height_m=5, crown_radius_m=0.65
    )
    second = repository.create_segmented_tree(
        "site", seed_m=[1.64, 0, 0.2], scan_indices=[0], max_height_m=5, crown_radius_m=0.65
    )
    original_count = first["point_count"]
    refined = repository.refine_tree(
        "site",
        first["tree_id"],
        operation="remove",
        center_m=[0, 0, 2],
        radius_m=0.2,
        scan_indices=[0],
        allow_ambiguous=False,
    )
    assert refined["tree_id"] == first["tree_id"]
    assert refined["point_count"] < original_count
    merged = repository.merge_trees("site", first["tree_id"], [second["tree_id"]])
    assert merged["tree_id"] == first["tree_id"]
    assert repository.tree("site", second["tree_id"])["merged_into"] == first["tree_id"]


def test_image_prompt_cannot_assign_a_detached_surface(tmp_path: Path) -> None:
    stem = cylinder(0)
    detached = cylinder(0.87)
    detached = detached[(detached[:, 2] > 2.5) & (detached[:, 2] < 3)]
    dataset = write_dataset(tmp_path, np.concatenate([stem, detached]))
    rows = np.arange(len(stem) + len(detached), dtype=np.uint32)
    options = {
        "vertical_axis": 2,
        "up_sign": 1,
        "scan_indices": [0],
        "max_height_m": 5,
        "crown_radius_m": 1.3,
    }
    mixed = PointMembership(np.zeros(len(rows), np.uint16), rows)
    membership, _ = stem_seeded_membership(
        dataset, [0.14, 0, 0.2], prompt_membership=mixed, **options
    )
    assert membership.count > 1_000
    assert membership.point_indices.max() < len(stem)
    detached_only = PointMembership(np.zeros(len(detached), np.uint16), rows[len(stem) :])
    with pytest.raises(ValueError, match="lacks visible geometric support"):
        stem_seeded_membership(dataset, [0.14, 0, 0.2], prompt_membership=detached_only, **options)


def test_sam2_prompt_projects_mask_to_original_scan_indices(tmp_path: Path) -> None:
    xyz = np.asarray([[0, 0, -2], [0.2, 0, -2], [2, 0, -2]], dtype=np.float32)
    dataset = write_dataset(tmp_path, xyz)
    (dataset / "cubemaps").mkdir()
    Image.new("RGB", (64, 64), "forestgreen").save(dataset / "cubemaps/scan-00-f.jpg")
    (dataset / "camera-manifest.json").write_text(
        json.dumps(
            {
                "cameras": [
                    {
                        "scan_index": 0,
                        "face": "f",
                        "asset": "cubemaps/scan-00-f.jpg",
                        "rotation_wxyz": [1, 0, 0, 0],
                        "translation_m": [0, 0, 0],
                        "focal_length_m": 0.032,
                        "pixel_width_m": 0.001,
                        "pixel_height_m": 0.001,
                        "principal_point_px": [32, 32],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    checkpoint = tmp_path / "sam2.1_t.pt"
    checkpoint.write_bytes(b"test checkpoint")

    class FakeSam:
        def predict(self, source: str, **kwargs):
            assert source.endswith("scan-00-f.jpg")
            assert kwargs["points"] == [[[32, 32], [60, 32]]]
            assert kwargs["labels"] == [[1, 0]]
            mask = torch.zeros((1, 64, 64))
            mask[:, 20:45, 20:45] = 1
            return [
                SimpleNamespace(
                    masks=SimpleNamespace(data=mask),
                    boxes=SimpleNamespace(conf=torch.tensor([0.9])),
                )
            ]

    service = Sam2PromptService(checkpoint, model_factory=lambda _: FakeSam())
    result = service.prompt(
        dataset,
        scan_index=0,
        face="f",
        positive_points_px=[[32, 32]],
        negative_points_px=[[60, 32]],
        box_px=[16, 16, 48, 48],
    )
    assert result["model"] == "sam2.1_t.pt"
    assert result["projected_full_resolution_point_count"] == 2
    assert result["suggested_seed_m"] == [0.0, 0.0, -2.0]
    assert (dataset / result["membership_asset"]).is_file()
    assert (dataset / "segmentation-prompts" / f"{result['prompt_id']}.jpg").is_file()
