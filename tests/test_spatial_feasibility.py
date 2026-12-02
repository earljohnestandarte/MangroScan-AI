import numpy as np
import tifffile

from app.spatial.dng import cfa_rgb
from app.spatial.feasibility import components, cross_station_pairs, render, rotation
from app.spatial.rig_pose import fit_seed, score_pose


def test_exact_cfa_output_preserves_channels_and_16_bit_range(tmp_path):
    raw = np.tile(np.array([[65530, 65532], [65534, 20]], dtype=np.uint16), (10, 21))
    path = tmp_path / "mosaic.tiff"
    tifffile.imwrite(path, raw, photometric=32803,
                     extratags=[(33422, "B", 4, (0, 1, 1, 2), False)])
    with tifffile.TiffFile(path) as source:
        rgb, stride = cfa_rgb(source.pages[0], 17, target=True)
    assert stride is None
    assert rgb.shape == (8, 17, 3)
    assert rgb.dtype == np.uint16
    assert np.all(rgb == [65530, 65533, 20])


def test_rig_rotation_and_mask_cover_only_supported_latitudes():
    image = np.full((64, 132, 3), 120, dtype=np.uint8)
    pixels, mask, focal, basis = render(image, 0, 0, 32, 90, 128, 180, (0.25, 0.75))
    assert np.allclose(basis, np.eye(3))
    assert np.isclose(focal, 16)
    assert mask[16, 16] == 255
    assert (pixels[mask == 255] == 120).all()
    assert (pixels[mask == 0] == 0).all()
    _, up_mask, _, up_basis = render(image, 0, 90, 32, 90, 128, 180, (0.25, 0.75))
    assert up_mask[16, 16] == 0
    assert np.allclose(up_basis[:, 2], [0, -1, 0])
    assert np.isclose(np.linalg.det(rotation(45, -20)), 1)


def test_virtual_view_preserves_upright_source_order():
    image = np.broadcast_to(np.arange(64, dtype=np.uint8)[:, None, None], (64, 128, 3))
    flat, _, _, _ = render(image, 0, 0, 32, 80, 128, 180, (0, 1))
    up, _, _, _ = render(image, 0, 35, 32, 80, 128, 180, (0, 1))
    assert flat[8, 16, 0] < flat[24, 16, 0]
    assert up[16, 16, 0] < flat[16, 16, 0]


def test_exhaustive_pairs_exclude_all_rig_siblings():
    views = [{"name": f"{slot}/{source}.png", "station_id": source}
             for source in "abc" for slot in range(2)]
    pairs = cross_station_pairs(views)
    assert len(pairs) == 12
    assert all(a.split("/")[1] != b.split("/")[1] for a, b in pairs)
    assert components("abcd", [("a", "b"), ("b", "c")]) == [["a", "b", "c"], ["d"]]


def test_rig_pose_from_one_view_projects_into_held_out_slot():
    rng = np.random.default_rng(42)
    xyz = rng.uniform([-2, -2, 4], [2, 2, 8], (30, 3))
    seed = {"focal_pixels": 300, "size": 640, "rig_from_camera_rotation": rotation(0, 0)}
    other = seed | {"rig_from_camera_rotation": rotation(25, 10)}
    expected_t = np.array([0.2, -0.3, 0.6])
    seed_points = xyz + expected_t
    seed_pixels = seed_points[:, :2] / seed_points[:, 2:] * 300 + 320
    pose = fit_seed(xyz[:16], seed_pixels[:16], seed)
    assert pose is not None
    second_points = (xyz[16:] + expected_t) @ other["rig_from_camera_rotation"]
    second_pixels = second_points[:, :2] / second_points[:, 2:] * 300 + 320
    assert np.max(score_pose(xyz[16:], second_pixels, other, pose)) < 1e-3
