"""Calibrated E57 pinhole projection and station-local depth evidence."""

from __future__ import annotations

from typing import Any

import numpy as np

DEPTH_CELL_PX = 8
DEPTH_TOLERANCE_M = 0.075


def quaternion_matrix(wxyz: list[float]) -> np.ndarray:
    """Active rotation from camera/scan local coordinates to E57 world coordinates."""
    q = np.asarray(wxyz, dtype=float)
    norm = np.linalg.norm(q)
    if q.shape != (4,) or not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Expected a finite, nonzero E57 w,x,y,z quaternion")
    w, x, y, z = q / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def world_to_camera(xyz: np.ndarray, camera: dict[str, Any]) -> np.ndarray:
    # Cache XYZ is already in the common world frame. With row vectors, @ R is
    # the inverse of local-to-world @ R.T. Camera positions are world positions.
    return (xyz - np.asarray(camera["translation_m"])) @ quaternion_matrix(camera["rotation_wxyz"])


def camera_to_image(local: np.ndarray, camera: dict[str, Any]) -> tuple[np.ndarray, ...]:
    depth = -local[:, 2]
    fx = camera["focal_length_m"] / camera["pixel_width_m"]
    fy = camera["focal_length_m"] / camera["pixel_height_m"]
    cx, cy = camera["principal_point_px"]
    with np.errstate(divide="ignore", invalid="ignore"):
        return cx + fx * local[:, 0] / depth, cy - fy * local[:, 1] / depth, depth


def project_points(xyz: np.ndarray, camera: dict[str, Any]) -> tuple[np.ndarray, ...]:
    return camera_to_image(world_to_camera(xyz, camera), camera)


def station_projection(
    xyz: np.ndarray, camera: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return in-face source rows, continuous pixels, depths, and visible flags."""
    u, v, depth = project_points(xyz, camera)
    width, height = camera["width"], camera["height"]
    in_frame = (depth > 0) & (u >= 0) & (v >= 0) & (u < width) & (v < height)
    rows = np.flatnonzero(in_frame)
    pixels = np.column_stack((u[rows], v[rows]))
    depths = depth[rows]
    cell = (pixels / DEPTH_CELL_PX).astype(int)
    grid = np.full(
        (
            (height + DEPTH_CELL_PX - 1) // DEPTH_CELL_PX,
            (width + DEPTH_CELL_PX - 1) // DEPTH_CELL_PX,
        ),
        np.inf,
    )
    cx, cy = cell.T
    np.minimum.at(grid, (cy, cx), depths)
    return rows, pixels, depths, depths <= grid[cy, cx] + DEPTH_TOLERANCE_M
