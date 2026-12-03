from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.neighbors import KDTree


@dataclass(frozen=True)
class PointMembership:
    """Full-resolution E57 cache references, never preview point references."""

    scan_ids: np.ndarray
    point_indices: np.ndarray

    def __post_init__(self) -> None:
        if self.scan_ids.shape != self.point_indices.shape:
            raise ValueError("Membership scan and point arrays must have the same shape")

    @property
    def count(self) -> int:
        return int(len(self.scan_ids))

    def keys(self) -> np.ndarray:
        return (self.scan_ids.astype(np.uint64) << 32) | self.point_indices.astype(np.uint64)

    def unique(self) -> PointMembership:
        if not self.count:
            return self
        order = np.argsort(self.keys())
        keys = self.keys()[order]
        keep = np.r_[True, keys[1:] != keys[:-1]]
        return PointMembership(self.scan_ids[order][keep], self.point_indices[order][keep])


def write_membership(dataset: Path, tree_id: str, membership: PointMembership) -> dict[str, Any]:
    directory = dataset / "tree-memberships"
    directory.mkdir(parents=True, exist_ok=True)
    relative = Path("tree-memberships") / f"{tree_id}.npz"
    target = dataset / relative
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    membership = membership.unique()
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                scan_ids=membership.scan_ids.astype(np.uint16),
                point_indices=membership.point_indices.astype(np.uint32),
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    return {
        "asset": relative.as_posix(),
        "format": "npz_scan_id_and_full_resolution_point_index",
        "point_count": membership.count,
        "sha256": digest,
        "source": "full-resolution transformed E57 scan caches",
    }


def read_membership(dataset: Path, metadata: dict[str, Any]) -> PointMembership:
    path = (dataset / metadata["asset"]).resolve()
    if not path.is_relative_to(dataset.resolve()):
        raise ValueError("Membership asset escapes the dataset")
    with np.load(path) as stored:
        result = PointMembership(
            stored["scan_ids"].astype(np.uint16), stored["point_indices"].astype(np.uint32)
        )
    if result.count != int(metadata["point_count"]):
        raise ValueError("Membership count does not match tree metadata")
    return result


def load_membership_points(
    dataset: Path, membership: PointMembership
) -> tuple[np.ndarray, list[int]]:
    manifest = json.loads((dataset / "scan-manifest.json").read_text(encoding="utf-8"))
    cache_by_scan = {int(item["index"]): item["cache_asset"] for item in manifest["scans"]}
    points: list[np.ndarray] = []
    associated: list[int] = []
    for scan_id in np.unique(membership.scan_ids):
        index = int(scan_id)
        selected = membership.point_indices[membership.scan_ids == scan_id].astype(np.int64)
        with np.load(dataset / cache_by_scan[index]) as cache:
            if len(selected) and int(selected.max()) >= len(cache["xyz"]):
                raise ValueError("Membership references a point outside its source scan")
            points.append(cache["xyz"][selected])
        associated.append(index)
    return (np.concatenate(points) if points else np.empty((0, 3), dtype=np.float32), associated)


def membership_bounds(dataset: Path, membership: PointMembership) -> tuple[np.ndarray, list[int]]:
    xyz, scans = load_membership_points(dataset, membership)
    if not len(xyz):
        raise ValueError("A tree membership cannot be empty")
    return np.asarray([xyz.min(axis=0), xyz.max(axis=0)]), scans


def nearest_surface(
    xyz: np.ndarray, reference: np.ndarray, tolerance_m: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find matches only inside the padded bounds of an observed surface."""
    if not len(reference):
        return np.empty(0, int), np.empty(0), np.empty(0, int)
    lower = reference.min(axis=0) - tolerance_m
    upper = reference.max(axis=0) + tolerance_m
    rows = np.flatnonzero(((xyz >= lower) & (xyz <= upper)).all(axis=1))
    if not len(rows):
        return rows, np.empty(0), np.empty(0, int)
    distance, index = KDTree(reference).query(xyz[rows], k=1)
    keep = distance[:, 0] <= tolerance_m
    return rows[keep], distance[keep, 0], index[keep, 0]


def _cluster_slice(horizontal: np.ndarray, *, eps: float = 0.18, minimum: int = 4) -> np.ndarray:
    if len(horizontal) < minimum:
        return np.full(len(horizontal), -1, dtype=int)
    return DBSCAN(eps=eps, min_samples=minimum, algorithm="kd_tree", n_jobs=1).fit_predict(
        horizontal
    )


def stem_seeded_membership(
    dataset: Path,
    seed_m: list[float],
    *,
    vertical_axis: int,
    up_sign: int,
    scan_indices: list[int] | None = None,
    max_height_m: float = 15.0,
    crown_radius_m: float = 2.5,
    prompt_membership: PointMembership | None = None,
) -> tuple[PointMembership, dict[str, Any]]:
    """Segment connected horizontal clusters upward from a local stem seed.

    Thin horizontal sections keep neighboring stems separate. Connections may widen above the
    stem to retain branches/crown returns, while a conservative radial limit reduces crown
    bridging. Low sections use a wider link for prop roots and nearby co-stems. This is an
    operator proposal, not an automatic botanical classification.
    """

    seed = np.asarray(seed_m, dtype=float)
    if seed.shape != (3,) or not np.isfinite(seed).all():
        raise ValueError("A finite XYZ stem seed is required")
    if not 1.0 <= max_height_m <= 40.0 or not 0.3 <= crown_radius_m <= 8.0:
        raise ValueError("Segmentation height or crown radius is outside the supported range")
    horizontal_axes = [axis for axis in range(3) if axis != vertical_axis]
    seed_xy = seed[horizontal_axes]
    scan_manifest = json.loads((dataset / "scan-manifest.json").read_text(encoding="utf-8"))
    allowed = set(scan_indices) if scan_indices is not None else None
    if prompt_membership is not None and not prompt_membership.count:
        raise ValueError("The image prompt has no visible E57 returns")
    prompt_scans = set(prompt_membership.scan_ids.tolist()) if prompt_membership else set()
    supported_prompt = False
    selected_scans: list[np.ndarray] = []
    selected_indices: list[np.ndarray] = []
    base_estimates: list[float] = []
    section_centers: list[list[float]] = []

    for scan in scan_manifest["scans"]:
        scan_id = int(scan["index"])
        if allowed is not None and scan_id not in allowed:
            continue
        with np.load(dataset / scan["cache_asset"]) as cache:
            xyz = cache["xyz"]
        xy = xyz[:, horizontal_axes]
        radial = np.linalg.norm(xy - seed_xy, axis=1)
        local = radial <= min(0.75, crown_radius_m)
        if local.sum() < 30:
            continue
        elevation = xyz[:, vertical_axis] * up_sign
        # The local low percentile follows uneven terrain without using the site-wide minimum.
        base = float(np.quantile(elevation[local], 0.015))
        base_estimates.append(base)
        height = elevation - base
        candidate = (radial <= crown_radius_m) & (height >= -0.15) & (height <= max_height_m)
        candidate_indices = np.flatnonzero(candidate)
        if not len(candidate_indices):
            continue

        prompted = np.zeros(len(candidate_indices), dtype=bool)
        if scan_id in prompt_scans:
            rows = prompt_membership.point_indices[prompt_membership.scan_ids == scan_id]
            prompted = np.isin(candidate_indices, rows)
        accepted = np.zeros(len(candidate_indices), dtype=bool)
        last_xy = seed_xy.reshape(1, 2)
        stem_centers: list[np.ndarray] = []
        slice_width = 0.22
        for lower in np.arange(0.18, max_height_m, slice_width):
            in_slice = (height[candidate_indices] >= lower) & (
                height[candidate_indices] < lower + slice_width
            )
            positions = np.flatnonzero(in_slice)
            if not len(positions):
                continue
            points_xy = xy[candidate_indices[positions]]
            labels = _cluster_slice(points_xy)
            accepted_here: list[np.ndarray] = []
            previous_section = KDTree(last_xy)
            for label in np.unique(labels[labels >= 0]):
                members = positions[labels == label]
                cluster_xy = xy[candidate_indices[members]]
                center = np.median(cluster_xy, axis=0)
                link = float(previous_section.query(cluster_xy, k=1, return_distance=True)[0].min())
                low_link = 0.65 if lower < 1.0 else 0.34 if lower < 3.0 else 0.48
                radial_cap = min(crown_radius_m, 1.0 + max(0.0, lower - 2.0) * 0.22)
                link_limit = low_link * (1.5 if prompted[members].mean() >= 0.35 else 1.0)
                if link <= link_limit and np.linalg.norm(center - seed_xy) <= radial_cap:
                    accepted[members] = True
                    accepted_here.append(cluster_xy)
                    if 0.35 <= lower <= 2.2:
                        stem_centers.append(center)
            if accepted_here:
                last_xy = np.concatenate(accepted_here)

        if scan_id in prompt_scans:
            supported = prompted & accepted
            if supported.sum() < 25:
                continue
            # Expand only around returns supported independently by the stem grow
            # and the visible image mask. A detached mask patch has no ownership.
            surface = KDTree(xyz[candidate_indices[supported]])
            near = surface.query_radius(xyz[candidate_indices], r=0.12, count_only=True) > 0
            accepted = (accepted | prompted) & near
            supported_prompt = True
        chosen = candidate_indices[accepted]
        if len(chosen):
            selected_scans.append(np.full(len(chosen), scan_id, dtype=np.uint16))
            selected_indices.append(chosen.astype(np.uint32))
            section_centers.extend(center.tolist() for center in stem_centers)

    if prompt_membership is not None and not supported_prompt:
        raise ValueError("The image mask lacks visible geometric support near the stem seed")
    if not selected_indices:
        raise ValueError("No connected stem neighborhood was found at the selected seed")
    result = PointMembership(
        np.concatenate(selected_scans), np.concatenate(selected_indices)
    ).unique()
    if result.count < 30:
        raise ValueError("Segmentation contains fewer than 30 full-resolution points")
    diagnostics = {
        "algorithm": "stem_seeded_horizontal_sections_dbscan_region_growing_v2",
        "seed_m": seed.tolist(),
        "local_base_elevation_m": round(float(np.median(base_estimates)), 4),
        "horizontal_section_width_m": 0.22,
        "cluster_epsilon_m": 0.18,
        "stem_section_centers": section_centers[:100],
        "max_height_m": max_height_m,
        "crown_radius_m": crown_radius_m,
        "prop_root_link_radius_m": 0.65,
        "sam_prompt_geometric_dilation_m": 0.12 if supported_prompt else None,
        "limitations": [
            "overlapping crowns may require manual removal or an explicit ambiguous assignment",
            "occluded branches cannot be recovered where the E57 has no returns",
            "multiple stems are retained only when their cross-sections remain connected "
            "to the seed",
            "uneven terrain is approximated by a local low elevation percentile",
        ],
    }
    return result, diagnostics


def sphere_membership(
    dataset: Path, center_m: list[float], radius_m: float, scan_indices: list[int] | None = None
) -> PointMembership:
    center = np.asarray(center_m, dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all() or not 0.01 <= radius_m <= 5.0:
        raise ValueError("Refinement requires a finite center and a radius from 0.01 to 5 m")
    manifest = json.loads((dataset / "scan-manifest.json").read_text(encoding="utf-8"))
    allowed = set(scan_indices) if scan_indices is not None else None
    scans, indices = [], []
    for scan in manifest["scans"]:
        scan_id = int(scan["index"])
        if allowed is not None and scan_id not in allowed:
            continue
        with np.load(dataset / scan["cache_asset"]) as cache:
            xyz = cache["xyz"]
        chosen = np.flatnonzero(np.linalg.norm(xyz - center, axis=1) <= radius_m)
        if len(chosen):
            scans.append(np.full(len(chosen), scan_id, dtype=np.uint16))
            indices.append(chosen.astype(np.uint32))
    return PointMembership(
        np.concatenate(scans) if scans else np.empty(0, dtype=np.uint16),
        np.concatenate(indices) if indices else np.empty(0, dtype=np.uint32),
    )
