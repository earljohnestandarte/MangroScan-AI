"""Metric measurements from full-resolution E57 returns."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

MIN_SUPPORT = 5


def connected_returns(xyz, seed):
    """Remove isolated returns and keep a locally connected stem/canopy surface."""
    if len(xyz) < MIN_SUPPORT:
        return xyz[:0]
    _, first, inverse = np.unique(
        np.floor(xyz / 0.04).astype(int), axis=0, return_index=True, return_inverse=True
    )
    samples = xyz[first]
    graph = cKDTree(samples).sparse_distance_matrix(
        cKDTree(samples), 0.16, output_type="coo_matrix"
    )
    _, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    if seed is None:
        label = int(sizes.argmax())
    else:
        reliable = sizes[labels] >= MIN_SUPPORT
        if not reliable.any():
            return xyz[:0]
        distance = np.linalg.norm(samples - seed, axis=1)
        distance[~reliable] = np.inf
        i = distance.argmin()
        if distance[i] > 0.45:
            return xyz[:0]
        label = labels[i]
    component = xyz[labels[inverse] == label]
    density = cKDTree(component).query_ball_point(component, 0.15, return_length=True)
    return component[density >= MIN_SUPPORT]


def terrain_base(context, stem_xy):
    """Fit a local ground plane to low returns from a ring around the stem."""
    if not len(context):
        return None, {}
    xy = context[:, :2] - stem_xy
    radius = np.linalg.norm(xy, axis=1)
    local = context[(radius >= 0.25) & (radius <= 0.85)]
    if len(local) < 20:
        return None, {"local_ground_returns": len(local)}
    groups = np.floor((local[:, :2] - stem_xy) / 0.18).astype(int)
    _, inverse = np.unique(groups, axis=0, return_inverse=True)
    floor = []
    for group in np.unique(inverse):
        cell = local[inverse == group]
        if len(cell) >= 3:
            floor.append(np.r_[np.median(cell[:, :2], axis=0), np.quantile(cell[:, 2], 0.15)])
    if len(floor) < 8:
        return None, {"ground_cells": len(floor)}
    points = np.asarray(floor)
    design = np.column_stack((points[:, :2] - stem_xy, np.ones(len(points))))
    rng = np.random.default_rng(18)
    best = np.zeros(len(points), dtype=bool)
    for _ in range(96):
        rows = rng.choice(len(points), 3, replace=False)
        if abs(np.linalg.det(design[rows])) < 1e-4:
            continue
        fit = np.linalg.solve(design[rows], points[rows, 2])
        if np.linalg.norm(fit[:2]) > 0.9:
            continue
        inliers = abs(design @ fit - points[:, 2]) <= 0.065
        if inliers.sum() > best.sum():
            best = inliers
    metrics = {"ground_cells": len(points), "ground_inlier_cells": int(best.sum())}
    if best.sum() < max(6, 0.55 * len(points)):
        return None, metrics
    angles = np.arctan2(design[best, 1], design[best, 0])
    if np.diff(np.r_[np.sort(angles), angles.min() + 2 * np.pi]).max() >= np.pi:
        return None, metrics
    fit, *_ = np.linalg.lstsq(design[best], points[best, 2], rcond=None)
    metrics["ground_rmse_m"] = round(
        float(np.sqrt(np.mean((design[best] @ fit - points[best, 2]) ** 2))), 4
    )
    return float(fit[2]), metrics


def snap_endpoint(pick, xyz, label):
    point = np.asarray(pick, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all() or not len(xyz):
        raise ValueError(f"Invalid {label} endpoint")
    distance, index = cKDTree(xyz).query(point)
    if distance > 0.12:
        raise ValueError(f"The {label} must be within 12 cm of an eligible full-resolution return")
    return xyz[index].astype(float), round(float(distance), 4)


def estimate_height(
    xyz, context, *, axis, direction, seed, base, top, coverage_reviewed, legacy=False
) -> dict[str, Any]:
    if coverage_reviewed and (base is None or top is None or legacy):
        raise ValueError(
            "Complete canopy review requires both manual endpoints on a segmented tree"
        )
    horizontal = [i for i in range(3) if i != axis]
    order = [*horizontal, axis]
    sign = np.array([1, 1, direction])
    local = xyz[:, order] * sign
    origin = None if seed is None else np.asarray(seed)[order] * sign
    connected = connected_returns(local, origin)
    quality = {"connected_returns": len(connected), "excluded_returns": len(xyz) - len(connected)}
    observed_span = None
    if not legacy and len(local) >= 20:
        density = cKDTree(local).query_ball_point(local, 0.15, return_length=True)
        supported = local[density >= MIN_SUPPORT, 2]
        if len(supported) >= 20:
            low_elevation, high_elevation = np.quantile(supported, [0.05, 0.95])
            observed_span = round(float(high_elevation - low_elevation), 3)
    flags = []
    methods = {}
    endpoints = {}
    if base is not None:
        # Manual base corrections may use measured ground just outside the tree membership.
        candidates = np.vstack((xyz, context))
        if origin is not None and len(local):
            radial = np.linalg.norm(candidates[:, horizontal] - origin[:2], axis=1)
            height = candidates[:, axis] * direction
            candidates = candidates[
                (radial <= 0.85) & (height <= np.quantile(local[:, 2], 0.05) + 0.50)
            ]
        base_xyz, quality["base_snap_m"] = snap_endpoint(base, candidates, "base")
        methods["base"] = "operator-picked E57 return"
    elif len(connected):
        low = connected[connected[:, 2] <= np.quantile(connected[:, 2], 0.20)]
        stem_xy = np.median(low[:, :2], axis=0) if origin is None else origin[:2]
        ground, metrics = terrain_base(context[:, order] * sign, stem_xy)
        quality.update(metrics)
        base_xyz = np.empty(3)
        if ground is not None and -0.15 <= low[:, 2].min() - ground <= 0.55:
            base_xyz[order] = np.r_[stem_xy, ground] * sign
            methods["base"] = "local low-return ground plane at the stem"
        elif legacy and not len(context):
            level = np.quantile(connected[:, 2], 0.005)
            base_xyz[order] = low[np.abs(low[:, 2] - level).argmin()] * sign
            methods["base"] = "0.5th percentile supported return in legacy selection"
        else:
            base_xyz = None
        flags.append("base_requires_review")
    else:
        base_xyz = None
    if top is not None:
        top_xyz, quality["top_snap_m"] = snap_endpoint(top, xyz, "canopy")
        methods["top"] = "operator-picked E57 membership return"
    elif len(connected) and np.ptp(connected[:, 2]) >= 0.30:
        index = connected[:, 2].argmax()
        if legacy:
            level = np.quantile(connected[:, 2], 0.995)
            index = np.abs(connected[:, 2] - level).argmin()
        top_local = connected[index]
        top_xyz = np.empty(3)
        top_xyz[order] = top_local * sign
        quality["top_neighborhood_returns"] = int(
            (np.linalg.norm(connected - top_local, axis=1) <= 0.15).sum()
        )
        methods["top"] = (
            "99.5th percentile supported return in legacy selection"
            if legacy
            else "highest locally supported return connected to stem"
        )
    else:
        top_xyz = None
    if base_xyz is not None:
        endpoints["base_endpoint_m"] = base_xyz.tolist()
    if top_xyz is not None:
        endpoints["top_endpoint_m"] = top_xyz.tolist()
    value = (
        None
        if base_xyz is None or top_xyz is None
        else ((top_xyz[axis] - base_xyz[axis]) * direction)
    )
    if value is not None and value <= 0 and (base is not None or top is not None):
        raise ValueError("The canopy endpoint must be above the base")
    available = value is not None and value > 0
    if not coverage_reviewed:
        flags.append("complete_canopy_coverage_unconfirmed")
    if top_xyz is None:
        flags.append("supported_canopy_endpoint_missing")
    return {
        "status": ("complete_estimate" if coverage_reviewed else "lower_bound")
        if available
        else "unavailable",
        "value_m": round(float(value), 3) if available else None,
        "observed_segment_vertical_span_m": observed_span,
        "reason": None if available else "A supported local base and canopy endpoint are required.",
        "method": "Vertical separation of the local base and highest supported canopy return",
        "endpoint_methods": methods,
        "canopy_coverage": "operator_reviewed_complete" if coverage_reviewed else "unconfirmed",
        "quality_flags": flags,
        "diagnostics": quality,
        **endpoints,
    }


def fit_circle(points):
    """Deterministic three-point consensus followed by robust radial least squares."""
    if len(points) < 20:
        return None
    points = np.unique(np.round(points, 3), axis=0)
    if len(points) < 20:
        return None
    rng = np.random.default_rng(51)
    best = np.zeros(len(points), dtype=bool)
    for _ in range(256):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        matrix = 2 * np.stack((b - a, c - a))
        if abs(np.linalg.det(matrix)) < 1e-5:
            continue
        offset = np.linalg.solve(matrix, [np.sum((b - a) ** 2), np.sum((c - a) ** 2)])
        radius = np.linalg.norm(offset)
        if not 0.01 <= radius <= 1:
            continue
        inliers = np.abs(np.linalg.norm(points - a - offset, axis=1) - radius) < 0.018
        if inliers.sum() > best.sum():
            best, guess = inliers, np.r_[a + offset, radius]
    if best.sum() < 12:
        return None

    def residual(params, data):
        return np.linalg.norm(data - params[:2], axis=1) - params[2]

    fit = least_squares(residual, guess, args=(points[best],), loss="soft_l1", f_scale=0.008).x
    errors = residual(fit, points)
    inliers = abs(errors) <= max(0.012, min(0.022, 0.12 * fit[2]))
    if inliers.sum() < 12 or not 0.01 <= fit[2] <= 1:
        return None
    delta = points[inliers] - fit[:2]
    angles = np.sort(np.mod(np.arctan2(delta[:, 1], delta[:, 0]), 2 * np.pi))
    gap = float(np.degrees(np.diff(np.r_[angles, angles[0] + 2 * np.pi]).max()))
    return {
        "fit": fit,
        "inlier_count": int(inliers.sum()),
        "inlier_fraction": float(inliers.mean()),
        "rms_residual_m": float(np.sqrt(np.mean(errors[inliers] ** 2))),
        "angular_coverage_deg": 360 - gap,
        "angular_coverage_bins_of_12": len(np.unique((angles * 6 / np.pi).astype(int))),
    }


def estimate_diameter(xyz, base, height, axis, direction, *, separation=0.12) -> dict[str, Any]:
    coordinate = base[axis] + direction * height
    horizontal = [i for i in range(3) if i != axis]
    slices = [
        xyz[abs(xyz[:, axis] - (coordinate + direction * offset)) <= 0.04][:, horizontal]
        for offset in (0, -separation, separation)
    ]
    result = {
        "status": "unavailable",
        "value_m": None,
        "measurement_height_above_local_base_m": round(height, 4),
        "measurement_coordinate_m": float(coordinate),
        "method": "Consensus circle and robust radial fit in an 8 cm horizontal section",
        "protocol": "horizontal_trunk_diameter_at_recorded_elevation",
        "quality_flags": ["prop_root_and_branch_clearance_requires_operator_review"],
        "diagnostics": {
            "section_return_count": len(slices[0]),
            "section_thickness_m": 0.08,
            "neighbor_separation_m": separation,
        },
    }
    fit = fit_circle(slices[0])
    if fit is None:
        return {**result, "reason": "The section has too few usable returns for a circle fit."}
    center = fit.pop("fit")
    result["diagnostics"].update({k: round(v, 4) for k, v in fit.items()})
    if fit["inlier_fraction"] < 0.78 or fit["rms_residual_m"] > min(0.015, center[2] * 0.10):
        return {
            **result,
            "reason": "The section may include multiple stems, roots, or irregular wood.",
        }
    if fit["angular_coverage_deg"] < 245 or fit["angular_coverage_bins_of_12"] < 8:
        return {**result, "reason": "The measured arc leaves too much of the trunk hidden."}
    neighbors = [fit_circle(section) for section in slices[1:]]
    stable = [
        bool(
            item
            and item["inlier_fraction"] >= 0.65
            and item["angular_coverage_deg"] >= 180
            and abs(item["fit"][2] - center[2]) <= max(0.02, 0.18 * center[2])
            and np.linalg.norm(item["fit"][:2] - center[:2]) <= max(0.045, 0.3 * center[2])
        )
        for item in neighbors
    ]
    result["diagnostics"]["stable_neighbor_sections"] = sum(stable)
    if not all(stable):
        return {**result, "reason": "Neighboring sections do not support a stable trunk profile."}
    xyz_center = np.empty(3)
    xyz_center[axis], xyz_center[horizontal] = coordinate, center[:2]
    return {
        **result,
        "status": "experimental",
        "value_m": round(float(2 * center[2]), 3),
        "center_m": xyz_center.tolist(),
        "radius_m": float(center[2]),
    }


def diameter_section_inliers(xyz, center, radius, axis):
    """Identify the measured central-section returns supporting the fitted radius."""
    horizontal = [i for i in range(3) if i != axis]
    radial = np.linalg.norm(xyz[:, horizontal] - np.asarray(center)[horizontal], axis=1)
    tolerance = max(0.012, min(0.022, 0.12 * radius))
    return (abs(radial - radius) <= tolerance) & (abs(xyz[:, axis] - center[axis]) <= 0.04)


def find_diameter_section(stem, context, base, axis, direction, upper_m):
    """Search contiguous sections using independently observed surfaces of one stem.

    Context consists of (scan ID, full-resolution rows, XYZ), and has already been
    restricted to stations with evidence for the tree and screened for competing trees.
    """
    horizontal = [i for i in range(3) if i != axis]
    samples = np.arange(0.65, min(upper_m - 0.16, 3.0), 0.02)
    heights = sorted(samples, key=lambda h: abs(h - 1.3))
    attempted = 0
    for height in heights:
        z = base[axis] + direction * height
        primary = stem[abs(stem[:, axis] - z) <= 0.04][:, horizontal]
        anchor = fit_circle(primary)
        if (
            anchor is None
            or anchor["inlier_fraction"] < 0.78
            or anchor["angular_coverage_deg"] < 115
            or anchor["angular_coverage_bins_of_12"] < 4
        ):
            continue
        seed = anchor["fit"]
        if seed[2] > 0.45:
            continue
        sections = {}
        for station, rows, points in context:
            slab = abs(points[:, axis] - z) <= 0.14
            local = np.linalg.norm(points[:, horizontal] - seed[:2], axis=1) <= seed[2] + 0.05
            keep = slab & local
            if keep.any():
                sections[station] = (rows[keep], points[keep])
        if len(sections) < 3:
            continue
        attempted += 1
        joined = np.concatenate([item[1] for item in sections.values()])
        result = estimate_diameter(joined, base, float(height), axis, direction, separation=0.09)
        if result["value_m"] is None:
            continue
        center = np.asarray(result["center_m"])[horizontal]
        radius = result["radius_m"]
        if np.linalg.norm(center - seed[:2]) > 0.035 or abs(radius - seed[2]) > 0.035:
            continue
        refs = []
        for station, (rows, points) in sections.items():
            inliers = diameter_section_inliers(points, result["center_m"], radius, axis)
            if inliers.any():
                refs.append({"scan_index": station, "point_indices": rows[inliers].tolist()})
        # Remove each contributing station in turn and refit the central slice.
        # Broad collective coverage and a stable radius must survive this check.
        deviations = []
        supported = [item for item in refs if len(item["point_indices"]) >= 5]
        for item in supported:
            rest = np.concatenate(
                [
                    points[abs(points[:, axis] - z) <= 0.04][:, horizontal]
                    for station, (_, points) in sections.items()
                    if station != item["scan_index"]
                ]
            )
            fit = fit_circle(rest)
            if fit and fit["angular_coverage_deg"] >= 180 and fit["inlier_fraction"] >= 0.72:
                deviations.append(abs(float(fit["fit"][2] - radius)))
        if len(supported) < 3 or len(deviations) < 3 or max(deviations) > max(0.009, 0.16 * radius):
            continue
        result["method"] = (
            "Multi-station consensus circle with adjacent sections and station holdouts"
        )
        result["diagnostics"].update(
            {
                "stations_with_inliers": len(refs),
                "stations_with_5_or_more_inliers": len(supported),
                "successful_station_holdouts": len(deviations),
                "max_holdout_radius_difference_m": round(max(deviations), 4),
                "candidate_sections_tested": attempted,
            }
        )
        result["section_source_rows"] = refs
        return result, attempted
    return None, attempted
