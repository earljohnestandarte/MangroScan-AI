"""Associate visible station returns with existing full-resolution tree memberships."""

from __future__ import annotations

from typing import Any

import numpy as np

from app.spatial.projection import DEPTH_CELL_PX, DEPTH_TOLERANCE_M, station_projection
from app.spatial.sam_prompt import read_prompt_mask
from app.spatial.segmentation import nearest_surface
from app.spatial.trees import SpatialRepository

MATCH_M = 0.10
COMPETING_MARGIN_M = 0.025
MIN_RETURNS = 25
MIN_CELLS = 10
MIN_EXTENT_M = 0.30
MIN_MASK_OWNERSHIP = 0.75
MIN_MASK_FOREGROUND_SUPPORT = 0.35


def cell_runs(cells: np.ndarray) -> list[list[int]]:
    """Encode the exact occupied grid as [row, first column, exclusive end] runs."""
    ordered = np.unique(cells[:, ::-1], axis=0)
    if not len(ordered):
        return []
    split = np.flatnonzero((np.diff(ordered[:, 0]) != 0) | (np.diff(ordered[:, 1]) != 1)) + 1
    return [
        [int(run[0, 0]), int(run[0, 1]), int(run[-1, 1]) + 1] for run in np.split(ordered, split)
    ]


def scene_observations(
    repository: SpatialRepository,
    dataset_id: str,
    scene_id: str,
    *,
    candidate_prompt: str | None = None,
) -> dict[str, Any]:
    dataset = repository.dataset_path(dataset_id)
    scene = next(
        (
            row
            for row in repository.manifest(dataset_id, "scene-manifest.json")["scenes"]
            if row["scene_id"] == scene_id
        ),
        None,
    )
    if scene is None:
        raise KeyError(scene_id)
    station = int(scene["scan_index"])
    scans = {
        int(row["index"]): row
        for row in repository.manifest(dataset_id, "scan-manifest.json")["scans"]
    }
    cameras = [
        camera
        for camera in repository.manifest(dataset_id, "camera-manifest.json")["cameras"]
        if camera["scan_index"] == station
    ]
    trees = repository.segmented_tree_memberships(dataset_id)
    candidate = read_prompt_mask(dataset, candidate_prompt) if candidate_prompt else None
    if candidate and candidate[0]["scan_index"] != station:
        raise ValueError("The prompt belongs to a different scan station")
    with np.load(dataset / scans[station]["cache_asset"]) as cached:
        xyz = cached["xyz"]

    # The score here is distance to existing owned geometry, not a probability.
    # Direct ownership wins. Equidistant cross-station or shared direct points abstain.
    owner = np.full(len(xyz), -1, dtype=int)
    best = np.full(len(xyz), np.inf)
    runner_up = np.full(len(xyz), np.inf)
    reference_scan = np.full(len(xyz), -1, dtype=int)
    reference_index = np.full(len(xyz), -1, dtype=int)
    direct_count = np.zeros(len(xyz), dtype=int)
    caches = {station: xyz}
    for tree_index, (_, member) in enumerate(trees):
        direct = member.point_indices[member.scan_ids == station]
        direct_count[direct] += 1
        owner[direct], best[direct] = tree_index, -1.0
        reference_scan[direct], reference_index[direct] = station, direct
        other = member.scan_ids != station
        sources, indices = member.scan_ids[other], member.point_indices[other]
        if not len(indices):
            continue
        surfaces = []
        for scan_index in np.unique(sources):
            if scan_index not in caches:
                with np.load(dataset / scans[int(scan_index)]["cache_asset"]) as cached:
                    caches[scan_index] = cached["xyz"]
            surfaces.append(caches[scan_index][indices[sources == scan_index]])
        rows, distances, refs = nearest_surface(xyz, np.concatenate(surfaces), MATCH_M)
        beats = distances < best[rows]
        wins, loses = rows[beats], rows[~beats]
        runner_up[wins] = best[wins]
        runner_up[loses] = np.minimum(runner_up[loses], distances[~beats])
        best[wins], owner[wins] = distances[beats], tree_index
        reference_scan[wins], reference_index[wins] = sources[refs[beats]], indices[refs[beats]]
    matched = owner >= 0
    contested = (direct_count > 1) | (
        (direct_count == 0) & matched & (runner_up <= best + COMPETING_MARGIN_M)
    )
    owner[contested] = -1

    observations = []
    insufficient = []
    for camera in cameras:
        candidate_face = candidate and candidate[0]["source_image"] == camera["asset"]
        if candidate and not candidate_face:
            continue
        rows, pixels, _, visible = station_projection(xyz, camera)
        cells = (pixels / DEPTH_CELL_PX).astype(int)
        # A cell with conflicting visible owners is left transparent for all trees.
        grid_width = (camera["width"] + DEPTH_CELL_PX - 1) // DEPTH_CELL_PX
        keys = cells[:, 1] * grid_width + cells[:, 0]
        owned_visible = visible & (owner[rows] >= 0)
        assignment = np.unique(np.column_stack((keys, owner[rows]))[owned_visible], axis=0)
        unique_keys, counts = np.unique(assignment[:, 0], return_counts=True)
        blocked = np.isin(keys, np.r_[unique_keys[counts > 1], keys[visible & contested[rows]]])
        u, v = pixels.astype(int).T
        for tree_index, (tree, _) in enumerate(trees):
            projected = owner[rows] == tree_index
            if not projected.any():
                continue
            keep = projected & visible & ~blocked
            prompt_id = tree.get("image_observations", {}).get(camera["asset"], {}).get("prompt_id")
            prompt = tree["selection"].get("image_prompt") or {}
            if not prompt_id and prompt.get("source_image") == camera["asset"]:
                prompt_id = tree["selection"].get("image_prompt_id")
            if candidate_face:
                prompt_id = candidate_prompt
            mask_evidence = None
            if prompt_id:
                try:
                    metadata, mask = (
                        candidate if candidate_face else read_prompt_mask(dataset, prompt_id)
                    )
                except (FileNotFoundError, ValueError, KeyError):
                    insufficient.append(
                        {
                            "tree_id": tree["tree_id"],
                            "face": camera["face"],
                            "reason": "source_mask_unavailable",
                        }
                    )
                    continue
                if (
                    mask.shape != (camera["height"], camera["width"])
                    or metadata["source_image"] != camera["asset"]
                ):
                    insufficient.append(
                        {
                            "tree_id": tree["tree_id"],
                            "face": camera["face"],
                            "reason": "source_mask_calibration_mismatch",
                        }
                    )
                    continue
                foreground = mask[v, u].astype(bool) & visible
                keep &= foreground
                known = foreground & (owned_visible | contested[rows])
                ownership = int(keep.sum()) / max(int(known.sum()), 1)
                foreground_support = int(keep.sum()) / max(int(foreground.sum()), 1)
                mask_evidence = {
                    "assigned_foreground_fraction": round(ownership, 4),
                    "visible_foreground_fraction": round(foreground_support, 4),
                }
                # A newly linked mask must be unambiguous among known owners and
                # have actual foreground support. A source prompt was part of
                # creating the existing membership and remains a proposal.
                if (candidate_face or camera["asset"] in tree.get("image_observations", {})) and (
                    ownership < MIN_MASK_OWNERSHIP
                    or foreground_support < MIN_MASK_FOREGROUND_SUPPORT
                ):
                    insufficient.append(
                        {
                            "tree_id": tree["tree_id"],
                            "face": camera["face"],
                            "reason": "mask_has_insufficient_or_competing_surface_support",
                            **mask_evidence,
                        }
                    )
                    continue
            support = rows[keep]
            refs = np.unique(
                np.column_stack((reference_scan[support], reference_index[support])), axis=0
            )
            occupied = np.unique(cells[keep], axis=0)
            extent = float(np.linalg.norm(np.ptp(xyz[support], axis=0))) if len(support) else 0.0
            if len(refs) < MIN_RETURNS or len(occupied) < MIN_CELLS or extent < MIN_EXTENT_M:
                insufficient.append(
                    {
                        "tree_id": tree["tree_id"],
                        "face": camera["face"],
                        "reason": "insufficient_visible_geometric_support",
                        "visible_returns": len(support),
                    }
                )
                continue
            anchor = pixels[keep][
                np.argmin(np.linalg.norm(pixels[keep] - np.median(pixels[keep], axis=0), axis=1))
            ]
            foreign = reference_scan[support] != station
            observations.append(
                {
                    "tree_id": tree["tree_id"],
                    "color": tree.get("display_color", "#ffbf51"),
                    "scene_id": scene_id,
                    "face": camera["face"],
                    "size_px": [camera["width"], camera["height"]],
                    "anchor_px": anchor.tolist(),
                    "runs": cell_runs(occupied),
                    "confidence": {
                        "status": "geometrically_supported",
                        "mode": "mask_and_surface" if prompt_id else "surface_projection",
                        "mask_support": mask_evidence,
                        "projected_returns": int(projected.sum()),
                        "occluded_returns": int((projected & ~visible).sum()),
                        "visible_support": len(support),
                        "direct_returns": int((~foreign).sum()),
                        "cross_station_returns": int(foreign.sum()),
                        "independent_member_returns": len(refs),
                        "image_cells": len(occupied),
                        "extent_m": round(extent, 3),
                        "median_cross_station_distance_m": (
                            round(float(np.median(best[support][foreign])), 4)
                            if foreign.any()
                            else None
                        ),
                    },
                    "provenance": {
                        "image": camera["asset"],
                        "camera_guid": camera["guid"],
                        "scan_guid": scans[station]["guid"],
                        "scan_index": station,
                        "membership": tree["membership"],
                        "reference_scan_indices": np.unique(refs[:, 0]).tolist(),
                        "prompt_id": prompt_id,
                    },
                }
            )
    return {
        "scene_id": scene_id,
        "observations": observations,
        "insufficient": insufficient,
        "method": {
            "version": "station_surface_v1",
            "depth_cell_px": DEPTH_CELL_PX,
            "depth_tolerance_m": DEPTH_TOLERANCE_M,
            "surface_match_m": MATCH_M,
            "competing_margin_m": COMPETING_MARGIN_M,
            "min_member_returns": MIN_RETURNS,
            "min_cells": MIN_CELLS,
            "min_extent_m": MIN_EXTENT_M,
            "min_linked_mask_ownership": MIN_MASK_OWNERSHIP,
            "min_linked_mask_foreground_support": MIN_MASK_FOREGROUND_SUPPORT,
        },
    }
