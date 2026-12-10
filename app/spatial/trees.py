from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from app.spatial.age import GrowthModelRegistry as GrowthModelRegistry
from app.spatial.age import growth_model_registry, initial_age_result
from app.spatial.measurements import (
    connected_returns,
    diameter_section_inliers,
    estimate_diameter,
    estimate_height,
    find_diameter_section,
)
from app.spatial.sam_prompt import read_prompt
from app.spatial.segmentation import (
    PointMembership,
    load_membership_points,
    membership_bounds,
    nearest_surface,
    read_membership,
    sphere_membership,
    stem_seeded_membership,
    write_membership,
)

INSTANCE_COLORS = (
    "#ff6b57",
    "#57c7ff",
    "#d7f45b",
    "#c77dff",
    "#ffb347",
    "#52e0b7",
    "#ff70b7",
    "#8da2ff",
)


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def unknown_species_record() -> dict[str, Any]:
    return {
        "scientific_name": None,
        "common_name": None,
        "taxonomic_level": "unknown",
        "identification_method": "unknown",
        "identification_status": "unknown",
        "qualitative_confidence": "not_applicable",
        "visual_evidence": [],
        "image_references": [],
        "notes": None,
        "verification_status": "unidentified",
        "name": None,
        "status": "unknown",
        "source": "unknown",
    }


class SpatialRepository:
    """Atomic JSON persistence for spatial datasets and manually curated trees."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._lock = threading.RLock()

    def dataset_path(self, dataset_id: str) -> Path:
        safe = dataset_id.strip()
        if (
            not safe
            or safe in {".", "..", "cache", "datasets"}
            or any(
                c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
                for c in safe
            )
        ):
            raise ValueError("Invalid dataset id")
        isolated = self.root / "datasets" / safe
        legacy = self.root / safe
        if isolated.exists():
            return isolated
        if legacy.exists():
            return legacy
        return isolated

    def dataset_profile_id(self, dataset_id: str) -> str | None:
        manifest_path = self.dataset_path(dataset_id) / "dataset-manifest.json"
        if not manifest_path.is_file():
            return "realsee_site_001_v3" if dataset_id == "site-001" else None
        manifest = self._read(manifest_path)
        profile = manifest.get("profile")
        if isinstance(profile, dict) and profile.get("matched") and profile.get("profile_id"):
            return str(profile["profile_id"])
        source = manifest.get("source") or {}
        if (
            str(source.get("sha256", "")).lower()
            == "2c0fd31efecd43adde72dc4d62b7f85e681e8c826bdb44680a7c03d2f2935fff"
        ):
            return "realsee_site_001_v3"
        return "realsee_site_001_v3" if dataset_id == "site-001" else None

    def list_datasets(self) -> list[dict[str, Any]]:
        found: dict[str, dict[str, Any]] = {}
        if not self.root.exists():
            return []
        for pattern in ("*/dataset-manifest.json", "datasets/*/dataset-manifest.json"):
            for manifest in sorted(self.root.glob(pattern)):
                parent_name = manifest.parent.name
                if parent_name in {"cache", "datasets"}:
                    continue
                data = self._read(manifest)
                did = str(data.get("dataset_id") or parent_name)
                found[did] = data
        return list(found.values())

    def delete_dataset(self, dataset_id: str) -> None:
        target = self.dataset_path(dataset_id)
        if not target.exists():
            raise FileNotFoundError(dataset_id)
        import shutil
        shutil.rmtree(target)

    def dataset(self, dataset_id: str) -> dict[str, Any]:
        return self._read(self.dataset_path(dataset_id) / "dataset-manifest.json")

    def manifest(self, dataset_id: str, name: str) -> Any:
        allowed = {
            "scan-manifest.json",
            "camera-manifest.json",
            "scene-manifest.json",
            "point-cloud-manifest.json",
            "validation-report.json",
        }
        if name not in allowed:
            raise ValueError("Unsupported manifest")
        manifest = self._read(self.dataset_path(dataset_id) / name)
        if name == "point-cloud-manifest.json":
            evidence = manifest.get("vertical_axis_evidence", {})
            vector = evidence.get("cubemap_up_mean_world_vector")
            if vector and "camera_forward_axis" not in evidence:
                # Existing previews recorded camera +Z. Correct the interpretation
                # without rewriting the preview, source, or measurement history.
                manifest["vertical_direction_sign"] *= -1
                evidence["cubemap_up_mean_world_vector"] = [-component for component in vector]
                evidence["camera_forward_axis"] = "-Z"
                manifest["legacy_vertical_direction_corrected"] = True
        return manifest

    def trees(self, dataset_id: str) -> list[dict[str, Any]]:
        path = self.dataset_path(dataset_id) / "trees.json"
        return self._read(path).get("trees", []) if path.exists() else []

    def tree(self, dataset_id: str, tree_id: str) -> dict[str, Any]:
        for tree in self.trees(dataset_id):
            if tree["tree_id"] == tree_id:
                return tree
        raise KeyError(tree_id)

    def create_tree(
        self,
        dataset_id: str,
        *,
        bounds_min: list[float],
        bounds_max: list[float],
        scan_indices: list[int] | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        dataset = self.dataset_path(dataset_id)
        minimum = np.asarray(bounds_min, dtype=float)
        maximum = np.asarray(bounds_max, dtype=float)
        if (
            minimum.shape != (3,)
            or maximum.shape != (3,)
            or not np.isfinite([minimum, maximum]).all()
            or np.any(minimum >= maximum)
        ):
            raise ValueError("Selection bounds must be finite XYZ values with min < max")
        xyz, associated = load_selection(dataset, minimum, maximum, scan_indices)
        if len(xyz) < 30:
            raise ValueError("Selection contains fewer than 30 measured points")
        tree_id = f"tree-{uuid.uuid4().hex[:12]}"
        tree = {
            "tree_id": tree_id,
            "dataset_id": dataset_id,
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "selection": {
                "method": "manual_axis_aligned_bounds",
                "bounds_min_m": minimum.tolist(),
                "bounds_max_m": maximum.tolist(),
                "scan_indices": scan_indices,
            },
            "point_count": int(len(xyz)),
            "associated_scan_stations": associated,
            "measured_bounds_m": [xyz.min(axis=0).tolist(), xyz.max(axis=0).tolist()],
            "species": unknown_species_record(),
            "measurements": {},
            "age": initial_age_result(),
            "validation_status": "manually_segmented_unverified",
            "notes": notes,
        }
        with self._lock:
            trees = self.trees(dataset_id)
            trees.append(tree)
            self._write(dataset / "trees.json", {"schema_version": "1.0.0", "trees": trees})
        return tree

    def _legacy_membership(self, dataset: Path, tree: dict[str, Any]) -> PointMembership:
        selection = tree["selection"]
        minimum = np.asarray(selection["bounds_min_m"])
        maximum = np.asarray(selection["bounds_max_m"])
        allowed = set(selection.get("scan_indices") or []) or None
        manifest = self._read(dataset / "scan-manifest.json")
        scans, indices = [], []
        for scan in manifest["scans"]:
            scan_id = int(scan["index"])
            if allowed is not None and scan_id not in allowed:
                continue
            with np.load(dataset / scan["cache_asset"]) as cached:
                xyz = cached["xyz"]
            chosen = np.flatnonzero(np.logical_and(xyz >= minimum, xyz <= maximum).all(axis=1))
            if len(chosen):
                scans.append(np.full(len(chosen), scan_id, dtype=np.uint16))
                indices.append(chosen.astype(np.uint32))
        return PointMembership(
            np.concatenate(scans) if scans else np.empty(0, dtype=np.uint16),
            np.concatenate(indices) if indices else np.empty(0, dtype=np.uint32),
        )

    def tree_membership(self, dataset_id: str, tree: dict[str, Any]) -> PointMembership:
        dataset = self.dataset_path(dataset_id)
        metadata = tree.get("membership")
        return (
            read_membership(dataset, metadata)
            if metadata
            else self._legacy_membership(dataset, tree)
        )

    def segmented_tree_memberships(
        self, dataset_id: str
    ) -> list[tuple[dict[str, Any], PointMembership]]:
        with self._lock:
            return [
                (tree, self.tree_membership(dataset_id, tree))
                for tree in self.trees(dataset_id)
                if tree.get("membership")
                and tree.get("lifecycle_status", "active") == "active"
                and tree.get("validation_status") != "rejected"
            ]

    def link_image_observation(self, dataset_id: str, observation: dict[str, Any]) -> None:
        provenance = observation["provenance"]
        with self._lock:
            trees = self.trees(dataset_id)
            tree = next((item for item in trees if item["tree_id"] == observation["tree_id"]), None)
            if tree is None:
                raise KeyError(observation["tree_id"])
            if (
                tree.get("lifecycle_status", "active") != "active"
                or tree.get("validation_status") == "rejected"
                or tree.get("membership") != provenance["membership"]
            ):
                raise ValueError("The tree changed while checking the mask. Retry the association.")
            for other in trees:
                if (
                    other["tree_id"] == tree["tree_id"]
                    or other.get("lifecycle_status", "active") != "active"
                ):
                    continue
                selection = other["selection"]
                linked_prompts = {
                    entry["prompt_id"] for entry in other.get("image_observations", {}).values()
                }
                linked_prompts.add(selection.get("image_prompt_id"))
                if provenance["prompt_id"] in linked_prompts:
                    raise ValueError("This image prompt is already linked to another tree")
            tree.setdefault("image_observations", {})[provenance["image"]] = {
                "prompt_id": provenance["prompt_id"],
                "confidence_at_link": observation["confidence"],
                "provenance_at_link": provenance,
                "linked_at": utc_now(),
            }
            tree["updated_at"] = utc_now()
            self._write(
                self.dataset_path(dataset_id) / "trees.json",
                {"schema_version": "2.0.0", "trees": trees},
            )

    def _overlaps(
        self,
        dataset_id: str,
        membership: PointMembership,
        *,
        exclude: set[str] | None = None,
    ) -> dict[str, int]:
        keys = membership.keys()
        overlaps: dict[str, int] = {}
        for tree in self.trees(dataset_id):
            if tree["tree_id"] in (exclude or set()) or tree.get("lifecycle_status") in {
                "removed",
                "merged",
            }:
                continue
            other = self.tree_membership(dataset_id, tree)
            count = int(np.intersect1d(keys, other.keys(), assume_unique=False).size)
            if count:
                overlaps[tree["tree_id"]] = count
        return overlaps

    def _segmented_record(
        self,
        dataset_id: str,
        tree_id: str,
        membership: PointMembership,
        selection: dict[str, Any],
        *,
        notes: str | None,
        ambiguous_with: list[str],
    ) -> dict[str, Any]:
        dataset = self.dataset_path(dataset_id)
        membership_metadata = write_membership(dataset, tree_id, membership)
        bounds, associated = membership_bounds(dataset, membership)
        active_count = sum(
            tree.get("lifecycle_status", "active") == "active" for tree in self.trees(dataset_id)
        )
        return {
            "tree_id": tree_id,
            "dataset_id": dataset_id,
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "display_color": INSTANCE_COLORS[active_count % len(INSTANCE_COLORS)],
            "selection": selection,
            "membership": membership_metadata,
            "point_count": membership.count,
            "associated_scan_stations": associated,
            "measured_bounds_m": bounds.tolist(),
            "species": unknown_species_record(),
            "measurements": {},
            "age": initial_age_result(),
            "validation_status": "assisted_segmentation_unverified",
            "lifecycle_status": "active",
            "ambiguous_with": ambiguous_with,
            "notes": notes,
        }

    def _cross_scan_duplicate(self, dataset_id: str, membership: PointMembership) -> str | None:
        dataset = self.dataset_path(dataset_id)
        for tree in self.trees(dataset_id):
            if not tree.get("membership") or tree.get("lifecycle_status", "active") != "active":
                continue
            existing = self.tree_membership(dataset_id, tree)
            # Exact source-row checks handle same-station ownership. For a different
            # station, require substantial close overlap in both directions.
            novel = ~np.isin(membership.scan_ids, existing.scan_ids)
            if novel.sum() < 30:
                continue
            candidate, _ = load_membership_points(
                dataset,
                PointMembership(membership.scan_ids[novel], membership.point_indices[novel]),
            )
            reference, _ = load_membership_points(dataset, existing)
            rows, _, anchors = nearest_surface(candidate, reference, 0.06)
            distinct_anchors = len(np.unique(anchors))
            if len(rows) >= max(30, 0.6 * len(candidate)) and distinct_anchors >= max(
                25, 0.20 * len(reference)
            ):
                return tree["tree_id"]
        return None

    def create_segmented_tree(
        self,
        dataset_id: str,
        *,
        seed_m: list[float] | None,
        scan_indices: list[int] | None,
        max_height_m: float,
        crown_radius_m: float,
        image_prompt_id: str | None = None,
        allow_ambiguous: bool = False,
        notes: str | None = None,
    ) -> dict[str, Any]:
        dataset = self.dataset_path(dataset_id)
        prompt_metadata = None
        prompt_membership = None
        if image_prompt_id:
            prompt_metadata, prompt_membership = read_prompt(dataset, image_prompt_id)
            seed_m = seed_m or prompt_metadata.get("suggested_seed_m")
            scan_indices = scan_indices or [int(prompt_metadata["scan_index"])]
        if seed_m is None:
            raise ValueError("A stem seed or image prompt with a projected seed is required")
        manifest = self.manifest(dataset_id, "point-cloud-manifest.json")
        membership, diagnostics = stem_seeded_membership(
            dataset,
            seed_m,
            vertical_axis=int(manifest["vertical_axis_index"]),
            up_sign=int(manifest.get("vertical_direction_sign", 1)),
            scan_indices=scan_indices,
            max_height_m=max_height_m,
            crown_radius_m=crown_radius_m,
            prompt_membership=prompt_membership,
        )
        selection = {
            "method": "stem_seeded_geometric_segmentation",
            "seed_m": list(seed_m),
            "scan_indices": scan_indices,
            "image_prompt_id": image_prompt_id,
            "image_prompt": prompt_metadata,
            "diagnostics": diagnostics,
        }
        with self._lock:
            if image_prompt_id and any(
                image_prompt_id == entry["prompt_id"]
                for saved in self.trees(dataset_id)
                if saved.get("lifecycle_status", "active") == "active"
                for entry in saved.get("image_observations", {}).values()
            ):
                raise ValueError("This image prompt is already linked to an existing tree")
            overlaps = self._overlaps(dataset_id, membership)
            if overlaps and not allow_ambiguous:
                summary = ", ".join(
                    f"{tree_id} ({count} points)" for tree_id, count in overlaps.items()
                )
                raise ValueError(f"Segmentation overlaps existing tree assignments: {summary}")
            duplicate = self._cross_scan_duplicate(dataset_id, membership)
            if duplicate:
                raise ValueError(
                    f"Possible cross-station duplicate of {duplicate}. "
                    "Review the existing tree's panorama observations."
                )
            tree = self._segmented_record(
                dataset_id,
                f"tree-{uuid.uuid4().hex[:12]}",
                membership,
                selection,
                notes=notes,
                ambiguous_with=list(overlaps),
            )
            trees = self.trees(dataset_id)
            trees.append(tree)
            self._write(dataset / "trees.json", {"schema_version": "2.0.0", "trees": trees})
        return tree

    def _replace_membership(
        self, dataset_id: str, tree: dict[str, Any], membership: PointMembership
    ) -> dict[str, Any]:
        if membership.count < 30:
            raise ValueError("An edited tree must retain at least 30 measured points")
        dataset = self.dataset_path(dataset_id)
        tree["membership"] = write_membership(dataset, tree["tree_id"], membership)
        bounds, scans = membership_bounds(dataset, membership)
        tree["point_count"] = membership.count
        tree["measured_bounds_m"] = bounds.tolist()
        tree["associated_scan_stations"] = scans
        tree["updated_at"] = utc_now()
        tree["validation_status"] = "manually_refined_unverified"
        tree["measurements"] = {}
        tree["age"] = initial_age_result()
        return tree

    def refine_tree(
        self,
        dataset_id: str,
        tree_id: str,
        *,
        operation: str,
        center_m: list[float],
        radius_m: float,
        scan_indices: list[int] | None,
        allow_ambiguous: bool,
    ) -> dict[str, Any]:
        with self._lock:
            trees = self.trees(dataset_id)
            tree = next((item for item in trees if item["tree_id"] == tree_id), None)
            if tree is None:
                raise KeyError(tree_id)
            current = self.tree_membership(dataset_id, tree)
            brush = sphere_membership(
                self.dataset_path(dataset_id), center_m, radius_m, scan_indices
            )
            current_keys, brush_keys = current.keys(), brush.keys()
            if operation == "add":
                combined_keys = np.union1d(current_keys, brush_keys)
                membership = PointMembership(
                    (combined_keys >> 32).astype(np.uint16), combined_keys.astype(np.uint32)
                )
                overlaps = self._overlaps(dataset_id, membership, exclude={tree_id})
                if overlaps and not allow_ambiguous:
                    raise ValueError("Added points are already assigned to another tree")
                tree["ambiguous_with"] = sorted(set(tree.get("ambiguous_with", [])) | set(overlaps))
            elif operation == "remove":
                remaining = np.setdiff1d(current_keys, brush_keys)
                membership = PointMembership(
                    (remaining >> 32).astype(np.uint16), remaining.astype(np.uint32)
                )
            else:
                raise ValueError("Refinement operation must be add or remove")
            self._replace_membership(dataset_id, tree, membership)
            self._write(
                self.dataset_path(dataset_id) / "trees.json",
                {"schema_version": "2.0.0", "trees": trees},
            )
            return tree

    def split_tree(
        self, dataset_id: str, tree_id: str, *, center_m: list[float], radius_m: float
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        with self._lock:
            trees = self.trees(dataset_id)
            tree = next((item for item in trees if item["tree_id"] == tree_id), None)
            if tree is None:
                raise KeyError(tree_id)
            current = self.tree_membership(dataset_id, tree)
            brush = sphere_membership(self.dataset_path(dataset_id), center_m, radius_m)
            moved_keys = np.intersect1d(current.keys(), brush.keys())
            remaining_keys = np.setdiff1d(current.keys(), moved_keys)
            if len(moved_keys) < 30 or len(remaining_keys) < 30:
                raise ValueError("Both split instances must contain at least 30 measured points")
            moved = PointMembership(
                (moved_keys >> 32).astype(np.uint16), moved_keys.astype(np.uint32)
            )
            remaining = PointMembership(
                (remaining_keys >> 32).astype(np.uint16), remaining_keys.astype(np.uint32)
            )
            self._replace_membership(dataset_id, tree, remaining)
            new_id = f"tree-{uuid.uuid4().hex[:12]}"
            new_tree = self._segmented_record(
                dataset_id,
                new_id,
                moved,
                {
                    "method": "manual_split",
                    "split_from": tree_id,
                    "center_m": center_m,
                    "radius_m": radius_m,
                },
                notes=f"Manually split from {tree_id}; operator review required.",
                ambiguous_with=[],
            )
            trees.append(new_tree)
            self._write(
                self.dataset_path(dataset_id) / "trees.json",
                {"schema_version": "2.0.0", "trees": trees},
            )
            return tree, new_tree

    def merge_trees(self, dataset_id: str, target_id: str, source_ids: list[str]) -> dict[str, Any]:
        with self._lock:
            trees = self.trees(dataset_id)
            target = next((item for item in trees if item["tree_id"] == target_id), None)
            sources = [item for item in trees if item["tree_id"] in set(source_ids)]
            if target is None or len(sources) != len(set(source_ids)) or target_id in source_ids:
                raise ValueError("Merge tree IDs are invalid")
            keys = self.tree_membership(dataset_id, target).keys()
            for source in sources:
                keys = np.union1d(keys, self.tree_membership(dataset_id, source).keys())
            membership = PointMembership((keys >> 32).astype(np.uint16), keys.astype(np.uint32))
            self._replace_membership(dataset_id, target, membership)
            target["merged_tree_ids"] = sorted(
                set(target.get("merged_tree_ids", [])) | set(source_ids)
            )
            for source in sources:
                source["lifecycle_status"] = "merged"
                source["merged_into"] = target_id
                source["updated_at"] = utc_now()
            self._write(
                self.dataset_path(dataset_id) / "trees.json",
                {"schema_version": "2.0.0", "trees": trees},
            )
            return target

    def remove_tree(self, dataset_id: str, tree_id: str) -> dict[str, Any]:
        with self._lock:
            trees = self.trees(dataset_id)
            tree = next((item for item in trees if item["tree_id"] == tree_id), None)
            if tree is None:
                raise KeyError(tree_id)
            tree["lifecycle_status"] = "removed"
            tree["updated_at"] = utc_now()
            self._write(
                self.dataset_path(dataset_id) / "trees.json",
                {"schema_version": "2.0.0", "trees": trees},
            )
            return tree

    def preview_instances(self, dataset_id: str) -> dict[str, Any]:
        dataset = self.dataset_path(dataset_id)
        point_manifest = self.manifest(dataset_id, "point-cloud-manifest.json")
        stride = int(point_manifest["sampling_stride"])
        scans = self._read(dataset / "scan-manifest.json")["scans"]
        offsets: dict[int, int] = {}
        offset = 0
        for scan in scans:
            offsets[int(scan["index"])] = offset
            offset += (int(scan["valid_finite_points"]) + stride - 1) // stride
        instances = []
        for tree in self.trees(dataset_id):
            if tree.get("lifecycle_status", "active") != "active":
                continue
            membership = self.tree_membership(dataset_id, tree)
            sampled = membership.point_indices % stride == 0
            preview = [
                offsets[int(scan_id)] + int(point_index) // stride
                for scan_id, point_index in zip(
                    membership.scan_ids[sampled], membership.point_indices[sampled], strict=True
                )
            ]
            instances.append(
                {
                    "tree_id": tree["tree_id"],
                    "color": tree.get("display_color", "#ffbf51"),
                    "preview_point_indices": preview,
                    "full_resolution_point_count": membership.count,
                    "ambiguous_with": tree.get("ambiguous_with", []),
                }
            )
        return {"sampling_stride": stride, "instances": instances}

    def update_tree(self, dataset_id: str, tree_id: str, changes: dict[str, Any]) -> dict[str, Any]:
        allowed = {"notes", "validation_status"}
        if set(changes) - allowed:
            raise ValueError("Only notes and validation_status may be updated here")
        with self._lock:
            trees = self.trees(dataset_id)
            for tree in trees:
                if tree["tree_id"] == tree_id:
                    tree.update(changes)
                    tree["updated_at"] = utc_now()
                    self._write(
                        self.dataset_path(dataset_id) / "trees.json",
                        {"schema_version": "1.0.0", "trees": trees},
                    )
                    return tree
        raise KeyError(tree_id)

    def _tree_points(self, dataset_id: str, tree: dict[str, Any]) -> tuple[np.ndarray, list[int]]:
        if tree.get("membership"):
            return load_membership_points(
                self.dataset_path(dataset_id), self.tree_membership(dataset_id, tree)
            )
        selection = tree["selection"]
        return load_selection(
            self.dataset_path(dataset_id),
            np.asarray(selection["bounds_min_m"]),
            np.asarray(selection["bounds_max_m"]),
            selection.get("scan_indices"),
        )

    def assign_species(
        self,
        dataset_id: str,
        tree_id: str,
        name: str | None = None,
        source: str = "manual",
        *,
        assignment: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            trees = self.trees(dataset_id)
            for tree in trees:
                if tree["tree_id"] == tree_id:
                    if assignment is None:
                        assignment = {
                            "scientific_name": name,
                            "common_name": None,
                            "taxonomic_level": "species" if name else "unknown",
                            "identification_method": {
                                "manual": "manual_visual_assessment",
                                "field_record": "expert_confirmed_identification",
                                "aerial_association": "verified_aerial_association",
                            }.get(source, source),
                            "identification_status": "provisional" if name else "unknown",
                            "qualitative_confidence": "low" if name else "not_applicable",
                            "visual_evidence": [],
                            "image_references": [],
                            "notes": None,
                            "verification_status": "unverified" if name else "unidentified",
                        }
                    scientific_name = assignment.get("scientific_name")
                    tree["species"] = {
                        **assignment,
                        "name": scientific_name,
                        "status": "assigned" if scientific_name else "unknown",
                        "source": source,
                        "assigned_at": utc_now(),
                    }
                    tree["age"] = growth_model_registry.estimate(
                        tree["species"], tree.get("measurements", {})
                    )
                    tree["age"]["calculated_at"] = utc_now()
                    tree["updated_at"] = utc_now()
                    self._write(
                        self.dataset_path(dataset_id) / "trees.json",
                        {"schema_version": "3.0.0", "trees": trees},
                    )
                    self._refresh_analysis_cache(dataset_id)
                    return tree
        raise KeyError(tree_id)

    def recalculate_age(self, dataset_id: str, tree_id: str) -> dict[str, Any]:
        with self._lock:
            trees = self.trees(dataset_id)
            for tree in trees:
                if tree["tree_id"] != tree_id:
                    continue
                tree["age"] = growth_model_registry.estimate(
                    tree.get("species"), tree.get("measurements", {})
                )
                tree["age"]["calculated_at"] = utc_now()
                tree["updated_at"] = utc_now()
                self._write(
                    self.dataset_path(dataset_id) / "trees.json",
                    {"schema_version": "3.0.0", "trees": trees},
                )
                return tree["age"]
        raise KeyError(tree_id)

    def _measurement_context(self, dataset_id, tree, xyz, scans, frame):
        axis, direction = frame["vertical_axis_index"], frame["vertical_direction_sign"]
        seed = tree["selection"].get("seed_m")
        if seed is None or not len(xyz):
            return np.empty((0, 3)), seed
        near = np.asarray(seed, dtype=float)
        lo, hi = near - 1.1, near + 1.1
        elevations = xyz[:, axis] * direction
        floor = min(float(np.quantile(elevations, 0.05)), near[axis] * direction)
        vertical = sorted([(floor - 0.85) * direction, (floor + 0.65) * direction])
        lo[axis], hi[axis] = vertical
        context, _ = load_selection(self.dataset_path(dataset_id), lo, hi, scans)
        return context, seed

    def _measurement_frame(self, dataset_id):
        cloud = self.manifest(dataset_id, "point-cloud-manifest.json")
        axis = cloud["vertical_axis_index"]
        direction = cloud.get("vertical_direction_sign", 1)
        if axis not in (0, 1, 2) or direction not in (-1, 1):
            raise ValueError("The dataset lacks a supported vertical axis")
        return {
            "unit": "m",
            "vertical_axis_index": axis,
            "vertical_axis": "XYZ"[axis],
            "vertical_direction_sign": direction,
            "vertical_axis_evidence": cloud.get("vertical_axis_evidence"),
        }

    def _save_measurement(self, dataset_id, trees, tree, kind, measurement, frame, xyz, scans):
        tree["measurements"][kind] = {
            **measurement,
            **frame,
            "source": "full-resolution transformed E57 scan caches",
            "point_count": len(xyz),
            "associated_scan_stations": scans,
            "provenance": {
                "source_e57_sha256": self.dataset(dataset_id).get("source", {}).get("sha256"),
                "membership": tree.get("membership"),
                "selection_method": tree["selection"]["method"],
            },
            "measured_at": utc_now(),
        }
        tree["age"] = growth_model_registry.estimate(
            tree.get("species"), tree.get("measurements", {})
        )
        tree["age"]["calculated_at"] = utc_now()
        tree["updated_at"] = utc_now()
        self._write(
            self.dataset_path(dataset_id) / "trees.json",
            {"schema_version": "2.0.0", "trees": trees},
        )
        self._refresh_analysis_cache(dataset_id)
        return tree

    def _refresh_analysis_cache(self, dataset_id: str) -> None:
        dataset = self.dataset_path(dataset_id)
        if not (dataset / "dataset-manifest.json").is_file():
            return
        from app.spatial.analysis import build_dataset_analysis

        build_dataset_analysis(dataset, dataset_id, persist=True)

    def measure_height(
        self,
        dataset_id: str,
        tree_id: str,
        *,
        base: list[float] | None = None,
        top: list[float] | None = None,
        coverage_reviewed: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            trees = self.trees(dataset_id)
            tree = next((item for item in trees if item["tree_id"] == tree_id), None)
            if tree is None:
                raise KeyError(tree_id)
            xyz, scans = self._tree_points(dataset_id, tree)
            frame = self._measurement_frame(dataset_id)
            context, seed = self._measurement_context(dataset_id, tree, xyz, scans, frame)
            options = {
                "axis": frame["vertical_axis_index"],
                "direction": frame["vertical_direction_sign"],
                "seed": seed,
                "legacy": not tree.get("membership"),
            }
            endpoint_context = context
            if base is not None:
                # A hand-traced stem may start above an occluded or out-of-frame base.
                # Look for measured returns near the pick even below the automatic ground window.
                pick = np.asarray(base, dtype=float)
                if pick.shape == (3,) and np.isfinite(pick).all():
                    nearby, _ = load_selection(
                        self.dataset_path(dataset_id), pick - 0.12, pick + 0.12, scans
                    )
                    endpoint_context = np.vstack((context, nearby))
            measurement = estimate_height(
                xyz, endpoint_context, base=base, top=top,
                coverage_reviewed=coverage_reviewed,
                **options,
            )
            if base is not None or top is not None:
                reference = estimate_height(
                    xyz, context, base=None, top=None, coverage_reviewed=False, **options
                )
                manual, automated = measurement["value_m"], reference["value_m"]
                measurement["same_cloud_comparison"] = {
                    "automation": reference,
                    "difference_m": round(manual - automated, 3)
                    if manual is not None and automated is not None
                    else None,
                    "basis": "operator endpoint selection on the same full-resolution E57 geometry",
                }
            endpoint_rows = {}
            scan_manifest = self.manifest(dataset_id, "scan-manifest.json")
            for scan in scan_manifest["scans"]:
                if scan["index"] not in scans:
                    continue
                with np.load(self.dataset_path(dataset_id) / scan["cache_asset"]) as cache:
                    points = cache["xyz"]
                    for kind in ("base", "top"):
                        endpoint = measurement.get(f"{kind}_endpoint_m")
                        if endpoint is None or kind in endpoint_rows:
                            continue
                        rows = np.flatnonzero(np.all(points == endpoint, axis=1))
                        if len(rows):
                            endpoint_rows[kind] = {
                                "scan_index": scan["index"],
                                "point_index": int(rows[0]),
                            }
            measurement["endpoint_cache_rows"] = endpoint_rows
            previous = tree["measurements"].get("height", {})
            if previous.get("base_endpoint_m") != measurement.get("base_endpoint_m"):
                tree["measurements"].pop("trunk_diameter", None)
            return self._save_measurement(
                dataset_id, trees, tree, "height", measurement, frame, xyz, scans,
            )

    def measure_diameter(
        self,
        dataset_id: str,
        tree_id: str,
        *,
        height_above_base_m: float | None = None,
        elevation_m: float | None = None,
        search_sections: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            trees = self.trees(dataset_id)
            tree = next((item for item in trees if item["tree_id"] == tree_id), None)
            if tree is None:
                raise KeyError(tree_id)
            frame = self._measurement_frame(dataset_id)
            axis, direction = frame["vertical_axis_index"], frame["vertical_direction_sign"]
            stored = tree["measurements"].get("height", {})
            base = stored.get("base_endpoint_m")
            if base is None or stored.get("vertical_direction_sign") != direction:
                raise ValueError("Set a local base under the current vertical convention first")
            if elevation_m is not None and height_above_base_m is not None:
                raise ValueError("Choose either an elevation or a height above the local base")
            if search_sections and (elevation_m is not None or height_above_base_m is not None):
                raise ValueError("Choose either section search or a fixed elevation")
            height = (
                (elevation_m - base[axis] * direction)
                if elevation_m is not None
                else (1.3 if height_above_base_m is None else height_above_base_m)
            )
            if not 0.1 <= height <= 5.0:
                raise ValueError("Choose a section from 0.1 to 5 m above the local base")
            xyz, scans = self._tree_points(dataset_id, tree)
            stem = connected_returns(xyz, tree["selection"].get("seed_m"))
            result = estimate_diameter(stem, base, height, axis, direction)
            result["diagnostics"]["connected_tree_returns"] = len(stem)
            result["measurement_elevation_m"] = float(base[axis] * direction + height)
            result["elevation_selection"] = (
                "picked elevation"
                if elevation_m is not None
                else (
                    "default height" if height_above_base_m is None else "operator-entered height"
                )
            )
            result["base_endpoint_m"] = base
            if search_sections and result["value_m"] is None and len(stem):
                context = self._diameter_context(dataset_id, tree, stem, scans)
                upper = float(np.max(direction * (stem[:, axis] - base[axis])))
                found, attempted = find_diameter_section(
                    stem, context, base, axis, direction, upper
                )
                if found:
                    result = found
                    result["base_endpoint_m"] = base
                    result["measurement_elevation_m"] = (
                        found["measurement_coordinate_m"] * direction
                    )
                    result["elevation_selection"] = "multi-station supported section search"
                    scans = [item["scan_index"] for item in found["section_source_rows"]]
                else:
                    result["diagnostics"]["candidate_sections_tested"] = attempted
                    result["diagnostics"]["eligible_station_count"] = len(context)
                    result["reason"] = "No nearby section passed the multi-station trunk checks."
            if (
                result["value_m"] is not None
                and tree.get("membership")
                and "section_source_rows" not in result
            ):
                inliers = diameter_section_inliers(
                    stem, result["center_m"], result["radius_m"], axis
                )
                rows, _, _ = nearest_surface(xyz, stem[inliers], 0)
                member = self.tree_membership(dataset_id, tree)
                load_order = np.argsort(member.scan_ids, kind="stable")
                station_ids = member.scan_ids[load_order[rows]]
                source_rows = member.point_indices[load_order[rows]]
                result["section_source_rows"] = [
                    {
                        "scan_index": int(station),
                        "point_indices": source_rows[station_ids == station].tolist(),
                    }
                    for station in np.unique(station_ids)
                ]
            return self._save_measurement(
                dataset_id, trees, tree, "trunk_diameter", result, frame, xyz, scans
            )

    def _diameter_context(self, dataset_id, tree, stem, source_scans):
        from app.spatial.association import scene_observations

        if not tree.get("membership"):
            return []
        dataset = self.dataset_path(dataset_id)
        eligible = set(source_scans)
        scenes = self.manifest(dataset_id, "scene-manifest.json")["scenes"]
        for scene in scenes:
            if scene["scan_index"] in eligible:
                continue
            data = scene_observations(self, dataset_id, scene["scene_id"])
            if any(
                obs["tree_id"] == tree["tree_id"]
                and obs["confidence"]["cross_station_returns"] >= 25
                for obs in data["observations"]
            ):
                eligible.add(scene["scan_index"])
        other_points = [
            load_membership_points(dataset, member)[0]
            for other, member in self.segmented_tree_memberships(dataset_id)
            if other["tree_id"] != tree["tree_id"]
        ]
        competitors = np.concatenate(other_points) if other_points else np.empty((0, 3))
        lower, upper = stem.min(axis=0) - 0.22, stem.max(axis=0) + 0.22
        context = []
        for scan in self.manifest(dataset_id, "scan-manifest.json")["scans"]:
            if scan["index"] not in eligible:
                continue
            with np.load(dataset / scan["cache_asset"]) as cache:
                points = cache["xyz"]
            rows = np.flatnonzero(((points >= lower) & (points <= upper)).all(axis=1))
            local = points[rows]
            close, _, _ = nearest_surface(local, competitors, 0.045)
            keep = np.ones(len(rows), dtype=bool)
            keep[close] = False
            context.append((scan["index"], rows[keep], local[keep]))
        return context

    @staticmethod
    def _read(path: Path) -> Any:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    @staticmethod
    def _write(path: Path, value: Any) -> None:
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as handle:
                json.dump(value, handle, indent=2, ensure_ascii=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def load_selection(
    dataset: Path,
    minimum: np.ndarray,
    maximum: np.ndarray,
    scan_indices: list[int] | None,
) -> tuple[np.ndarray, list[int]]:
    scan_manifest = SpatialRepository._read(dataset / "scan-manifest.json")
    allowed = set(scan_indices) if scan_indices is not None else None
    selected: list[np.ndarray] = []
    associated: list[int] = []
    for scan in scan_manifest["scans"]:
        index = int(scan["index"])
        if allowed is not None and index not in allowed:
            continue
        with np.load(dataset / scan["cache_asset"]) as cached:
            xyz = cached["xyz"]
            mask = np.logical_and(xyz >= minimum, xyz <= maximum).all(axis=1)
            if np.any(mask):
                selected.append(xyz[mask])
                associated.append(index)
    if not selected:
        return np.empty((0, 3), dtype=np.float32), []
    return np.concatenate(selected), associated
