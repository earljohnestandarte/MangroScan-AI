from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class SpatialRepository:
    """Atomic JSON persistence for spatial datasets and manually curated trees."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._lock = threading.RLock()

    def dataset_path(self, dataset_id: str) -> Path:
        safe = dataset_id.strip()
        if (
            not safe
            or safe in {".", ".."}
            or any(
                c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
                for c in safe
            )
        ):
            raise ValueError("Invalid dataset id")
        return self.root / safe

    def list_datasets(self) -> list[dict[str, Any]]:
        found = []
        if not self.root.exists():
            return found
        for manifest in sorted(self.root.glob("*/dataset-manifest.json")):
            found.append(self._read(manifest))
        return found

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
        return self._read(self.dataset_path(dataset_id) / name)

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
            "species": {"status": "unknown", "name": None, "source": None},
            "measurements": {},
            "age": {
                "status": "unavailable",
                "reason": "No applicable verified species/site growth model has been configured.",
            },
            "validation_status": "manually_segmented_unverified",
            "notes": notes,
        }
        with self._lock:
            trees = self.trees(dataset_id)
            trees.append(tree)
            self._write(dataset / "trees.json", {"schema_version": "1.0.0", "trees": trees})
        return tree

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

    def assign_species(
        self, dataset_id: str, tree_id: str, name: str | None, source: str
    ) -> dict[str, Any]:
        with self._lock:
            trees = self.trees(dataset_id)
            for tree in trees:
                if tree["tree_id"] == tree_id:
                    tree["species"] = {
                        "status": "assigned" if name else "unknown",
                        "name": name,
                        "source": source,
                    }
                    tree["age"] = {
                        "status": "unavailable",
                        "reason": (
                            "No applicable verified species/site growth model has been "
                            "configured."
                        ),
                    }
                    tree["updated_at"] = utc_now()
                    self._write(
                        self.dataset_path(dataset_id) / "trees.json",
                        {"schema_version": "1.0.0", "trees": trees},
                    )
                    return tree
        raise KeyError(tree_id)

    def measure_height(
        self,
        dataset_id: str,
        tree_id: str,
        *,
        base: list[float] | None = None,
        top: list[float] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            trees = self.trees(dataset_id)
            selected = next((tree for tree in trees if tree["tree_id"] == tree_id), None)
            if selected is None:
                raise KeyError(tree_id)
            selection = selected["selection"]
            xyz, associated = load_selection(
                self.dataset_path(dataset_id),
                np.asarray(selection["bounds_min_m"]),
                np.asarray(selection["bounds_max_m"]),
                selection.get("scan_indices"),
            )
            point_manifest = self.manifest(dataset_id, "point-cloud-manifest.json")
            axis = int(point_manifest["vertical_axis_index"])
            direction = int(point_manifest.get("vertical_direction_sign", 1))
            elevation = xyz[:, axis] * direction
            quality_flags: list[str] = []
            if base is None:
                base_elevation = float(np.quantile(elevation, 0.005))
                base_value = base_elevation * direction
                base_points = xyz[np.abs(elevation - base_elevation) <= 0.03]
                if len(base_points) == 0:
                    base_points = xyz[[int(np.argmin(xyz[:, axis]))]]
                base_xyz = np.median(base_points, axis=0)
                base_xyz[axis] = base_value
                base_method = "local 0.5th percentile with 3 cm support band"
                quality_flags.append("base_requires_visual_verification")
            else:
                base_xyz = np.asarray(base, dtype=float)
                base_value = float(base_xyz[axis])
                base_elevation = base_value * direction
                base_method = "manual endpoint"
            if top is None:
                top_elevation = float(np.quantile(elevation, 0.995))
                top_value = top_elevation * direction
                top_points = xyz[np.abs(elevation - top_elevation) <= 0.03]
                if len(top_points) == 0:
                    top_points = xyz[[int(np.argmax(xyz[:, axis]))]]
                top_xyz = np.median(top_points, axis=0)
                top_xyz[axis] = top_value
                top_method = "local 99.5th percentile with 3 cm support band"
                quality_flags.append("canopy_top_requires_visual_verification")
            else:
                top_xyz = np.asarray(top, dtype=float)
                top_value = float(top_xyz[axis])
                top_elevation = top_value * direction
                top_method = "manual endpoint"
            height = top_elevation - base_elevation
            if not np.isfinite(height) or height <= 0:
                raise ValueError("Height endpoints do not define a positive metric height")
            selection_top = max(
                float(selection["bounds_min_m"][axis]) * direction,
                float(selection["bounds_max_m"][axis]) * direction,
            )
            if selection_top - top_elevation < 0.05:
                quality_flags.append("selection_may_clip_canopy_top")
            if len(associated) == 1 and top is None:
                quality_flags.append("single_scan_canopy_coverage_incomplete")
            measurement = {
                "status": (
                    "lower_bound"
                    if "single_scan_canopy_coverage_incomplete" in quality_flags
                    else "experimental"
                    if quality_flags
                    else "verified"
                ),
                "value_m": round(float(height), 3),
                "vertical_axis": "XYZ"[axis],
                "base_endpoint_m": base_xyz.tolist(),
                "top_endpoint_m": top_xyz.tolist(),
                "method": f"{top_method} minus {base_method}",
                "source": "full-resolution transformed E57 scan caches",
                "point_count": int(len(xyz)),
                "associated_scan_stations": associated,
                "quality_flags": quality_flags,
                "measured_at": utc_now(),
            }
            selected["measurements"]["height"] = measurement
            selected["updated_at"] = utc_now()
            self._write(
                self.dataset_path(dataset_id) / "trees.json",
                {"schema_version": "1.0.0", "trees": trees},
            )
            return selected

    def measure_diameter(
        self,
        dataset_id: str,
        tree_id: str,
        *,
        height_above_base_m: float = 1.3,
    ) -> dict[str, Any]:
        if not 0.1 <= height_above_base_m <= 5.0:
            raise ValueError("Diameter measurement height must be between 0.1 and 5 m")
        with self._lock:
            trees = self.trees(dataset_id)
            tree = next((item for item in trees if item["tree_id"] == tree_id), None)
            if tree is None:
                raise KeyError(tree_id)
            height_measurement = tree["measurements"].get("height")
            if not height_measurement:
                raise ValueError("Calculate tree height/base before diameter")
            selection = tree["selection"]
            xyz, _ = load_selection(
                self.dataset_path(dataset_id),
                np.asarray(selection["bounds_min_m"]),
                np.asarray(selection["bounds_max_m"]),
                selection.get("scan_indices"),
            )
            manifest = self.manifest(dataset_id, "point-cloud-manifest.json")
            axis = int(manifest["vertical_axis_index"])
            direction = int(manifest.get("vertical_direction_sign", 1))
            base = float(height_measurement["base_endpoint_m"][axis])
            section_coordinate = base + direction * height_above_base_m
            band = xyz[np.abs(xyz[:, axis] - section_coordinate) <= 0.04]
            horizontal = [index for index in range(3) if index != axis]
            result: dict[str, Any]
            if len(band) < 20:
                result = {
                    "status": "unavailable",
                    "reason": "Fewer than 20 points occur in the 8 cm trunk cross-section.",
                }
            else:
                points = band[:, horizontal].astype(np.float64)
                keep = np.ones(len(points), dtype=bool)
                center = np.zeros(2)
                radius = 0.0
                residual = np.inf
                for _ in range(4):
                    p = points[keep]
                    matrix = np.column_stack((2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))))
                    target = np.sum(p * p, axis=1)
                    solution, *_ = np.linalg.lstsq(matrix, target, rcond=None)
                    center = solution[:2]
                    radii = np.linalg.norm(points - center, axis=1)
                    radius = float(np.median(radii[keep]))
                    deviations = np.abs(radii - radius)
                    mad = float(np.median(deviations[keep]))
                    keep = deviations <= max(0.02, 3 * 1.4826 * mad)
                    residual = float(np.sqrt(np.mean((radii[keep] - radius) ** 2)))
                angles = np.mod(
                    np.arctan2(points[keep, 1] - center[1], points[keep, 0] - center[0]), 2 * np.pi
                )
                coverage_bins = len(np.unique(np.floor(angles / (2 * np.pi) * 12).astype(int)))
                diameter = radius * 2
                if not 0.02 <= diameter <= 2.0 or residual > 0.08 or coverage_bins < 6:
                    result = {
                        "status": "unavailable",
                        "reason": "Cross-section does not support a robust circular trunk fit.",
                        "diagnostics": {
                            "candidate_diameter_m": round(diameter, 3),
                            "rms_residual_m": round(residual, 3),
                            "angular_coverage_bins_of_12": coverage_bins,
                            "inlier_count": int(keep.sum()),
                        },
                    }
                else:
                    result = {
                        "status": "experimental",
                        "value_m": round(diameter, 3),
                        "measurement_height_above_local_base_m": height_above_base_m,
                        "measurement_coordinate_m": section_coordinate,
                        "method": "robust algebraic circle fit to an 8 cm horizontal cross-section",
                        "protocol": "diameter_at_recorded_height_not_validated_DBH",
                        "rms_residual_m": round(residual, 4),
                        "angular_coverage_bins_of_12": coverage_bins,
                        "inlier_count": int(keep.sum()),
                        "quality_flags": ["prop_roots_and_multiple_stems_require_operator_review"],
                    }
            tree["measurements"]["trunk_diameter"] = result
            tree["updated_at"] = utc_now()
            self._write(
                self.dataset_path(dataset_id) / "trees.json",
                {"schema_version": "1.0.0", "trees": trees},
            )
            return tree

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


class GrowthModelRegistry:
    """Only explicitly verified, cited models may be registered and evaluated."""

    def __init__(self) -> None:
        self.models: dict[str, dict[str, Any]] = {}

    def list_models(self) -> list[dict[str, Any]]:
        return list(self.models.values())

    def estimate(self, species: str | None, measurements: dict[str, Any]) -> dict[str, Any]:
        if not species or species not in self.models:
            return {
                "status": "unavailable",
                "reason": "No applicable verified species/site growth model has been configured.",
            }
        # Model execution is deliberately unavailable until a model is registered
        # with a verified citation, units, range, and applicability metadata.
        return {"status": "unavailable", "reason": "Registered model evaluation is not enabled."}
