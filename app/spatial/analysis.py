"""Authoritative dataset-level and tree-level spatial analysis builder."""

from __future__ import annotations

import json
import os
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.spatial.age import growth_model_registry, with_presentation_age
from app.spatial.profiles import (
    DEMO_PROFILE_ID,
    resolve_profile_for_fingerprint,
    unsupported_profile_metadata,
)


def _utc() -> str:
    return datetime.now(UTC).isoformat()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _numeric_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None}
    return {
        "count": len(values),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
        "mean": round(sum(values) / len(values), 3),
    }


def _resolve_profile_block(
    dataset_manifest: dict[str, Any], dataset_id: str
) -> dict[str, Any]:
    explicit = dataset_manifest.get("profile")
    if isinstance(explicit, dict) and "profile_id" in explicit:
        return explicit
    source = dataset_manifest.get("source") or {}
    sha256 = source.get("sha256")
    size_bytes = source.get("size_bytes")
    matched = resolve_profile_for_fingerprint(sha256, size_bytes)
    if matched is not None:
        return {
            "available": True,
            "matched": True,
            "profile_id": matched["profile_id"],
            "profile_name": matched.get("profile_name"),
            "segmentation_method": matched.get(
                "segmentation_method", "predefined_simulation_profile"
            ),
            "species_assignment_nature": matched.get(
                "species_assignment_nature", "provisional_manual_assessment"
            ),
            "age_methodology": matched.get("age_methodology"),
        }
    if dataset_id == "site-001":
        return {
            "available": True,
            "matched": True,
            "profile_id": DEMO_PROFILE_ID,
            "profile_name": "Realsee Site 001 Predefined Terrestrial LiDAR Simulation Profile",
            "segmentation_method": "predefined_simulation_profile",
            "species_assignment_nature": "provisional_manual_assessment",
            "age_methodology": (
                "Alam and Siddiqi (2012), Table 2 benchmark rate approximation "
                "(illustrative_unverified)"
            ),
        }
    return unsupported_profile_metadata(str(sha256 or ""))


def build_dataset_analysis(
    dataset_dir: Path,
    dataset_id: str,
    *,
    point_cloud_manifest: dict[str, Any] | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """Compute and optionally persist the unified analysis payload for a spatial dataset."""
    dataset_manifest = _read_json(dataset_dir / "dataset-manifest.json", {}) or {}
    scan_manifest = _read_json(dataset_dir / "scan-manifest.json", {"scans": []}) or {"scans": []}
    scene_manifest = _read_json(dataset_dir / "scene-manifest.json", {"scenes": []}) or {
        "scenes": []
    }
    pc_manifest = (
        point_cloud_manifest
        or _read_json(dataset_dir / "point-cloud-manifest.json", {})
        or {}
    )
    validation = _read_json(dataset_dir / "validation-report.json", {}) or {}
    trees_doc = _read_json(dataset_dir / "trees.json", {"trees": []}) or {"trees": []}

    profile_block = _resolve_profile_block(dataset_manifest, dataset_id)
    profile_id = profile_block.get("profile_id") if profile_block.get("matched") else None

    all_trees = trees_doc.get("trees", []) if isinstance(trees_doc, dict) else []
    enriched_trees = [
        with_presentation_age(dataset_id, tree, profile_id=profile_id) for tree in all_trees
    ]
    active_trees = [
        tree for tree in enriched_trees if tree.get("lifecycle_status", "active") == "active"
    ]

    species_counts: Counter[str] = Counter()
    heights: list[float] = []
    diameters: list[float] = []
    demo_ages: list[float] = []
    scientific_ages: list[float] = []
    verified_count = 0

    for tree in active_trees:
        species = tree.get("species") or {}
        scientific_name = species.get("scientific_name") or species.get("name")
        species_counts[scientific_name or "Unknown / Unidentified"] += 1
        if tree.get("validation_status") == "operator_verified":
            verified_count += 1

        measurements = tree.get("measurements") or {}
        height_val = (measurements.get("height") or {}).get("value_m")
        if isinstance(height_val, (int, float)):
            heights.append(float(height_val))
        diam_val = (measurements.get("trunk_diameter") or {}).get("value_m")
        if isinstance(diam_val, (int, float)):
            diameters.append(float(diam_val))
        sci_age = (tree.get("age") or {}).get("value_years")
        if isinstance(sci_age, (int, float)):
            scientific_ages.append(float(sci_age))
        demo_age = (tree.get("presentation_age") or {}).get("value_years")
        if isinstance(demo_age, (int, float)):
            demo_ages.append(float(demo_age))

    bounds = pc_manifest.get("bounds_m")
    dimensions_m = None
    if (
        isinstance(bounds, list)
        and len(bounds) == 2
        and len(bounds[0]) == 3
        and len(bounds[1]) == 3
    ):
        dimensions_m = {
            "width_x_m": round(float(bounds[1][0]) - float(bounds[0][0]), 3),
            "depth_y_m": round(float(bounds[1][1]) - float(bounds[0][1]), 3),
            "height_z_m": round(float(bounds[1][2]) - float(bounds[0][2]), 3),
        }

    scans = scan_manifest.get("scans", [])
    scenes = scene_manifest.get("scenes", [])
    scan_positions = [
        {
            "scan_index": int(scan["index"]),
            "scan_name": scan.get("name"),
            "point_count": int(scan.get("point_count", 0)),
            "valid_finite_points": int(scan.get("valid_finite_points", scan.get("point_count", 0))),
            "translation_m": scan.get("translation_m"),
        }
        for scan in scans
    ]

    available_artifacts: list[str] = []
    for candidate in (
        "source.e57",
        "source/source.e57",
        "dataset-manifest.json",
        "scan-manifest.json",
        "camera-manifest.json",
        "scene-manifest.json",
        "point-cloud-manifest.json",
        "point-cloud-preview.ply",
        "validation-report.json",
        "trees.json",
        "analysis/analysis-manifest.json",
    ):
        if (dataset_dir / candidate).is_file():
            available_artifacts.append(candidate)

    species_distribution = [
        {
            "species": label,
            "count": count,
            "is_identified": label != "Unknown / Unidentified",
            "assignment_nature": (
                "provisional_manual_assessment"
                if label != "Unknown / Unidentified"
                else "unidentified"
            ),
        }
        for label, count in sorted(species_counts.items(), key=lambda pair: (-pair[1], pair[0]))
    ]

    analysis = {
        "schema_version": "1.0.0",
        "dataset_id": dataset_id,
        "generated_at": _utc(),
        "source": dataset_manifest.get("source", {}),
        "profile": profile_block,
        "validation": validation,
        "provenance_disclosures": {
            "segmentation_type": (
                "Predefined dataset-specific tree segmentation profile (simulation — not "
                "generalized automatic AI segmentation)"
                if profile_id
                else "Predefined segmentation profile unavailable for this E57 checksum"
            ),
            "species_assignments": (
                "Provisional manual/visual cubemap assessments requiring field verification; "
                "aerial YOLO26 predictions are not applied to terrestrial Realsee scans."
            ),
            "biometric_measurements": (
                "Derived strictly from full-resolution transformed E57 scan caches (never "
                "from the downsampled browser preview PLY)."
            ),
            "age_approximations": (
                "Presentation age approximations use Alam and Siddiqi (2012) benchmark growth "
                "rates (0.34 m/yr height, 0.95 cm/yr diameter) and remain unverified biological "
                "estimates."
            ),
        },
        "dataset_analysis": {
            "scan_count": len(scans),
            "recorded_point_count": int(
                pc_manifest.get(
                    "source_point_count",
                    validation.get("recorded_point_count", sum(s.get("point_count", 0) for s in scans)),
                )
            ),
            "valid_finite_point_count": int(
                pc_manifest.get(
                    "valid_finite_point_count",
                    sum(s.get("valid_finite_points", 0) for s in scans),
                )
            ),
            "renderable_point_count": int(pc_manifest.get("point_count", 0)),
            "sampling_stride": pc_manifest.get("sampling_stride"),
            "scene_count": len(scenes),
            "bounds_m": bounds,
            "dimensions_m": dimensions_m,
            "coordinate_frame": pc_manifest.get("coordinate_frame"),
            "vertical_axis": pc_manifest.get("vertical_axis"),
            "vertical_direction_sign": pc_manifest.get("vertical_direction_sign"),
            "scan_positions": scan_positions,
            "available_artifacts": available_artifacts,
            "total_tree_records": len(enriched_trees),
            "active_tree_count": len(active_trees),
            "verified_tree_count": verified_count,
            "measured_height_count": len(heights),
            "measured_diameter_count": len(diameters),
            "demo_age_available_count": len(demo_ages),
            "scientific_age_available_count": len(scientific_ages),
            "species_distribution": species_distribution,
            "aggregate_statistics": {
                "height_m": _numeric_summary(heights),
                "trunk_diameter_m": _numeric_summary(diameters),
                "demo_age_years": _numeric_summary(demo_ages),
                "scientific_age_years": _numeric_summary(scientific_ages),
            },
            "growth_models_registered": [
                m.get("model_id") for m in growth_model_registry.list_models()
            ],
        },
        "trees": enriched_trees,
    }

    if persist:
        _write_json(dataset_dir / "analysis" / "analysis-manifest.json", analysis)
    return analysis

