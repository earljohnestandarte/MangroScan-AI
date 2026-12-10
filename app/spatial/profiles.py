"""Reusable dataset-specific spatial simulation profiles."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEMO_PROFILE_ID = "realsee_site_001_v3"
DEMO_E57_SHA256 = "2c0fd31efecd43adde72dc4d62b7f85e681e8c826bdb44680a7c03d2f2935fff"
DEMO_E57_SIZE_BYTES = 375_249_920
PROFILES_DIR = Path(__file__).resolve().parent / "demo_profiles"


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


def list_profiles() -> list[dict[str, Any]]:
    profiles: list[dict[str, Any]] = []
    if not PROFILES_DIR.is_dir():
        return profiles
    for manifest_path in sorted(PROFILES_DIR.glob("*/profile-manifest.json")):
        profiles.append(json.loads(manifest_path.read_text(encoding="utf-8")))
    return profiles


def resolve_profile_for_fingerprint(
    sha256: str | None, size_bytes: int | None = None
) -> dict[str, Any] | None:
    if not sha256:
        return None
    normalized = sha256.strip().lower()
    for manifest in list_profiles():
        expected_hash = str(manifest.get("expected_sha256", "")).strip().lower()
        expected_size = manifest.get("expected_size_bytes")
        if normalized == expected_hash and (
            size_bytes is None or expected_size is None or int(size_bytes) == int(expected_size)
        ):
            return manifest
    return None


def apply_predefined_profile(
    dataset_dir: Path,
    dataset_id: str,
    profile: dict[str, Any],
    *,
    source_sha256: str,
) -> dict[str, Any]:
    """Copy canonical demo segmentation, prompts, and measurements into a dataset workspace."""
    profile_id = str(profile["profile_id"])
    profile_dir = PROFILES_DIR / profile_id
    if not profile_dir.is_dir():
        raise FileNotFoundError(f"Profile assets directory not found for {profile_id}")

    src_memberships = profile_dir / "tree-memberships"
    dst_memberships = dataset_dir / "tree-memberships"
    dst_memberships.mkdir(parents=True, exist_ok=True)
    if src_memberships.is_dir():
        for file_path in src_memberships.iterdir():
            if file_path.is_file():
                shutil.copy2(file_path, dst_memberships / file_path.name)

    src_prompts = profile_dir / "segmentation-prompts"
    dst_prompts = dataset_dir / "segmentation-prompts"
    dst_prompts.mkdir(parents=True, exist_ok=True)
    if src_prompts.is_dir():
        for file_path in src_prompts.iterdir():
            if file_path.is_file():
                shutil.copy2(file_path, dst_prompts / file_path.name)

    raw_trees = json.loads((profile_dir / "trees.json").read_text(encoding="utf-8"))
    copied_trees: list[dict[str, Any]] = []
    for record in raw_trees.get("trees", []):
        tree = deepcopy(record)
        tree["dataset_id"] = dataset_id
        tree["provenance_disclosure"] = {
            "segmentation_source": "predefined_simulation_profile",
            "profile_id": profile_id,
            "source_e57_sha256": source_sha256,
            "ai_model_automatic_segmentation": False,
            "species_assignment_nature": (
                "provisional_manual_assessment"
                if (tree.get("species") or {}).get("scientific_name")
                else "unidentified"
            ),
            "measurement_source": "full_resolution_e57_scan_caches",
            "age_nature": "illustrative_growth_benchmark_approximation",
        }
        copied_trees.append(tree)

    payload = {
        "schema_version": raw_trees.get("schema_version", "3.0.0"),
        "profile_id": profile_id,
        "trees": copied_trees,
    }
    _write_json(dataset_dir / "trees.json", payload)

    segments_dir = dataset_dir / "segments"
    segments_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        segments_dir / "profile-applied.json",
        {
            "profile_id": profile_id,
            "dataset_id": dataset_id,
            "matched_sha256": source_sha256,
            "applied_at": _utc(),
            "segmentation_method": profile.get(
                "segmentation_method", "predefined_simulation_profile"
            ),
            "total_tree_records": len(copied_trees),
            "active_tree_count": sum(
                1 for item in copied_trees if item.get("lifecycle_status", "active") == "active"
            ),
        },
    )
    return {
        "available": True,
        "matched": True,
        "profile_id": profile_id,
        "profile_name": profile.get("profile_name"),
        "segmentation_method": profile.get(
            "segmentation_method", "predefined_simulation_profile"
        ),
        "species_assignment_nature": profile.get(
            "species_assignment_nature", "provisional_manual_assessment"
        ),
        "age_methodology": profile.get("age_methodology"),
        "total_tree_records": len(copied_trees),
        "active_tree_count": sum(
            1 for item in copied_trees if item.get("lifecycle_status", "active") == "active"
        ),
    }


def unsupported_profile_metadata(source_sha256: str) -> dict[str, Any]:
    return {
        "available": False,
        "matched": False,
        "profile_id": None,
        "profile_name": None,
        "segmentation_method": "unavailable",
        "matched_sha256": None,
        "source_sha256": source_sha256,
        "reason": (
            "Uploaded E57 checksum does not match any validated demonstration segmentation profile. "
            "Generic scan, point-cloud, and panoramic extraction succeeded where supported; "
            "predefined tree segments, species assignments, and age estimates are not fabricated."
        ),
        "total_tree_records": 0,
        "active_tree_count": 0,
    }

