from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import sys
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

FACE_ORDER = ("f", "r", "b", "l", "u", "d")
# E57 pinhole cameras look along local negative Z.
CAMERA_FORWARD = np.array([0.0, 0.0, -1.0])
FACE_DIRECTIONS = {
    "f": np.array([0.0, 0.0, 1.0]),
    "r": np.array([1.0, 0.0, 0.0]),
    "b": np.array([0.0, 0.0, -1.0]),
    "l": np.array([-1.0, 0.0, 0.0]),
    "u": np.array([0.0, -1.0, 0.0]),
    "d": np.array([0.0, 1.0, 0.0]),
}


class E57IngestionError(RuntimeError):
    pass


def _utc() -> str:
    return datetime.now(UTC).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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


def _rotation(q: list[float] | np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=np.float64)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm == 0:
        return np.eye(3)
    w, x, y, z = (w / norm, x / norm, y / norm, z / norm)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _node(container: Any, name: str | int) -> Any:
    from pye57.utils import get_node

    return get_node(container, name)


def _value(container: Any, name: str) -> Any:
    return _node(container, name).value()


def _pose(container: Any) -> tuple[list[float], list[float]]:
    pose = _node(container, "pose")
    rotation = _node(pose, "rotation")
    translation = _node(pose, "translation")
    q = [float(_value(rotation, key)) for key in ("w", "x", "y", "z")]
    t = [float(_value(translation, key)) for key in ("x", "y", "z")]
    return q, t


def validate_e57_file(source: Path) -> None:
    if source.suffix.lower() != ".e57" or not source.is_file():
        raise E57IngestionError("Source must be an existing .e57 file")
    size = source.stat().st_size
    if size < 48:
        raise E57IngestionError("The uploaded E57 file is truncated or empty")
    with source.open("rb") as handle:
        header = handle.read(8)
    if header != b"ASTM-E57":
        raise E57IngestionError("Invalid E57 header: file does not begin with ASTM-E57 signature")


def _extract_images(
    e57: Any, output: Path, scan_by_guid: dict[str, dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not e57.root.isDefined("images2D"):
        return [], []
    images = _node(e57.root, "images2D")
    if images.childCount() == 0:
        return [], []
    image_dir = output / "cubemaps"
    image_dir.mkdir(parents=True, exist_ok=True)
    cameras: list[dict[str, Any]] = []
    grouped: dict[str, list[dict[str, Any]]] = {}
    for index in range(images.childCount()):
        item = _node(images, index)
        guid = str(_value(item, "guid"))
        name = str(_value(item, "name"))
        associated = str(_value(item, "associatedData3DGuid"))
        q, t = _pose(item)
        representation = _node(item, "pinholeRepresentation")
        blob = _node(representation, "jpegImage")
        face = name.rsplit("_", 1)[-1].lower()
        if face not in FACE_ORDER:
            raise E57IngestionError(f"Unrecognized cubemap face suffix in {name!r}")
        scan = scan_by_guid.get(associated)
        if scan is None:
            raise E57IngestionError(f"Image {name!r} references unknown scan {associated}")
        relative_forward = _rotation(scan["rotation_wxyz"]).T @ _rotation(q) @ CAMERA_FORWARD
        orientation_error = float(
            np.degrees(np.arccos(np.clip(np.dot(relative_forward, FACE_DIRECTIONS[face]), -1, 1)))
        )
        relative = Path("cubemaps") / f"scan-{scan['index']:02d}-{face}.jpg"
        destination = output / relative
        expected_size = int(blob.byteCount())
        if not destination.is_file() or destination.stat().st_size != expected_size:
            data = blob.read_buffer().tobytes()
            if not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
                raise E57IngestionError(f"Embedded image {name!r} is not a complete JPEG")
            destination.write_bytes(data)
        camera = {
            "index": index,
            "guid": guid,
            "name": name,
            "scan_index": scan["index"],
            "associated_scan_guid": associated,
            "face": face,
            "asset": relative.as_posix(),
            "byte_count": expected_size,
            "width": int(_value(representation, "imageWidth")),
            "height": int(_value(representation, "imageHeight")),
            "pixel_width_m": float(_value(representation, "pixelWidth")),
            "pixel_height_m": float(_value(representation, "pixelHeight")),
            "focal_length_m": float(_value(representation, "focalLength")),
            "principal_point_px": [
                float(_value(representation, "principalPointX")),
                float(_value(representation, "principalPointY")),
            ],
            "rotation_wxyz": q,
            "translation_m": t,
            "relative_forward_scan_frame": relative_forward.tolist(),
            "expected_face_direction_scan_frame": FACE_DIRECTIONS[face].tolist(),
            "orientation_error_deg": orientation_error,
        }
        cameras.append(camera)
        grouped.setdefault(associated, []).append(camera)

    scenes: list[dict[str, Any]] = []
    positions = np.asarray([scan["translation_m"] for scan in scan_by_guid.values()])
    scans = list(scan_by_guid.values())
    for scan in scans:
        faces = sorted(grouped.get(scan["guid"], []), key=lambda x: FACE_ORDER.index(x["face"]))
        if len(faces) != 6 or {face["face"] for face in faces} != set(FACE_ORDER):
            raise E57IngestionError(f"Scan {scan['index']} does not have one complete cubemap")
        distances = np.linalg.norm(positions - np.asarray(scan["translation_m"]), axis=1)
        nearby = [
            {"scene_id": f"scan-{scans[i]['index']:02d}", "distance_m": float(distances[i])}
            for i in np.argsort(distances)
            if scans[i]["index"] != scan["index"]
        ][:4]
        scenes.append(
            {
                "scene_id": f"scan-{scan['index']:02d}",
                "scan_index": scan["index"],
                "scan_name": scan["name"],
                "position_m": scan["translation_m"],
                "cubemap": {face["face"]: face["asset"] for face in faces},
                "pannellum_order": [
                    next(face["asset"] for face in faces if face["face"] == key)
                    for key in FACE_ORDER
                ],
                "orientation_max_error_deg": max(face["orientation_error_deg"] for face in faces),
                "nearby_scenes": nearby,
                "navigation_overrides": [],
            }
        )
    return cameras, scenes


def _write_binary_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray, scan_ids: np.ndarray) -> None:
    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
            ("scan_id", "<u2"),
        ]
    )
    points = np.empty(len(xyz), dtype=dtype)
    points["x"], points["y"], points["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    points["red"], points["green"], points["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    points["scan_id"] = scan_ids
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "property ushort scan_id\nend_header\n"
    ).encode("ascii")
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as handle:
            handle.write(header)
            points.tofile(handle)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _process_points(
    e57: Any,
    output: Path,
    scans: list[dict[str, Any]],
    cameras: list[dict[str, Any]],
    max_visualization_points: int,
) -> dict[str, Any]:
    cache_dir = output / "scan-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    total = sum(scan["point_count"] for scan in scans)
    stride = max(1, math.ceil(total / max_visualization_points))
    sampled_xyz: list[np.ndarray] = []
    sampled_rgb: list[np.ndarray] = []
    sampled_scan: list[np.ndarray] = []
    global_min = np.full(3, np.inf)
    global_max = np.full(3, -np.inf)
    valid_total = 0
    for scan in scans:
        index = scan["index"]
        cache_path = cache_dir / f"scan-{index:02d}.npz"
        if cache_path.is_file():
            with np.load(cache_path) as cached:
                xyz = cached["xyz"]
                rgb = cached["rgb"]
        else:
            raw = e57.read_scan_raw(index, ignore_unsupported_fields=True)
            xyz = np.column_stack([raw["cartesianX"], raw["cartesianY"], raw["cartesianZ"]])
            finite = np.isfinite(xyz).all(axis=1)
            if "cartesianInvalidState" in raw:
                finite &= raw["cartesianInvalidState"] == 0
            xyz = xyz[finite]
            # PyE57 applies no transform in read_scan_raw; apply the scan pose once.
            xyz = (
                xyz @ _rotation(scan["rotation_wxyz"]).T + np.asarray(scan["translation_m"])
            ).astype(np.float32)
            color_fields = ("colorRed", "colorGreen", "colorBlue")
            if all(field in raw for field in color_fields):
                rgb = np.column_stack([raw[field][finite] for field in color_fields]).astype(
                    np.uint8
                )
            else:
                rgb = np.full((len(xyz), 3), 180, dtype=np.uint8)
            np.savez_compressed(cache_path, xyz=xyz, rgb=rgb)
        if len(xyz):
            global_min = np.minimum(global_min, xyz.min(axis=0))
            global_max = np.maximum(global_max, xyz.max(axis=0))
        valid_total += len(xyz)
        selection = np.arange(index % stride, len(xyz), stride)
        sampled_xyz.append(xyz[selection])
        sampled_rgb.append(rgb[selection])
        sampled_scan.append(np.full(len(selection), index, dtype=np.uint16))
        scan["valid_finite_points"] = int(len(xyz))
        scan["cache_asset"] = cache_path.relative_to(output).as_posix()
        scan["global_bounds_m"] = [xyz.min(axis=0).tolist(), xyz.max(axis=0).tolist()]
        logger.info("Processed E57 scan %s/%s", index + 1, len(scans))
    xyz = np.concatenate(sampled_xyz)
    rgb = np.concatenate(sampled_rgb)
    scan_ids = np.concatenate(sampled_scan)
    asset = output / "point-cloud-preview.ply"
    _write_binary_ply(asset, xyz, rgb, scan_ids)
    trajectory = np.asarray([scan["translation_m"] for scan in scans])
    axis_ranges = np.ptp(trajectory, axis=0)
    vertical_axis = (
        int(np.argmin(axis_ranges))
        if len(scans) > 1 and float(np.max(axis_ranges)) > 0
        else 2
    )
    up_candidates = [
        _rotation(camera["rotation_wxyz"]) @ CAMERA_FORWARD
        for camera in cameras
        if camera["face"] == "u"
    ]
    if up_candidates:
        upward = np.mean(up_candidates, axis=0)
        vertical_sign = 1 if upward[vertical_axis] >= 0 else -1
    else:
        upward = np.array([0.0, 0.0, 1.0])
        vertical_sign = 1
    return {
        "asset": asset.name,
        "format": "binary_little_endian_ply",
        "point_count": int(len(xyz)),
        "source_point_count": int(total),
        "valid_finite_point_count": int(valid_total),
        "sampling_stride": stride,
        "bounds_m": [global_min.tolist(), global_max.tolist()],
        "full_resolution_source": "source.e57",
        "measurement_source": "scan-cache/*.npz derived once from source.e57",
        "coordinate_frame": "E57 global frame after applying each scan pose exactly once",
        "vertical_axis": "XYZ"[vertical_axis],
        "vertical_axis_index": vertical_axis,
        "vertical_direction_sign": vertical_sign,
        "vertical_axis_evidence": {
            "scanner_trajectory_ranges_m": axis_ranges.tolist(),
            "cubemap_up_mean_world_vector": upward.tolist(),
            "camera_forward_axis": "-Z",
            "method": (
                "axis with smallest scanner-height variation; sign from verified "
                "cubemap up-camera poses"
            ),
        },
    }


def ingest(
    source: Path,
    output: Path,
    *,
    max_visualization_points: int = 750_000,
    resume: bool = True,
    progress_callback: Callable[[str, int, str], None] | None = None,
) -> dict[str, Any]:
    source = source.resolve(strict=True)
    validate_e57_file(source)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / "processing.log"
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    logger.addHandler(file_handler)
    try:
        import pye57

        def notify(stage: str, percent: int, message: str) -> None:
            if progress_callback is not None:
                progress_callback(stage, percent, message)

        started = _utc()
        notify("extracting_scans", 20, "Reading E57 scan headers and spatial transforms")
        e57 = pye57.E57(str(source))
        try:
            scans: list[dict[str, Any]] = []
            for index in range(e57.scan_count):
                header = e57.get_header(index)
                name = str(header.node["name"].value())
                bounds = [
                    [float(header.xMinimum), float(header.yMinimum), float(header.zMinimum)],
                    [float(header.xMaximum), float(header.yMaximum), float(header.zMaximum)],
                ]
                scans.append(
                    {
                        "index": index,
                        "guid": str(header.guid),
                        "name": name,
                        "point_count": int(header.point_count),
                        "point_fields": list(header.point_fields),
                        "has_pose": bool(header.has_pose()),
                        "rotation_wxyz": header.rotation.astype(float).tolist(),
                        "translation_m": header.translation.astype(float).tolist(),
                        "declared_cartesian_bounds": bounds,
                    }
                )
            if not scans:
                raise E57IngestionError("The E57 file contains zero 3D scans")
            scan_by_guid = {scan["guid"]: scan for scan in scans}
            notify("generating_panoramas", 40, f"Extracting cubemap panoramas across {len(scans)} scan(s)")
            cameras, scenes = _extract_images(e57, output, scan_by_guid)
            notify("processing_point_cloud", 60, "Generating point-cloud preview and full-resolution scan caches")
            point_cloud = _process_points(e57, output, scans, cameras, max_visualization_points)
            coordinate_metadata = None
            if e57.root.isDefined("coordinateMetadata"):
                coordinate_metadata = str(_value(e57.root, "coordinateMetadata"))
            validation = {
                "status": "valid_with_operator_checks",
                "checked_at": _utc(),
                "e57_format": {
                    "name": str(_value(e57.root, "formatName")),
                    "major": int(_value(e57.root, "versionMajor")),
                    "minor": int(_value(e57.root, "versionMinor")),
                    "library": str(_value(e57.root, "e57LibraryVersion")),
                },
                "scan_count": len(scans),
                "recorded_point_count": sum(scan["point_count"] for scan in scans),
                "embedded_image_count": len(cameras),
                "complete_cubemap_scene_count": len(scenes),
                "image_dimensions": sorted(
                    {(camera["width"], camera["height"]) for camera in cameras}
                ),
                "max_face_orientation_error_deg": (
                    max(camera["orientation_error_deg"] for camera in cameras)
                    if cameras
                    else None
                ),
                "quaternion_order": "w,x,y,z",
                "linear_unit": (
                    "meter (ASTM E57 Cartesian convention and scanner trajectory evidence)"
                ),
                "vertical_axis": point_cloud["vertical_axis"],
                "coordinate_metadata": coordinate_metadata,
                "remaining_operator_checks": [
                    "visually inspect cubemap seams and per-face roll",
                    "confirm global vertical axis against a known plumb feature",
                    "confirm representative metric distance against a field measurement",
                ],
            }
            source_dir = output / "source"
            source_dir.mkdir(parents=True, exist_ok=True)
            source_copy = source_dir / "source.e57"
            if not source_copy.exists():
                try:
                    os.link(source, source_copy)
                except OSError:
                    # Avoid duplicating huge files when cross-device/hard links are unavailable.
                    source_copy = source
            legacy_link = output / "source.e57"
            if not legacy_link.exists() and source_copy.exists():
                try:
                    os.link(source_copy, legacy_link)
                except OSError:
                    pass
            dataset = {
                "schema_version": "1.0.0",
                "dataset_id": output.name,
                "created_at": started,
                "completed_at": _utc(),
                "source": {
                    "path": str(source),
                    "preserved_path": str(source_copy),
                    "size_bytes": source.stat().st_size,
                    "sha256": _sha256(source),
                },
                "scan_manifest": "scan-manifest.json",
                "camera_manifest": "camera-manifest.json",
                "scene_manifest": "scene-manifest.json",
                "point_cloud_manifest": "point-cloud-manifest.json",
                "validation_report": "validation-report.json",
            }
            _write_json(output / "scan-manifest.json", {"scans": scans})
            _write_json(output / "camera-manifest.json", {"cameras": cameras})
            _write_json(output / "scene-manifest.json", {"scenes": scenes})
            _write_json(output / "point-cloud-manifest.json", point_cloud)
            _write_json(output / "validation-report.json", validation)
            _write_json(output / "dataset-manifest.json", dataset)
            return dataset | {"validation": validation, "point_cloud": point_cloud}
        finally:
            e57.close()
    finally:
        logger.removeHandler(file_handler)
        file_handler.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest a Realsee E57 dataset")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-visualization-points", type=int, default=750_000)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    result = ingest(
        args.source,
        args.output,
        max_visualization_points=args.max_visualization_points,
        resume=not args.no_resume,
    )
    json.dump(result, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
