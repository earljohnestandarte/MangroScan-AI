"""Local batch DNG inventory and bounded diagnostic RGB preprocessing."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np
import tifffile


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pages(directory):
    for page in directory:
        yield page
        if page.subifds:
            yield from pages(page.pages)


def metadata(page):
    result = {}
    for tag in page.tags.values():
        if tag.count > 262144:
            result[tag.name] = {"omitted_count": tag.count}
            continue
        value = tag.value
        if isinstance(value, bytes):
            value = value.decode("utf-8", "replace") if tag.code == 700 else value.hex()
        result[tag.name] = value
    return result


def projection(tags):
    xmp = str(tags.get("XMP", ""))
    match = re.search(
        r'(?:\w+:)?ProjectionType(?:\s*=\s*["\']|>)([a-zA-Z_]+)', xmp
    )
    value = match[1].lower() if match else None
    if value in {"equirectangular", "fisheye", "perspective"}:
        return value
    lens = str(tags.get("ExifTag", {})).lower()
    return "fisheye" if "fisheye" in lens else "unknown"


def cfa_rgb(page, max_width, *, target=False):
    """Sample complete RGGB cells with bounded memory, retaining the full raster extent."""
    pattern = page.tags.get(33422)
    if not (
        page.is_memmappable and page.dtype == np.uint16 and len(page.shape) == 2
        and pattern and tuple(pattern.value) == (0, 1, 1, 2)
    ):
        raise ValueError("Unsupported CFA layout or encoding")
    raw = page.asarray(out="memmap")
    height, width = raw.shape
    if target:
        output_width = min(max_width, width // 2)
        output_height = min(height // 2, max(1, round(height * output_width / width)))
        x = 2 * np.floor((np.arange(output_width) + 0.5) * (width // 2) / output_width)
        y = 2 * np.floor((np.arange(output_height) + 0.5) * (height // 2) / output_height)
        x, y = x.astype(np.intp)[None, :], y.astype(np.intp)[:, None]
        rgb = np.empty((output_height, output_width, 3), dtype=np.uint16)
        for start in range(0, output_height, 128):
            rows = y[start:start + 128]
            rgb[start:start + 128, :, 0] = raw[rows, x]
            rgb[start:start + 128, :, 1] = (
                (raw[rows, x + 1].astype(np.uint32) + raw[rows + 1, x]) // 2
            )
            rgb[start:start + 128, :, 2] = raw[rows + 1, x + 1]
        return rgb, None
    step = max(2, 2 * math.ceil(width / (2 * max_width)))
    x = slice(0, width - 1, step)
    y = slice(0, height - 1, step)
    red = raw[y, x].astype(np.float32)
    green = (
        raw[y, slice(1, width, step)].astype(np.float32)
        + raw[slice(1, height, step), x]
    ) / 2
    blue = raw[slice(1, height, step), slice(1, width, step)].astype(np.float32)
    return np.stack([red, green, blue], axis=-1), step


def perspective(rgb, yaw_deg, *, size=640, fov_deg=90):
    """Render a horizontal rectilinear view of a verified full 360×180 raster."""
    if rgb.shape[1] != 2 * rgb.shape[0] or not 0 < fov_deg < 180 or size < 2:
        raise ValueError("Expected a full 2:1 sphere, a positive size and FOV below 180")
    focal = size / (2 * math.tan(math.radians(fov_deg) / 2))
    axis = (np.arange(size, dtype=np.float32) - (size - 1) / 2) / focal
    x, y = np.meshgrid(axis, axis)
    lon = np.arctan(x) + math.radians(yaw_deg)
    lat = np.arctan2(-y, np.sqrt(1 + x*x))
    h, w = rgb.shape[:2]
    u = ((lon / (2 * np.pi) + 0.5) * w - 0.5) % w
    v = np.clip((0.5 - lat / np.pi) * h - 0.5, 0, h - 1)
    return cv2.remap(rgb, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP), focal


def inspect(path, size_bytes, max_pixels):
    with tifffile.TiffFile(path) as source:
        first = source.pages[0]
        if 50706 not in first.tags:
            raise ValueError("Missing DNGVersion tag")
        images = []
        raw = None
        for page in pages(source.pages):
            if len(images) >= 128 or page.imagewidth * page.imagelength > max_pixels:
                raise ValueError("IFD or pixel limit exceeded")
            if any(
                offset <= 0 or length <= 0 or offset + length > size_bytes
                for offset, length in zip(page.dataoffsets, page.databytecounts, strict=True)
            ):
                raise ValueError("Image data outside file bounds")
            tags = metadata(page)
            images.append({
                "width": page.imagewidth, "height": page.imagelength,
                "photometric": int(page.photometric), "tags": tags,
            })
            if int(page.photometric) == 32803 and raw is None:
                raw = page
        tags = images[0]["tags"]
        layout = projection(tags)
        spatial_keys = sorted({
            key for image in images for key in image["tags"]
            if re.search(r"depth|lidar|pose|gps|xmp|makernote|private", key, re.I)
        })
        row = {
            "ifds": images, "projection": layout, "spatial_metadata_candidates": spatial_keys,
            "depth_ifd_found": any(
                image["photometric"] == 51177
                or int(image["tags"].get("NewSubfileType", 0)) & 8 for image in images
            ),
        }
        if raw is not None:
            row["raw_dimensions"] = [raw.imagewidth, raw.imagelength]
            row["raw_sha256"] = hash_segments(source.filehandle, raw)
            if layout == "unknown" and (
                tags.get("Make"), tags.get("UniqueCameraModel"), row["raw_dimensions"]
            ) == ("Realsee", "galois", [24720, 12000]):
                row["layout_candidate"] = "panoramic raster with unverified projection"
        return row


def hash_segments(stream, page):
    checksum = hashlib.sha256()
    for offset, length in zip(page.dataoffsets, page.databytecounts, strict=True):
        stream.seek(offset)
        while length:
            block = stream.read(min(length, 4 * 1024 * 1024))
            if not block:
                raise ValueError("Truncated image data")
            checksum.update(block)
            length -= len(block)
    return checksum.hexdigest()


def convert(path, row, output, width, verified_panorama, *, target=False):
    with tifffile.TiffFile(path) as source:
        raw = next(page for page in pages(source.pages) if int(page.photometric) == 32803)
        linear, step = cfa_rgb(raw, width, target=target)
    sample_step = max(1, linear.shape[1] // 1024) if target else 1
    peak = max(1, np.percentile(linear[::sample_step, ::sample_step], 99))
    if target:
        lut = (np.sqrt(np.clip(np.arange(65536) / peak, 0, 1)) * 255).astype(np.uint8)
        rgb = lut[linear]
    else:
        rgb = (np.sqrt(np.clip(linear / peak, 0, 1)) * 255).astype(np.uint8)
    linear_name = f"{row['sha256']}-linear.tiff"
    tifffile.imwrite(output / linear_name, linear.astype(np.uint16), photometric="rgb")
    row["linear_rgb"] = {
        "file": linear_name, "sha256": digest(output / linear_name),
        "width": linear.shape[1], "height": linear.shape[0],
        "cfa_stride": step, "color_space": "uncalibrated camera RGB",
        "sampling": "nearest_complete_bayer_cell" if target else "integer_stride",
    }
    views = []
    products = [(rgb, None, None)]
    if verified_panorama and row["projection"] == "equirectangular":
        if abs(rgb.shape[1] - 2 * rgb.shape[0]) > 2:
            raise ValueError("Equirectangular source is not a full 2:1 raster")
        sphere = cv2.resize(rgb, (2 * rgb.shape[0], rgb.shape[0]))
        for yaw in range(0, 360, 60):
            view, focal = perspective(sphere, yaw)
            products.append((view, yaw, focal))
    for index, (image, yaw, focal) in enumerate(products):
        filename = f"{row['sha256']}-view-{index}.png"
        if not cv2.imwrite(str(output / filename), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
            raise OSError("Could not save RGB image")
        views.append({
            "file": filename, "sha256": digest(output / filename),
            "station_id": row["station_id"], "width": image.shape[1], "height": image.shape[0],
            "cfa_stride": step, "source_region_xywh_pixels": [0, 0, *row["raw_dimensions"]],
            "yaw_deg": yaw, "pitch_deg": 0 if yaw is not None else None,
            "focal_length_pixels": focal, "tone_white_percentile_99": float(peak),
            "reconstruction_eligible": yaw is not None,
        })
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return views, cv2.resize(gray, (64, 32), interpolation=cv2.INTER_AREA)


def run(args):
    if not args.source.is_dir():
        raise ValueError("Source must be a directory of DNGs")
    paths = []
    for path in args.source.iterdir():
        if path.suffix.lower() == ".dng":
            paths.append(path)
            if len(paths) > args.max_files:
                raise ValueError("File count limit exceeded")
    if not paths:
        raise ValueError("No DNGs found")
    args.output.mkdir(parents=True, exist_ok=False)
    rows, files, rasters, thumbnails = [], {}, {}, {}
    for path in sorted(paths):
        row = {"file": path.name, "views": []}
        rows.append(row)
        try:
            size = path.stat().st_size
            if path.is_symlink() or not path.is_file() or not 0 < size <= args.max_bytes:
                raise ValueError("Invalid input or file size limit exceeded")
            row.update(size_bytes=size, sha256=digest(path))
            row.update(inspect(path, size, args.max_pixels))
            duplicate = files.get(row["sha256"])
            row["duplicate_of"] = duplicate
            files.setdefault(row["sha256"], path.name)
            raw_hash = row.get("raw_sha256", row["sha256"])
            station = rasters.setdefault(raw_hash, path.name)
            row["identical_raw_to"] = station if station != path.name else None
            row["station_id"] = f"candidate-{station}"
            selected = getattr(args, "files", None)
            if (
                not duplicate and len(thumbnails) < args.convert
                and (selected is None or path.name in selected)
            ):
                try:
                    row["views"], thumbnail = convert(
                        path, row, args.output, args.width, args.verified_panorama,
                        target=getattr(args, "target_width", False),
                    )
                    row["similar_view_candidates"] = [
                        name for name, other in thumbnails.items()
                        if min(thumbnail.std(), other.std()) > 1
                        and np.corrcoef(thumbnail.ravel(), other.ravel())[0, 1] >= 0.99
                    ]
                    thumbnails[path.name] = thumbnail
                except (ValueError, StopIteration, OSError, cv2.error) as exc:
                    row["conversion_error"] = str(exc)
        except (
            OSError, ValueError, KeyError, TypeError, IndexError, tifffile.TiffFileError,
        ) as exc:
            row["inspection_error"] = str(exc)
    valid = [row for row in rows if "station_id" in row]
    dimensions = sorted({tuple(row.get("raw_dimensions", [])) for row in valid})
    summary = {
        "source_count": len(rows), "valid_count": len(valid),
        "unique_candidate_stations": len(rasters),
        "confirmed_physical_station_count": None,
        "projection_types": sorted({row["projection"] for row in valid}),
        "raw_dimensions": dimensions, "inconsistent_dimensions": len(dimensions) > 1,
        "depth_ifd_found": any(row["depth_ifd_found"] for row in valid),
        "tifffile_version": tifffile.__version__,
        "opencv_version": cv2.__version__,
    }
    manifest = {"schema_version": "1.0.0", "summary": summary, "sources": rows}
    (args.output / "dataset-manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8",
    )
    report = [
        "# DNG ingestion feasibility", "", *[f"- {k} = {v}" for k, v in summary.items()],
        "", "Station candidates are deduplicated by encoded raster identity.",
        "Similar-view candidates use normalized image correlation and require review.",
        "RGB samples use a diagnostic tone curve and omit calibrated color correction.",
        "A depth IFD alone cannot establish LiDAR provenance. Review spatial metadata candidates.",
        "Verify projection, stitching, camera geometry and scale before reconstruction.",
    ]
    (args.output / "feasibility.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-files", type=int, default=64)
    parser.add_argument("--max-bytes", type=int, default=1_000_000_000)
    parser.add_argument("--max-pixels", type=int, default=320_000_000)
    parser.add_argument("--convert", type=int, default=0, help="Maximum RGB conversions")
    parser.add_argument("--width", type=int, default=2048)
    parser.add_argument("--target-width", action="store_true",
                        help="Sample nearest complete CFA cells to reach the requested width")
    parser.add_argument("--files", nargs="+", help="Convert only these DNG basenames")
    parser.add_argument("--verified-panorama", action="store_true",
                        help="Confirm full spherical coverage for XMP-declared panoramas")
    args = parser.parse_args()
    if min(args.max_files, args.max_bytes, args.max_pixels) < 1:
        parser.error("Resource limits must be positive")
    limit = 8192 if args.target_width else 4096
    if not 16 <= args.width <= limit or args.convert < 0:
        parser.error(f"Width must be 16–{limit} and conversion count must be nonnegative")
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
