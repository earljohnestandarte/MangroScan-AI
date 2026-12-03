from __future__ import annotations

import json
import os
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from app.spatial.projection import station_projection
from app.spatial.segmentation import PointMembership


class Sam2PromptService:
    """Lazy pretrained SAM 2 image prompting over original E57 cubemap JPEGs."""

    def __init__(
        self,
        model_path: Path,
        *,
        device: str = "cpu",
        model_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self.model_path = model_path
        self.device = device
        self._model_factory = model_factory
        self._model: Any = None
        self._lock = threading.RLock()

    def available(self) -> bool:
        return self.model_path.is_file()

    def _load(self) -> Any:
        if not self.available():
            raise RuntimeError(
                f"SAM 2 checkpoint is unavailable at {self.model_path}; "
                "configure SPATIAL_SAM_MODEL_PATH"
            )
        with self._lock:
            if self._model is None:
                if self._model_factory is None:
                    from ultralytics import SAM

                    self._model_factory = SAM
                self._model = self._model_factory(str(self.model_path))
        return self._model

    def prompt(
        self,
        dataset: Path,
        *,
        scan_index: int,
        face: str,
        positive_points_px: list[list[float]],
        negative_points_px: list[list[float]],
        box_px: list[float] | None,
    ) -> dict[str, Any]:
        cameras = json.loads((dataset / "camera-manifest.json").read_text(encoding="utf-8"))[
            "cameras"
        ]
        camera = next(
            (
                item
                for item in cameras
                if int(item["scan_index"]) == scan_index and item["face"] == face
            ),
            None,
        )
        if camera is None:
            raise ValueError("The requested E57 cubemap face does not exist")
        if not positive_points_px and box_px is None:
            raise ValueError("At least one positive point or bounding box prompt is required")
        points = [*positive_points_px, *negative_points_px]
        labels = [1] * len(positive_points_px) + [0] * len(negative_points_px)
        image_path = dataset / camera["asset"]
        with Image.open(image_path) as image:
            width, height = image.size
        for point in points:
            if len(point) != 2 or not (0 <= point[0] < width and 0 <= point[1] < height):
                raise ValueError("Prompt points must be inside the cubemap image")
        boxes = None
        if box_px is not None:
            if len(box_px) != 4 or not (
                0 <= box_px[0] < box_px[2] <= width and 0 <= box_px[1] < box_px[3] <= height
            ):
                raise ValueError("Prompt box must be valid XYXY pixels inside the cubemap image")
            boxes = [box_px]

        model = self._load()
        kwargs: dict[str, Any] = {"device": self.device, "verbose": False}
        if boxes is not None:
            kwargs["bboxes"] = boxes
            if points:
                kwargs["points"], kwargs["labels"] = [points], [labels]
        elif points:
            kwargs["points"], kwargs["labels"] = points, labels
        result = model.predict(str(image_path), **kwargs)[0]
        if result.masks is None or not len(result.masks.data):
            raise ValueError("SAM 2 did not return a mask for these prompts")
        masks = result.masks.data.detach().cpu().numpy()
        scores = (
            result.boxes.conf.detach().cpu().numpy()
            if result.boxes is not None and result.boxes.conf is not None
            else np.ones(len(masks))
        )
        best = int(np.argmax(scores))
        mask = masks[best] > 0.5
        if mask.shape != (height, width) or not mask.any():
            raise ValueError("SAM 2 did not return a usable mask at the original image size")

        scan_manifest = json.loads((dataset / "scan-manifest.json").read_text(encoding="utf-8"))
        scan = next(
            (item for item in scan_manifest["scans"] if int(item["index"]) == scan_index), None
        )
        if scan is None:
            raise ValueError("The prompted scan does not exist")
        with np.load(dataset / scan["cache_asset"]) as cache:
            xyz = cache["xyz"]
        calibration = {**camera, "width": width, "height": height}
        rows, pixels, depth, visible = station_projection(xyz, calibration)
        ui, vi = pixels.astype(int).T
        inside = visible & mask[vi, ui]
        indices = rows[inside].astype(np.uint32)
        membership = PointMembership(np.full(len(indices), scan_index, dtype=np.uint16), indices)

        suggested_seed = None
        if positive_points_px:
            px = np.asarray(positive_points_px[0])
            distance = np.linalg.norm(pixels - px, axis=1)
            near = inside & (distance <= 12)
            if np.any(near):
                candidates = np.flatnonzero(near)
                selected = candidates[int(np.argmin(depth[candidates]))]
                suggested_seed = xyz[rows[selected]].astype(float).tolist()
        if suggested_seed is None and len(indices):
            points_xyz = xyz[indices]
            center = np.median(points_xyz, axis=0)
            row = np.argmin(np.linalg.norm(points_xyz - center, axis=1))
            suggested_seed = points_xyz[row].astype(float).tolist()

        prompt_id = f"prompt-{uuid.uuid4().hex[:12]}"
        directory = dataset / "segmentation-prompts"
        directory.mkdir(parents=True, exist_ok=True)
        npz_target = directory / f"{prompt_id}.npz"
        temporary = npz_target.with_name(f".{npz_target.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("wb") as handle:
                np.savez_compressed(
                    handle,
                    mask=np.packbits(mask, axis=None),
                    mask_shape=np.asarray(mask.shape, dtype=np.uint16),
                    scan_ids=membership.scan_ids,
                    point_indices=membership.point_indices,
                )
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, npz_target)
        finally:
            temporary.unlink(missing_ok=True)

        overlay = np.asarray(Image.open(image_path).convert("RGB")).copy()
        overlay[mask] = (0.35 * overlay[mask] + 0.65 * np.asarray([255, 94, 82])).astype(np.uint8)
        preview = Image.fromarray(overlay)
        draw = ImageDraw.Draw(preview)
        if box_px:
            draw.rectangle(tuple(box_px), outline=(255, 226, 74), width=5)
        for point, label in zip(points, labels, strict=True):
            x, y = point
            color = (77, 255, 124) if label else (255, 62, 62)
            draw.ellipse((x - 10, y - 10, x + 10, y + 10), fill=color)
        preview_path = directory / f"{prompt_id}.jpg"
        preview.save(preview_path, quality=90)
        metadata = {
            "prompt_id": prompt_id,
            "model": self.model_path.name,
            "source_image": camera["asset"],
            "scan_index": scan_index,
            "face": face,
            "positive_points_px": positive_points_px,
            "negative_points_px": negative_points_px,
            "box_px": box_px,
            "predicted_iou": round(float(scores[best]), 4),
            "mask_pixel_count": int(mask.sum()),
            "projected_full_resolution_point_count": membership.count,
            "suggested_seed_m": suggested_seed,
            "membership_asset": f"segmentation-prompts/{prompt_id}.npz",
            "preview_url": f"image-prompts/{prompt_id}/preview",
            "status": "operator_review_required",
        }
        (directory / f"{prompt_id}.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        return metadata


def read_prompt(dataset: Path, prompt_id: str) -> tuple[dict[str, Any], PointMembership]:
    if not prompt_id.startswith("prompt-") or not prompt_id[7:].isalnum():
        raise ValueError("Invalid image prompt id")
    directory = dataset / "segmentation-prompts"
    metadata = json.loads((directory / f"{prompt_id}.json").read_text(encoding="utf-8"))
    with np.load(directory / f"{prompt_id}.npz") as stored:
        membership = PointMembership(stored["scan_ids"], stored["point_indices"])
    return metadata, membership


def read_prompt_mask(dataset: Path, prompt_id: str) -> tuple[dict[str, Any], np.ndarray]:
    if not prompt_id.startswith("prompt-") or not prompt_id[7:].isalnum():
        raise ValueError("Invalid image prompt id")
    directory = dataset / "segmentation-prompts"
    metadata = json.loads((directory / f"{prompt_id}.json").read_text(encoding="utf-8"))
    with np.load(directory / f"{prompt_id}.npz") as stored:
        height, width = map(int, stored["mask_shape"])
        mask = np.unpackbits(stored["mask"], count=height * width).reshape(height, width)
    return metadata, mask
