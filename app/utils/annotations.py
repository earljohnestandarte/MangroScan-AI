from __future__ import annotations

import cv2
import numpy as np

from app.models.types import ClassifiedDetection, Detection


def draw_annotations(
    image: np.ndarray,
    detections: list[ClassifiedDetection],
    header: str,
    frame_number: int | None = None,
) -> np.ndarray:
    output = image.copy()
    height, width = output.shape[:2]
    scale = max(0.45, min(width, height) / 1200)
    thickness = max(1, round(scale * 2))
    for item in detections:
        box = item.detection.bbox
        color = species_color(item.species.class_id)
        cv2.rectangle(output, (box.x1, box.y1), (box.x2, box.y2), color, thickness)
        if abs(item.species.confidence - item.detection.confidence) < 1e-4:
            label = f"{item.species.name} {item.detection.confidence:.2f}"
        else:
            label = (
                f"{item.species.name} {item.species.confidence:.2f} "
                f"(det {item.detection.confidence:.2f})"
            )
        draw_label(output, label, box.x1, box.y1, color, scale)

    title = header if frame_number is None else f"{header} | Frame {frame_number}"
    draw_label(output, title, 8, 28, (25, 25, 25), max(0.55, scale), anchor_above=False)
    return output


def draw_detection_annotations(
    image: np.ndarray,
    detections: list[Detection],
    header: str,
    frame_number: int | None = None,
) -> np.ndarray:
    output = image.copy()
    height, width = output.shape[:2]
    scale = max(0.45, min(width, height) / 1200)
    thickness = max(1, round(scale * 2))
    for detection in detections:
        box = detection.bbox
        color = (34, 139, 34)
        cv2.rectangle(output, (box.x1, box.y1), (box.x2, box.y2), color, thickness)
        draw_label(
            output,
            f"Mangrove {detection.confidence:.2f}",
            box.x1,
            box.y1,
            color,
            scale,
        )
    title = header if frame_number is None else f"{header} | Frame {frame_number}"
    draw_label(output, title, 8, 28, (25, 25, 25), max(0.55, scale), anchor_above=False)
    return output


def draw_label(
    image: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
    scale: float,
    anchor_above: bool = True,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.42, scale * 0.7)
    thickness = max(1, round(scale))
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    top = max(0, y - text_height - baseline - 8) if anchor_above else max(0, y - text_height - 5)
    left = max(0, x)
    right = min(image.shape[1] - 1, left + text_width + 8)
    bottom = min(image.shape[0] - 1, top + text_height + baseline + 8)
    cv2.rectangle(image, (left, top), (right, bottom), color, -1)
    cv2.putText(
        image,
        text,
        (left + 4, min(bottom - baseline - 3, image.shape[0] - 2)),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def species_color(class_id: int) -> tuple[int, int, int]:
    palette = ((34, 139, 34), (35, 165, 235), (180, 105, 255), (255, 144, 30))
    return palette[class_id % len(palette)]
