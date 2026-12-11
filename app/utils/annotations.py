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
    mask_layer = output.copy()
    has_masks = False
    height, width = output.shape[:2]
    scale = max(0.45, min(width, height) / 1200)
    thickness = max(1, round(scale * 2))

    for item in detections:
        color = species_color(item.species.class_id)
        poly = item.detection.segmentation_polygon
        if len(poly) >= 3:
            pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(mask_layer, [pts], color)
            cv2.polylines(output, [pts], isClosed=True, color=color, thickness=max(1, thickness))
            has_masks = True

    if has_masks:
        cv2.addWeighted(mask_layer, 0.25, output, 0.75, 0, output)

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
    labels: list[tuple[str, int]] | None = None,
) -> np.ndarray:
    output = image.copy()
    mask_layer = output.copy()
    has_masks = False
    height, width = output.shape[:2]
    scale = max(0.45, min(width, height) / 1200)
    thickness = max(1, round(scale * 2))

    for index, detection in enumerate(detections):
        color = species_color(labels[index][1] if labels is not None else detection.class_id)
        if len(detection.segmentation_polygon) >= 3:
            pts = np.array(detection.segmentation_polygon, dtype=np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(mask_layer, [pts], color)
            cv2.polylines(output, [pts], isClosed=True, color=color, thickness=max(1, thickness))
            has_masks = True

    if has_masks:
        cv2.addWeighted(mask_layer, 0.25, output, 0.75, 0, output)

    for index, detection in enumerate(detections):
        box = detection.bbox
        color = species_color(labels[index][1] if labels is not None else detection.class_id)
        cv2.rectangle(output, (box.x1, box.y1), (box.x2, box.y2), color, thickness)
        display_name = detection.class_name.replace("_", " ").strip() or "Mangrove"
        draw_label(
            output,
            labels[index][0] if labels is not None else f"{display_name} {detection.confidence:.2f}",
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
