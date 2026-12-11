from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.models.types import BoundingBox, Detection, SpeciesPrediction
from app.services.video import AnnotatedVideo
from app.storage.base import ResultStore


class FakeDetector:
    input_size = [640, 640]
    runtime = "PyTorch (YOLO26 Instance Segmentation)"
    architecture = "YOLO26 Instance Segmentation"
    task = "segment"
    version = "8.4.108"
    providers = []
    names = {0: "Mangrove_Trunk"}

    def detect_frame(self, image, options):
        from app.models.types import FrameDetections

        return FrameDetections(self.detect(image), None)

    def detect(self, image: np.ndarray) -> list[Detection]:
        height, width = image.shape[:2]
        x2 = min(20, width)
        y2 = min(20, height)
        return [
            Detection(
                bbox=BoundingBox(2, 2, x2, y2),
                confidence=0.91,
                class_id=0,
                class_name="Mangrove_Trunk",
                segmentation_polygon=((2.0, 2.0), (float(x2), 2.0), (float(x2), float(y2)), (2.0, float(y2))),
                bbox_normalized=(2.0 / width, 2.0 / height, x2 / width, y2 / height),
                is_non_mangrove=False,
            )
        ]


class FakeClassifier:
    input_size = 224
    runtime = "PyTorch (Ultralytics)"
    version = "test"
    device = "cpu"
    names = {0: "Avicennia alba"}

    def classify(self, crops: list[np.ndarray]) -> list[SpeciesPrediction]:
        return [SpeciesPrediction("Avicennia alba", 0.88, 0) for _ in crops]


class FakeManager:
    detector = FakeDetector()
    classifier = FakeClassifier()
    errors: dict[str, str] = {}
    ready = True

    def model_information(self) -> dict[str, Any]:
        return {
            "detection": {
                "name": "best.onnx",
                "loaded": True,
                "input_size": [640, 640],
                "runtime": "ONNX Runtime",
                "model_version": "test",
                "providers": ["CPUExecutionProvider"],
                "classes": ["Mangrove_Trunk"],
                "error": None,
            },
            "classification": {
                "name": "best.pt",
                "loaded": True,
                "input_size": [224, 224],
                "runtime": "PyTorch (Ultralytics)",
                "model_version": "test",
                "device": "cpu",
                "classes": ["Avicennia alba"],
                "error": None,
            },
        }


class MemoryStore(ResultStore):
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    def record(self, item: dict[str, Any]) -> None:
        self.items.append(item)


def make_client(
    tmp_path: Path,
    frame_interval: int = 1,
    manager: Any | None = None,
) -> tuple[TestClient, MemoryStore]:
    settings = Settings(
        api_keys="test-key,rotated-key",
        output_dir=tmp_path / "outputs",
        model_warmup=False,
        video_frame_interval=frame_interval,
        video_output_codec="mp4v",
        video_track_min_observations=2,
        video_track_classifier_crops_validated=True,
    )
    store = MemoryStore()
    app = create_app(
        settings=settings,
        model_manager=manager or FakeManager(),
        result_store=store,
    )
    return TestClient(app), store


def encoded_image() -> bytes:
    x = np.linspace(40, 200, 128, dtype=np.uint8)
    channel = np.tile(x, (128, 1))
    image = np.stack([channel, np.flipud(channel), np.full_like(channel, 110)], axis=-1)
    success, data = cv2.imencode(".jpg", image)
    assert success
    return data.tobytes()


def encoded_video(tmp_path: Path) -> bytes:
    source = tmp_path / "source.avi"
    writer = cv2.VideoWriter(
        str(source), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (48, 32)
    )
    assert writer.isOpened()
    background = np.tile(np.linspace(50, 160, 48, dtype=np.uint8), (32, 1))
    for offset in (0, 2, 4):
        writer.write(cv2.cvtColor(background + offset, cv2.COLOR_GRAY2BGR))
    writer.release()
    return source.read_bytes()


def test_annotated_video_preserves_all_frames_at_fractional_source_fps(tmp_path: Path) -> None:
    video = AnnotatedVideo(tmp_path / "source.mp4", tmp_path / "annotated.mp4", "mp4v")
    video.fps = video.output_fps = 30000 / 1001
    video.output_width = video.output_height = 4
    video.writer = Mock()
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    for _ in range(624):
        video.write(frame)
    assert video.writer.write.call_count == 624


def test_annotated_video_caps_resolution_and_frame_rate(tmp_path: Path) -> None:
    source = tmp_path / "large-source.avi"
    destination = tmp_path / "annotated.mp4"
    writer = cv2.VideoWriter(
        str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 32)
    )
    assert writer.isOpened()
    for value in range(10):
        writer.write(np.full((32, 64, 3), value * 20, dtype=np.uint8))
    writer.release()

    with AnnotatedVideo(source, destination, "mp4v", max_width=32, max_fps=5.0) as video:
        for _, frame in video.frames():
            video.write(frame)
        video.commit()

    capture = cv2.VideoCapture(str(destination))
    assert int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) == 32
    assert int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 16
    assert capture.get(cv2.CAP_PROP_FPS) == 5.0
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 5
    capture.release()


def test_health_and_models(tmp_path: Path) -> None:
    client, _ = make_client(tmp_path)
    with client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["models_loaded"] == {
            "detection": True,
            "classification": True,
        }
        models = client.get("/models")
        assert models.status_code == 200
        assert models.json()["number_of_supported_species"] == 1
        assert client.get("/api/v1/health").status_code == 200
        assert client.get("/api/v1/models").status_code == 200


def test_web_guide_and_root_redirect(tmp_path: Path) -> None:
    client, _ = make_client(tmp_path)
    with client:
        redirect = client.get("/", follow_redirects=False)
        assert redirect.status_code == 307
        assert redirect.headers["location"] == "/guide"
        guide = client.get("/guide")
        internal_links = set(re.findall(r'href="(/[^"]*)"', guide.text))
        linked_statuses = {
            link: client.get(link).status_code for link in internal_links
        }
    assert guide.status_code == 200
    assert guide.headers["content-type"].startswith("text/html")
    assert "MangroScan API Guide" in guide.text
    assert 'href="/docs"' in guide.text
    assert "Content-Security-Policy" in guide.headers
    assert all(status == 200 for status in linked_statuses.values()), linked_statuses


def test_image_requires_api_key(tmp_path: Path) -> None:
    client, _ = make_client(tmp_path)
    with client:
        response = client.post(
            "/predict/image", files={"file": ("tree.jpg", encoded_image(), "image/jpeg")}
        )
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"


def test_image_pipeline_and_record(tmp_path: Path) -> None:
    client, store = make_client(tmp_path)
    with client:
        response = client.post(
            "/predict/image",
            headers={"X-API-Key": "test-key"},
            files={"file": ("tree.jpg", encoded_image(), "image/jpeg")},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["tree_count"] == 1
        assert body["species_summary"] == {"Avicennia alba": 1}
        assert body["detections"][0]["species"]["confidence"] == 0.88
        assert client.get(body["annotated_image"]).status_code == 200
    assert store.items[-1]["status"] == "success"
    assert store.items[-1]["filename"] == "tree.jpg"


def test_private_source_pipeline_avoids_request_body_upload(tmp_path: Path) -> None:
    client, store = make_client(tmp_path)

    def fake_download(**kwargs: Any) -> Path:
        path = kwargs["temp_dir"] / "signed-source.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(encoded_image())
        return path

    with patch("app.api.inference._download_source_sync", side_effect=fake_download):
        with client:
            response = client.post(
                "/api/v1/source",
                headers={"X-API-Key": "test-key"},
                data={
                    "source_url": (
                        "https://project.supabase.co/storage/v1/object/sign/"
                        "media-assets/private/tree.jpg?token=test"
                    ),
                    "file_name": "tree.jpg",
                    "content_type": "image/jpeg",
                    "capability": "analysis.image",
                },
            )
    assert response.status_code == 200, response.text
    assert response.json()["tree_count"] == 1
    assert store.items[-1]["filename"] == "tree.jpg"


def test_private_source_rejects_non_supabase_url(tmp_path: Path) -> None:
    client, _ = make_client(tmp_path)
    with client:
        response = client.post(
            "/api/v1/source",
            headers={"X-API-Key": "test-key"},
            data={
                "source_url": "https://example.com/tree.jpg",
                "file_name": "tree.jpg",
                "content_type": "image/jpeg",
                "capability": "analysis.image",
            },
        )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_media"


def test_corrupt_image_is_recorded(tmp_path: Path) -> None:
    client, store = make_client(tmp_path)
    with client:
        response = client.post(
            "/predict/image",
            headers={"X-API-Key": "test-key"},
            files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")},
        )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_media"
    assert store.items[-1]["status"] == "failure"


def test_unsupported_extension_is_rejected(tmp_path: Path) -> None:
    client, store = make_client(tmp_path)
    with client:
        response = client.post(
            "/predict/image",
            headers={"X-API-Key": "test-key"},
            files={"file": ("tree.gif", b"GIF89a", "image/gif")},
        )
    assert response.status_code == 415
    assert store.items[-1]["status"] == "failure"


def test_video_pipeline_honors_frame_interval(tmp_path: Path) -> None:
    video = encoded_video(tmp_path)
    client, store = make_client(tmp_path, frame_interval=2)
    with client:
        response = client.post(
            "/predict/video",
            headers={"X-API-Key": "rotated-key"},
            files={"file": ("source.avi", video, "video/x-msvideo")},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["source_frames"] == 3
        assert body["frames_processed"] == 2
        assert body["trees_detected"] == body["unique_tree_count"] == 1
        assert body["post_nms_detection_count"] == 2
        assert body["species_summary"] == {"Avicennia alba": 1}
        assert body["trees"][0]["representative_jpeg_base64"]
        assert {frame["detections"][0]["canonical_track_id"] for frame in body["per_frame_statistics"]} == {1}
        assert len(body["per_frame_statistics"]) == 2
        assert client.get(body["annotated_video"]).status_code == 200
    assert store.items[-1]["frame_interval"] == 2


def test_versioned_image_capabilities_are_independent(tmp_path: Path) -> None:
    client, store = make_client(tmp_path)
    upload = {"file": ("tree.jpg", encoded_image(), "image/jpeg")}
    headers = {"X-API-Key": "test-key"}
    with client:
        detection = client.post(
            "/api/v1/detection/image", headers=headers, files=upload
        )
        classification = client.post(
            "/api/v1/classification/image", headers=headers, files=upload
        )
        analysis = client.post(
            "/api/v1/analyze/image", headers=headers, files=upload
        )
        detection_output_status = client.get(
            detection.json()["annotated_image"]
        ).status_code

    assert detection.status_code == 200, detection.text
    assert detection.json()["tree_count"] == 1
    assert "species" not in detection.json()["detections"][0]
    assert detection_output_status == 200
    assert classification.status_code == 200, classification.text
    assert classification.json()["prediction"] == {
        "species": "Avicennia alba",
        "confidence": 0.88,
    }
    assert analysis.status_code == 200, analysis.text
    assert analysis.json()["detections"][0]["species"]["name"] == "Avicennia alba"
    assert [item["capability"] for item in store.items[-3:]] == [
        "detection",
        "classification",
        "analysis",
    ]


def test_versioned_video_capabilities_are_independent(tmp_path: Path) -> None:
    video = encoded_video(tmp_path)
    headers = {"X-API-Key": "test-key"}

    def upload() -> dict[str, tuple[str, bytes, str]]:
        return {"file": ("source.avi", video, "video/x-msvideo")}

    client, _ = make_client(tmp_path, frame_interval=2)
    with client:
        detection = client.post(
            "/api/v1/detection/video", headers=headers, files=upload()
        )
        classification = client.post(
            "/api/v1/classification/video", headers=headers, files=upload()
        )
        analysis = client.post(
            "/api/v1/analyze/video", headers=headers, files=upload()
        )
        detection_output_status = client.get(
            detection.json()["annotated_video"]
        ).status_code

    assert detection.status_code == 200, detection.text
    assert detection.json()["frames_processed"] == 2
    assert detection.json()["trees_detected"] == 1
    assert detection.json()["species_summary"] == {"Unknown": 1}
    assert detection_output_status == 200
    assert classification.status_code == 200, classification.text
    assert classification.json()["frames_processed"] == 2
    assert classification.json()["species_summary"] == {"Avicennia alba": 2}
    assert analysis.status_code == 200, analysis.text
    assert analysis.json()["frames_processed"] == 2
    assert analysis.json()["per_frame_statistics"][0]["detections"][0][
        "species"
    ]["name"] == "Avicennia alba"


def test_all_versioned_inference_routes_require_api_key(tmp_path: Path) -> None:
    client, _ = make_client(tmp_path)
    paths = (
        "/api/v1/detection/image",
        "/api/v1/detection/video",
        "/api/v1/classification/image",
        "/api/v1/classification/video",
        "/api/v1/analyze/image",
        "/api/v1/analyze/video",
    )
    with client:
        statuses = {
            path: client.post(
                path,
                files={"file": ("input.jpg", encoded_image(), "image/jpeg")},
            ).status_code
            for path in paths
        }
    assert statuses == {path: 401 for path in paths}


def test_openapi_contains_versioned_routes_and_deprecates_legacy(tmp_path: Path) -> None:
    client, _ = make_client(tmp_path)
    with client:
        schema = client.get("/openapi.json").json()
    expected = {
        "/api/v1/health",
        "/api/v1/models",
        "/api/v1/detection/image",
        "/api/v1/detection/video",
        "/api/v1/classification/image",
        "/api/v1/classification/video",
        "/api/v1/analyze/image",
        "/api/v1/analyze/video",
    }
    assert expected <= set(schema["paths"])
    assert schema["paths"]["/predict/image"]["post"]["deprecated"] is True
    classification_description = schema["paths"][
        "/api/v1/classification/image"
    ]["post"]["description"]
    assert "one cropped or clearly isolated mangrove tree" in classification_description


def test_detection_does_not_require_classifier_model(tmp_path: Path) -> None:
    manager = FakeManager()
    manager.classifier = None
    manager.ready = False
    manager.errors = {"classification": "missing"}
    client, _ = make_client(tmp_path, manager=manager)
    with client:
        response = client.post(
            "/api/v1/detection/image",
            headers={"X-API-Key": "test-key"},
            files={"file": ("tree.jpg", encoded_image(), "image/jpeg")},
        )
    assert response.status_code == 200, response.text


def test_classification_does_not_require_detector_model(tmp_path: Path) -> None:
    manager = FakeManager()
    manager.detector = None
    manager.ready = False
    manager.errors = {"detection": "missing"}
    client, _ = make_client(tmp_path, manager=manager)
    with client:
        response = client.post(
            "/api/v1/classification/image",
            headers={"X-API-Key": "test-key"},
            files={"file": ("tree.jpg", encoded_image(), "image/jpeg")},
        )
    assert response.status_code == 200, response.text


def test_capability_returns_503_when_its_required_model_is_missing(
    tmp_path: Path,
) -> None:
    no_detector = FakeManager()
    no_detector.detector = None
    no_detector.ready = False
    no_detector.errors = {"detection": "missing"}
    detection_client, _ = make_client(tmp_path / "detection", manager=no_detector)

    no_classifier = FakeManager()
    no_classifier.classifier = None
    no_classifier.ready = False
    no_classifier.errors = {"classification": "missing"}
    classification_client, _ = make_client(
        tmp_path / "classification", manager=no_classifier
    )

    with detection_client, classification_client:
        detection = detection_client.post(
            "/api/v1/detection/image",
            headers={"X-API-Key": "test-key"},
            files={"file": ("tree.jpg", encoded_image(), "image/jpeg")},
        )
        classification = classification_client.post(
            "/api/v1/classification/image",
            headers={"X-API-Key": "test-key"},
            files={"file": ("tree.jpg", encoded_image(), "image/jpeg")},
        )
        analysis = detection_client.post(
            "/api/v1/analyze/image",
            headers={"X-API-Key": "test-key"},
            files={"file": ("tree.jpg", encoded_image(), "image/jpeg")},
        )

    assert detection.status_code == 503
    assert detection.json()["error"]["code"] == "model_unavailable"
    assert classification.status_code == 503
    assert classification.json()["error"]["code"] == "model_unavailable"
    assert analysis.status_code == 503


def test_tree_detection_mode_without_classifier(tmp_path: Path) -> None:
    class TreeOnlyManager:
        detector = FakeDetector()
        classifier = None
        errors: dict[str, str] = {}
        ready = True

        def model_information(self) -> dict[str, Any]:
            return {
                "detection": {
                    "name": "yolo26_mangrove_seg.pt",
                    "loaded": True,
                    "input_size": [640, 640],
                    "runtime": "PyTorch (YOLO26 Instance Segmentation)",
                    "architecture": "YOLO26 Instance Segmentation",
                    "task": "segment",
                    "model_version": "8.4.108",
                    "providers": [],
                    "classes": ["mangrove_canopy"],
                    "error": None,
                },
                "classification": {
                    "name": "None",
                    "loaded": False,
                    "input_size": None,
                    "runtime": "Disabled (Tree detection & counting mode)",
                    "model_version": None,
                    "device": "cpu",
                    "classes": [],
                    "error": None,
                },
            }

    client, _ = make_client(tmp_path, manager=TreeOnlyManager())
    with client:
        health = client.get("/api/v1/health")
        assert health.status_code == 200
        assert health.json()["status"] == "healthy"
        assert health.json()["services"]["species_classification"] == "disabled"
        assert health.json()["services"]["yolo_detection"] == "operational"

        models = client.get("/api/v1/models")
        assert models.status_code == 200
        assert models.json()["number_of_supported_species"] == 0

        det_res = client.post(
            "/api/v1/detection/image",
            headers={"X-API-Key": "test-key"},
            files={"file": ("tree.jpg", encoded_image(), "image/jpeg")},
        )
        assert det_res.status_code == 200
        assert det_res.json()["tree_count"] == 1

        ana_res = client.post(
            "/api/v1/analyze/image",
            headers={"X-API-Key": "test-key"},
            files={"file": ("tree.jpg", encoded_image(), "image/jpeg")},
        )
        assert ana_res.status_code == 200
        body = ana_res.json()
        assert body["tree_count"] == 1
        assert body["frame_width"] == 128
        assert body["frame_height"] == 128
        assert len(body["detections"][0]["segmentation_polygon"]) == 4
        assert body["detections"][0]["bbox_normalized"] is not None
        assert "Mangrove Trunk" in body["species_summary"]

        cls_res = client.post(
            "/api/v1/classification/image",
            headers={"X-API-Key": "test-key"},
            files={"file": ("tree.jpg", encoded_image(), "image/jpeg")},
        )
        assert cls_res.status_code == 503
        assert cls_res.json()["error"]["code"] == "model_unavailable"


def test_unsuitable_images_fail_with_ai_001_message(tmp_path: Path) -> None:
    client, _ = make_client(tmp_path)
    dark = np.zeros((128, 128, 3), dtype=np.uint8)
    ok_dark, dark_bytes = cv2.imencode(".jpg", dark)
    assert ok_dark

    tiny = np.full((24, 24, 3), 120, dtype=np.uint8)
    ok_tiny, tiny_bytes = cv2.imencode(".jpg", tiny)
    assert ok_tiny

    flat = np.full((128, 128, 3), 120, dtype=np.uint8)
    ok_flat, flat_bytes = cv2.imencode(".jpg", flat)
    assert ok_flat

    with client:
        for name, payload in [("dark.jpg", dark_bytes.tobytes()), ("tiny.jpg", tiny_bytes.tobytes()), ("flat.jpg", flat_bytes.tobytes())]:
            res = client.post(
                "/api/v1/analyze/image",
                headers={"X-API-Key": "test-key"},
                files={"file": (name, payload, "image/jpeg")},
            )
            assert res.status_code == 422, f"{name}: {res.text}"
            assert "Analysis cannot be performed on this image." in res.json()["error"]["message"]

