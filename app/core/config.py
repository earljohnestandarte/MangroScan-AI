from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables or a local .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "MangroScan Inference API"
    app_version: str = "1.0.0"
    environment: str = "production"
    log_level: str = "INFO"
    api_keys: str = ""

    detection_model_path: Path = Path("models/yolo26_mangrove_seg.pt")
    classification_model_path: Path | None = None
    output_dir: Path = Path("outputs")
    spatial_dataset_root: Path = Path("datasets")
    spatial_output_dir: Path | None = None
    spatial_allowed_storage_roots: str = ""
    spatial_public_dataset_ids: str = "site-001"
    spatial_max_upload_size_mb: int = Field(default=5120, ge=1)
    spatial_visualization_points: int = Field(default=500_000, ge=10_000)
    spatial_sam_model_path: Path = Path("sam2.1_t.pt")
    spatial_sam_device: str = "cpu"

    detection_confidence_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    detection_iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    conf_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    retry_limit: int = Field(default=3, ge=1)
    tolerance: float = Field(default=0.05, ge=0.0, le=1.0)
    inference_seed: int = Field(default=42, ge=0)

    min_image_width: int = Field(default=64, ge=16)
    min_image_height: int = Field(default=64, ge=16)
    min_image_brightness: float = Field(default=12.0, ge=0.0, le=255.0)
    max_image_brightness: float = Field(default=250.0, ge=0.0, le=255.0)
    min_image_contrast: float = Field(default=2.5, ge=0.0)

    classification_input_size: int = Field(default=224, ge=32)
    classification_batch_size: int = Field(default=16, ge=1)
    torch_device: str = "cpu"
    onnx_providers: str = "CPUExecutionProvider"
    model_warmup: bool = True

    max_upload_size_mb: int = Field(default=250, ge=1)
    image_timeout_seconds: float = Field(default=60.0, gt=0)
    video_timeout_seconds: float = Field(default=600.0, gt=0)
    video_frame_interval: int = Field(default=1, ge=1)
    video_tracker: Literal["botsort", "bytetrack"] = "botsort"
    video_detection_confidence: float = Field(default=0.10, ge=0.01, le=1.0)
    video_nms_iou: float = Field(default=0.65, gt=0.0, le=1.0)
    video_nms_class_agnostic: bool = False
    video_min_box_pixels: int = Field(default=4, ge=1)
    video_track_high_confidence: float = Field(default=0.25, gt=0.0, le=1.0)
    video_track_low_confidence: float = Field(default=0.10, gt=0.0, le=1.0)
    video_track_new_confidence: float = Field(default=0.30, gt=0.0, le=1.0)
    video_track_match_threshold: float = Field(default=0.80, gt=0.0, lt=1.0)
    video_track_retention_seconds: float = Field(default=0.8, gt=0.0, le=30.0)
    video_track_min_observations: int = Field(default=3, ge=2)
    video_track_min_seconds: float = Field(default=0.06, ge=0.0)
    video_track_min_support_ratio: float = Field(default=0.5, gt=0.0, le=1.0)
    video_track_min_mean_confidence: float = Field(default=0.25, gt=0.0, le=1.0)
    video_track_motion: Literal["sparseOptFlow", "none"] = "sparseOptFlow"
    video_track_reid: Literal["disabled"] = "disabled"
    video_track_reconcile: bool = True
    video_track_reconcile_gap_seconds: float = Field(default=1.5, gt=0.0, le=30.0)
    video_track_reconcile_iou: float = Field(default=0.72, gt=0.0, le=1.0)
    video_track_reconcile_max_appearance_distance: float = Field(default=0.22, ge=0.0, lt=1.0)
    video_track_classifier_crops_validated: bool = False
    video_output_codec: str = "mp4v"
    video_output_max_width: int = Field(default=1280, ge=320)
    video_output_max_fps: float = Field(default=30.0, ge=1.0)
    max_concurrent_inferences: int = Field(default=2, ge=1)

    cors_origins: str = ""
    trust_proxy_headers: bool = False

    @model_validator(mode="after")
    def validate_video_thresholds(self) -> Settings:
        if not (
            self.video_detection_confidence <= self.video_track_low_confidence
            < self.video_track_high_confidence <= self.video_track_new_confidence
        ):
            raise ValueError("Video candidate, low, high, and new confidence thresholds must be ordered")
        return self

    @field_validator("video_output_codec")
    @classmethod
    def validate_codec(cls, value: str) -> str:
        if len(value) != 4:
            raise ValueError("VIDEO_OUTPUT_CODEC must contain exactly four characters")
        return value

    @field_validator("detection_model_path", mode="before")
    @classmethod
    def validate_detection_path(cls, value: Any) -> Path:
        if value is None or (isinstance(value, str) and not value.strip()):
            return Path("models/yolo26_mangrove_seg.pt")
        return Path(value)

    @field_validator("classification_model_path", mode="before")
    @classmethod
    def validate_classification_path(cls, value: Any) -> Path | None:
        if value is None or (
            isinstance(value, str)
            and value.strip().lower() in {"", "none", "null", "false", "disabled"}
        ):
            return None
        return Path(value)

    @property
    def api_key_values(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(key.strip() for key in self.api_keys.split(",") if key.strip()))

    @property
    def onnx_provider_values(self) -> list[str]:
        providers = [value.strip() for value in self.onnx_providers.split(",") if value.strip()]
        return providers or ["CPUExecutionProvider"]

    @property
    def cors_origin_values(self) -> list[str]:
        return [value.strip() for value in self.cors_origins.split(",") if value.strip()]

    @property
    def spatial_public_dataset_id_values(self) -> frozenset[str]:
        return frozenset(
            value.strip() for value in self.spatial_public_dataset_ids.split(",") if value.strip()
        )

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def images_dir(self) -> Path:
        return self.output_dir / "images"

    @property
    def videos_dir(self) -> Path:
        return self.output_dir / "videos"

    @property
    def logs_dir(self) -> Path:
        return self.output_dir / "logs"

    @property
    def temp_dir(self) -> Path:
        return self.output_dir / ".tmp"

    @property
    def spatial_dir(self) -> Path:
        return self.spatial_output_dir or self.output_dir / "spatial"

    def ensure_directories(self) -> None:
        for directory in (
            self.images_dir,
            self.videos_dir,
            self.logs_dir,
            self.temp_dir,
            self.spatial_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
