"""Compare trackers on the same decoded frames and frozen detector candidates."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import psutil

from app.core.config import Settings
from app.models.detector import create_tree_detector
from app.services.tracked_video import detection_options
from app.services.tracking import VideoTrackingSession, reconcile
from app.services.video import VideoReader


def benchmark(path: Path, settings: Settings, reference_count: int | None = None) -> dict:
    detector = create_tree_detector(settings.detection_model_path, settings.detection_confidence_threshold,
                                    settings.detection_iou_threshold, settings.onnx_provider_values,
                                    warmup=False, device=settings.torch_device)
    options = detection_options(settings)
    process = psutil.Process()
    rss_peak = process.memory_info().rss
    inferred = naive = mangrove_naive = candidate_count = raw = 0
    raw_available = True
    inference_time = 0.0
    tracking_times = {"bytetrack": 0.0, "botsort": 0.0}
    started = time.perf_counter()
    with VideoReader(path) as reader:
        sessions = {
            name: VideoTrackingSession(settings.model_copy(update={"video_tracker": name}), reader.fps)
            for name in tracking_times
        }
        for frame_number, image in reader.frames():
            if (frame_number - 1) % settings.video_frame_interval:
                continue
            tick = time.perf_counter()
            frame = detector.detect_frame(image, options)
            inference_time += time.perf_counter() - tick
            inferred += 1
            raw_available &= frame.raw_prediction_count is not None
            raw += frame.raw_prediction_count or 0
            candidate_count += len(frame.detections)
            naive += sum(d.confidence >= settings.detection_confidence_threshold for d in frame.detections)
            mangrove_naive += sum(d.confidence >= settings.detection_confidence_threshold and not d.is_non_mangrove
                                  for d in frame.detections)
            seconds = (frame_number - 1) / reader.fps
            for name, session in sessions.items():
                tick = time.perf_counter()
                session.update(image, frame_number, seconds, frame.detections)
                tracking_times[name] += time.perf_counter() - tick
            rss_peak = max(rss_peak, process.memory_info().rss)

    comparisons = {"frame_sum": {"count": naive}, "frame_sum_mangrove_only": {"count": mangrove_naive}}
    for name, session in sessions.items():
        confirmed = [track for track in session.tracks.values() if track.confirmed_frame is not None]
        tick = time.perf_counter()
        result = reconcile(confirmed, session.settings)
        reconcile_time = time.perf_counter() - tick
        comparisons[name] = {
            "count": len(confirmed), "total_tracklets": len(session.tracks),
            "rejected_tracklets": len(session.tracks) - len(confirmed),
            "recoveries": sum(track.recoveries for track in confirmed),
            "tracking_seconds": round(tracking_times[name], 3),
            "detector_plus_tracker_fps": round(inferred / (inference_time + tracking_times[name]), 2),
            "scene_cuts": session.scene_cuts, "motion_accepted": session.motion_estimates,
            "motion_rejected": session.motion_rejections,
        }
        comparisons[name + "_reconciled"] = {
            "count": len(result.groups), "merged_tracklets": len(confirmed) - len(result.groups),
            "unresolved_tracklets": len(result.unresolved), "reconciliation_seconds": round(reconcile_time, 4),
        }
    for comparison in comparisons.values():
        error = abs(comparison["count"] - reference_count) if reference_count is not None else None
        comparison["absolute_error"] = error
        comparison["relative_error"] = error / reference_count if error is not None and reference_count else None
    with path.open("rb") as stream:
        source_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    with settings.detection_model_path.open("rb") as stream:
        model_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "source_sha256": source_sha, "detector_sha256": model_sha, "detector": settings.detection_model_path.name,
        "runtime": detector.runtime, "source_frames": reader.source_frames, "source_fps": reader.fps,
        "stride": settings.video_frame_interval, "processed_frames": inferred, "reference_count": reference_count,
        "raw_model_rows": raw if raw_available else None, "post_nms_candidates": candidate_count,
        "inference_seconds": round(inference_time, 3), "total_benchmark_seconds": round(time.perf_counter() - started, 3),
        "process_peak_sampled_rss_mib": round(rss_peak / 1024**2, 1), "comparison": comparisons,
        "unavailable_metrics": ["precision", "recall", "identity_switches", "reference_fragmentation", "IDF1", "HOTA"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--model", type=Path, help="Use an existing checkpoint without changing the deployed model")
    parser.add_argument("--reference-count", type=int, help="Only supply an independently verified reference count")
    args = parser.parse_args()
    if args.reference_count is not None and args.reference_count < 0:
        parser.error("--reference-count must be nonnegative")
    overrides = {"video_frame_interval": args.stride}
    if args.model:
        overrides["detection_model_path"] = args.model
    settings = Settings(**overrides)
    print(json.dumps(benchmark(args.video, settings, args.reference_count), indent=2))


if __name__ == "__main__":
    main()
