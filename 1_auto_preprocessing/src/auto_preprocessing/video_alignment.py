"""Detect the first sustained camera-motion frame in a video."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np


FLOW_PARAMS = {
    "winSize": (21, 21),
    "maxLevel": 3,
    "criteria": (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        30,
        0.01,
    ),
}


def _new_points(gray_roi: np.ndarray, max_corners: int) -> Optional[np.ndarray]:
    return cv2.goodFeaturesToTrack(
        gray_roi,
        maxCorners=max_corners,
        qualityLevel=0.01,
        minDistance=7,
        blockSize=7,
    )


def detect_motion_start(
    video_path: Path,
    max_frames: int = 12000,
    calibration_frames: int = 1000,
    consecutive_frames: int = 50,
    roi_left_frac: float = 0.40,
    roi_right_frac: float = 0.60,
    max_corners: int = 400,
    refresh_below: int = 60,
) -> Dict[str, Any]:
    """Return motion onset statistics using median absolute vertical LK flow."""
    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError("Cannot open video: {}".format(video_path))

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stop_after = min(max_frames, total_frames) if total_frames > 0 else max_frames
    x1 = int(width * roi_left_frac)
    x2 = int(width * roi_right_frac)
    if x2 <= x1:
        cap.release()
        raise ValueError("Invalid ROI fractions")

    prev_gray_roi = None
    prev_points = None
    calibration_values = []
    threshold = None
    trigger_frame = None
    consecutive_count = 0
    processed_frames = 0
    tracked_samples = 0
    max_metric = 0.0

    try:
        for frame_index in range(stop_after):
            ok, frame = cap.read()
            if not ok:
                break
            processed_frames = frame_index + 1
            gray_roi = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[:, x1:x2]

            if prev_gray_roi is None:
                prev_gray_roi = gray_roi
                prev_points = _new_points(gray_roi, max_corners)
                continue

            if prev_points is None or len(prev_points) < 2:
                prev_gray_roi = gray_roi
                prev_points = _new_points(gray_roi, max_corners)
                continue

            next_points, status, _ = cv2.calcOpticalFlowPyrLK(
                prev_gray_roi,
                gray_roi,
                prev_points,
                None,
                **FLOW_PARAMS
            )
            if next_points is None or status is None:
                prev_gray_roi = gray_roi
                prev_points = _new_points(gray_roi, max_corners)
                continue

            good_prev = prev_points[status.ravel() == 1].reshape(-1, 2)
            good_next = next_points[status.ravel() == 1].reshape(-1, 2)
            if good_next.size:
                metric = float(np.median(np.abs(good_next[:, 1] - good_prev[:, 1])))
                tracked_samples += 1
                max_metric = max(max_metric, metric)
                if frame_index <= calibration_frames:
                    calibration_values.append(metric)
                elif threshold is not None:
                    if metric > threshold:
                        consecutive_count += 1
                        if consecutive_count >= consecutive_frames:
                            trigger_frame = frame_index - consecutive_frames + 1
                            break
                    else:
                        consecutive_count = 0

            if threshold is None and frame_index >= calibration_frames:
                if not calibration_values:
                    raise RuntimeError("No valid optical-flow samples in calibration window")
                values = np.asarray(calibration_values, dtype=np.float32)
                threshold = float(values.mean() + 3.0 * values.std())

            prev_gray_roi = gray_roi
            if good_next.shape[0] < refresh_below:
                prev_points = _new_points(gray_roi, max_corners)
            else:
                prev_points = good_next.reshape(-1, 1, 2)
    finally:
        cap.release()

    if threshold is None and calibration_values:
        values = np.asarray(calibration_values, dtype=np.float32)
        threshold = float(values.mean() + 3.0 * values.std())

    return {
        "video": str(video_path),
        "fps": fps,
        "width": width,
        "height": height,
        "total_frames": total_frames,
        "processed_frames": processed_frames,
        "tracked_samples": tracked_samples,
        "threshold": threshold,
        "max_metric": max_metric,
        "trigger_frame": trigger_frame,
        "trigger_time_sec": None if trigger_frame is None else trigger_frame / fps,
        "detected": trigger_frame is not None,
        "settings": {
            "max_frames": max_frames,
            "calibration_frames": calibration_frames,
            "consecutive_frames": consecutive_frames,
            "roi_left_frac": roi_left_frac,
            "roi_right_frac": roi_right_frac,
            "max_corners": max_corners,
            "refresh_below": refresh_below,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-frames", type=int, default=12000)
    parser.add_argument("--calibration-frames", type=int, default=1000)
    parser.add_argument("--consecutive-frames", type=int, default=50)
    args = parser.parse_args()
    result = detect_motion_start(
        args.video,
        max_frames=args.max_frames,
        calibration_frames=args.calibration_frames,
        consecutive_frames=args.consecutive_frames,
    )
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
