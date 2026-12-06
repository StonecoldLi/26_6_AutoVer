"""Extract a reproducible image sample from explicit source-video frame numbers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import cv2


def extract_frames(
    video_path: Path,
    output_dir: Path,
    start_frame: int,
    frame_step: int,
    max_images: int,
    resize_scale: float = 1.0,
) -> Dict[str, Any]:
    """Seek to source frames and save sequentially named PNG files."""
    if start_frame < 0:
        raise ValueError("start_frame must be >= 0")
    if frame_step < 1:
        raise ValueError("frame_step must be >= 1")
    if max_images < 1:
        raise ValueError("max_images must be >= 1")
    if resize_scale <= 0:
        raise ValueError("resize_scale must be > 0")

    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise RuntimeError("Output directory must be empty: {}".format(output_dir))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError("Cannot open video: {}".format(video_path))

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    saved: List[Dict[str, Any]] = []
    try:
        for output_index in range(max_images):
            source_frame = start_frame + output_index * frame_step
            if total_frames > 0 and source_frame >= total_frames:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, source_frame)
            ok, frame = cap.read()
            if not ok:
                break
            if resize_scale != 1.0:
                frame = cv2.resize(
                    frame,
                    None,
                    fx=resize_scale,
                    fy=resize_scale,
                    interpolation=cv2.INTER_AREA,
                )
            name = "frame_{:06d}.png".format(output_index)
            output_path = output_dir / name
            if not cv2.imwrite(str(output_path), frame):
                raise IOError("Cannot write image: {}".format(output_path))
            saved.append(
                {
                    "output_file": name,
                    "source_frame": source_frame,
                    "source_time_sec": source_frame / fps,
                    "width": int(frame.shape[1]),
                    "height": int(frame.shape[0]),
                }
            )
    finally:
        cap.release()

    if not saved:
        raise RuntimeError("No frames were extracted")
    return {
        "video": str(video_path),
        "fps": fps,
        "start_frame": start_frame,
        "frame_step": frame_step,
        "resize_scale": resize_scale,
        "images": saved,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, required=True)
    parser.add_argument("--frame-step", type=int, default=100)
    parser.add_argument("--max-images", type=int, default=4)
    parser.add_argument("--resize-scale", type=float, default=1.0)
    parser.add_argument("--metadata", type=Path)
    args = parser.parse_args()
    result = extract_frames(
        args.video,
        args.output_dir,
        args.start_frame,
        args.frame_step,
        args.max_images,
        args.resize_scale,
    )
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.metadata:
        args.metadata.parent.mkdir(parents=True, exist_ok=True)
        args.metadata.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
