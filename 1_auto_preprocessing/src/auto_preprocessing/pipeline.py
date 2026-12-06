"""End-to-end orchestration for cable-sheath video preprocessing."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List

import cv2
import numpy as np

from .frame_slicing import extract_frames
from .video_alignment import detect_motion_start


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _library_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _files(path: Path, pattern: str) -> List[Path]:
    return sorted(path.glob(pattern))


def _image_stems(path: Path, pattern: str) -> List[str]:
    return [item.stem for item in _files(path, pattern)]


def _run_command(
    name: str,
    command: List[str],
    cwd: Path,
    logs_dir: Path,
    manifest: Dict[str, Any],
) -> None:
    print("\n[stage:{}] {}".format(name, " ".join(command)))
    result = subprocess.run(
        command,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
    )
    log_path = logs_dir / "{}.log".format(name)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(result.stdout, encoding="utf-8")
    print(result.stdout)
    manifest["commands"].append(
        {
            "stage": name,
            "command": command,
            "cwd": str(cwd),
            "returncode": result.returncode,
            "log": str(log_path),
        }
    )
    if result.returncode != 0:
        raise RuntimeError("Stage failed: {} (see {})".format(name, log_path))


def _require_equal(stage: str, expected: Iterable[str], actual: Iterable[str]) -> None:
    expected_set = set(expected)
    actual_set = set(actual)
    if expected_set != actual_set:
        missing = sorted(expected_set - actual_set)
        extra = sorted(actual_set - expected_set)
        raise RuntimeError(
            "{} validation failed; missing={}, extra={}".format(stage, missing, extra)
        )


def _validate_masks(frames: List[Path], masks_dir: Path) -> List[Path]:
    masks = _files(masks_dir, "*_between.png")
    _require_equal(
        "mask",
        [frame.stem for frame in frames],
        [mask.stem[:-len("_between")] for mask in masks],
    )
    for frame, mask in zip(frames, masks):
        image_data = cv2.imread(str(frame), cv2.IMREAD_UNCHANGED)
        mask_data = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE)
        if image_data is None or mask_data is None:
            raise RuntimeError("Cannot read frame or mask: {}, {}".format(frame, mask))
        if image_data.shape[:2] != mask_data.shape[:2]:
            raise RuntimeError("Mask shape mismatch: {}".format(mask))
        if not np.any(mask_data > 0):
            raise RuntimeError("Mask is empty: {}".format(mask))
    return masks


def _validate_rectified(frames: List[Path], rectified_dir: Path) -> List[Path]:
    rectified = _files(rectified_dir, "*_rect_subject.png")
    _require_equal(
        "rectified",
        [frame.stem for frame in frames],
        [item.stem[:-len("_rect_subject")] for item in rectified],
    )
    for frame, output in zip(frames, rectified):
        frame_data = cv2.imread(str(frame), cv2.IMREAD_UNCHANGED)
        output_data = cv2.imread(str(output), cv2.IMREAD_UNCHANGED)
        if frame_data is None or output_data is None:
            raise RuntimeError("Cannot read frame or rectified output")
        if output_data.shape[0] != frame_data.shape[0] or output_data.shape[1] <= 1:
            raise RuntimeError("Invalid rectified dimensions: {}".format(output))
    return rectified


def run_pipeline(config_path: Path, force: bool = False) -> Dict[str, Any]:
    """Run alignment, frame extraction, segmentation, preview, and rectification."""
    root = _library_root()
    config_path = _resolve(root, str(config_path))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    run_name = config["run_name"]
    output_root = _resolve(root, config.get("output_dir", "outputs/{}".format(run_name)))

    if output_root.exists():
        if not force:
            raise RuntimeError(
                "Output already exists: {}. Use force=True for a clean rerun.".format(output_root)
            )
        resolved = output_root.resolve()
        allowed_root = (root / "outputs").resolve()
        if allowed_root not in resolved.parents:
            raise RuntimeError("Refusing to remove output outside {}".format(allowed_root))
        shutil.rmtree(str(output_root))

    frames_dir = output_root / "frames"
    nms_dir = output_root / "segmentation" / "nms"
    lines_dir = output_root / "segmentation" / "lines"
    masks_dir = output_root / "segmentation" / "masks"
    previews_dir = output_root / "segmentation" / "previews"
    rectified_dir = output_root / "rectified"
    logs_dir = output_root / "logs"
    for path in [frames_dir, nms_dir, lines_dir, masks_dir, previews_dir, rectified_dir, logs_dir]:
        path.mkdir(parents=True, exist_ok=True)

    manifest: Dict[str, Any] = {
        "run_name": run_name,
        "started_at": datetime.now().isoformat(),
        "status": "running",
        "config": config,
        "commands": [],
        "stages": {},
    }
    manifest_path = output_root / "manifest.json"
    _write_json(manifest_path, manifest)

    try:
        video_path = _resolve(root, config["video"])
        extraction_cfg = dict(config.get("extraction", {}))
        offset_frames = int(extraction_cfg.pop("offset_frames", 0))
        explicit_start = extraction_cfg.pop("start_frame", None)
        if explicit_start is not None:
            # Long recordings can contain several motion episodes. An explicit
            # source-frame window avoids mistaking the first episode for the
            # episode selected by the operator or the height record.
            extraction_start = int(explicit_start) + offset_frames
            if extraction_start < 0:
                raise RuntimeError("extraction.start_frame plus offset_frames must be >= 0")
            alignment = {
                "trigger_frame": None,
                "explicit_start_frame": int(explicit_start),
                "used_fallback_start_frame": extraction_start,
            }
        else:
            alignment_cfg = config.get("alignment", {})
            alignment = detect_motion_start(video_path, **alignment_cfg)
            if alignment["trigger_frame"] is None:
                fallback = config.get("fallback_start_frame")
                if fallback is None:
                    raise RuntimeError("Motion was not detected and no fallback_start_frame is configured")
                start_frame = int(fallback)
                alignment["used_fallback_start_frame"] = start_frame
            else:
                start_frame = int(alignment["trigger_frame"])
            extraction_start = start_frame + offset_frames
        _write_json(output_root / "alignment.json", alignment)
        manifest["stages"]["alignment"] = alignment
        _write_json(manifest_path, manifest)
        requested_frame_step = int(extraction_cfg.get("frame_step", 0))
        if requested_frame_step <= 0:
            # Auto mode spreads at most max_images samples over the remaining video.
            # A late motion trigger may legitimately produce fewer than max_images.
            cap = cv2.VideoCapture(str(video_path))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            available_frames = total_frames - extraction_start
            if available_frames < 2:
                raise RuntimeError("Auto sampling needs at least two frames after the motion start")
            target_images = max(2, int(extraction_cfg["max_images"]))
            extraction_cfg["frame_step"] = max(1, int(np.ceil(available_frames / target_images)))
        extraction = extract_frames(
            video_path=video_path,
            output_dir=frames_dir,
            start_frame=extraction_start,
            **extraction_cfg
        )
        extraction["requested_frame_step"] = "auto" if requested_frame_step <= 0 else requested_frame_step
        _write_json(output_root / "frames.json", extraction)
        frames = _files(frames_dir, "*.png")
        if len(frames) < 2:
            raise RuntimeError("At least two extracted frames are required for stitching")
        if len(frames) > int(extraction_cfg["max_images"]):
            raise RuntimeError("Extracted more frames than the configured max_images")
        manifest["stages"]["extraction"] = extraction
        _write_json(manifest_path, manifest)

        checkpoint = _resolve(root, config["checkpoint"])
        segmentation_dir = root / "src" / "auto_preprocessing" / "segmentation"
        python = sys.executable
        _run_command(
            "infer_nms",
            [
                python,
                str(segmentation_dir / "infer_nms.py"),
                "--ckpt",
                str(checkpoint),
                "--img",
                str(frames_dir),
                "--out_dir",
                str(nms_dir),
            ],
            segmentation_dir,
            logs_dir,
            manifest,
        )
        nms = _files(nms_dir, "*_nms.png")
        bins = _files(nms_dir, "*_bin.png")
        _require_equal("nms", [x.stem for x in frames], [x.stem[:-len("_nms")] for x in nms])
        _require_equal("bin", [x.stem for x in frames], [x.stem[:-len("_bin")] for x in bins])
        manifest["stages"]["nms"] = {"nms_count": len(nms), "bin_count": len(bins)}
        _write_json(manifest_path, manifest)

        segmentation_cfg = config.get("segmentation", {})
        command = [
            python,
            str(segmentation_dir / "batch_infer.py"),
            "--nms_dir",
            str(nms_dir),
            "--out_lines",
            str(lines_dir),
            "--out_pics",
            str(masks_dir),
            "--no_intermediate",
        ]
        for key, value in segmentation_cfg.items():
            command.extend(["--{}".format(key), str(value)])
        _run_command("fit_boundaries", command, segmentation_dir, logs_dir, manifest)
        masks = _validate_masks(frames, masks_dir)
        manifest["stages"]["masks"] = {"count": len(masks)}
        _write_json(manifest_path, manifest)

        if config.get("export_crop_preview", True):
            _run_command(
                "crop_preview",
                [
                    python,
                    str(segmentation_dir / "keep_mask.py"),
                    "--img_dir",
                    str(frames_dir),
                    "--mask_dir",
                    str(masks_dir),
                    "--out_dir",
                    str(previews_dir),
                    "--mask_suffix",
                    "_between.png",
                    "--alpha",
                    "--tight_crop",
                ],
                segmentation_dir,
                logs_dir,
                manifest,
            )
            previews = _files(previews_dir, "*_kept_cropped.png")
            _require_equal(
                "preview",
                [x.stem for x in frames],
                [x.stem[:-len("_kept_cropped")] for x in previews],
            )
            manifest["stages"]["previews"] = {"count": len(previews)}
            _write_json(manifest_path, manifest)

        distortion_dir = root / "src" / "auto_preprocessing" / "distortion"
        rectification_cfg = config.get("rectification", {})
        command = [
            python,
            str(distortion_dir / "distortion_simplified_ba.py"),
            "--input-dir",
            str(frames_dir),
            "--mask-dir",
            str(masks_dir),
            "--output-dir",
            str(rectified_dir),
        ]
        for key, value in rectification_cfg.items():
            command.extend(["--{}".format(key.replace("_", "-")), str(value)])
        _run_command("rectify", command, distortion_dir, logs_dir, manifest)
        rectified = _validate_rectified(frames, rectified_dir)
        manifest["stages"]["rectification"] = {"count": len(rectified)}
        manifest["status"] = "completed"
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = str(exc)
        raise
    finally:
        manifest["finished_at"] = datetime.now().isoformat()
        _write_json(manifest_path, manifest)

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    manifest = run_pipeline(args.config, force=args.force)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
