#!/usr/bin/env python3
"""Root-level automation for the three cable-sheath processing modules."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
WORKFLOW_SUPPORT = ROOT / "workflow_support"
sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
if importlib.util.find_spec("segmentation_models_pytorch") is None:
    if (WORKFLOW_SUPPORT / "segmentation_models_pytorch" / "__init__.py").is_file():
        sys.path.insert(0, str(WORKFLOW_SUPPORT))
        existing_pythonpath = os.environ.get("PYTHONPATH", "")
        os.environ["PYTHONPATH"] = (
            str(WORKFLOW_SUPPORT)
            if not existing_pythonpath
            else str(WORKFLOW_SUPPORT) + os.pathsep + existing_pythonpath
        )
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
CLASS_COLORS_RGB = {
    0: (0, 0, 0),
    1: (44, 29, 223),
    2: (165, 236, 223),
    3: (0, 224, 192),
    4: (230, 214, 73),
    5: (3, 94, 147),
}

DEFAULT_MATCHING: Dict[str, Any] = {
    "resized_width": 640,
    "resized_height": 480,
    "xdiff_threshold_resized": 10.0,
    "max_abs_dx": 35.0,
    "min_abs_dy": 100.0,
    "max_abs_dy": 800.0,
    "y_direction": "positive",
    "cluster_bin_size": 4.0,
    "cluster_tolerance": 8.0,
    "min_inliers": 2,
    "default_dx": 0.0,
    "default_dy": 540.0,
    "smooth_radius": 4,
    "max_dx_deviation": 15.0,
    "max_dy_deviation": 80.0,
    "superglue": "outdoor",
    "max_keypoints": 2000,
    "nms_radius": 6,
    "keypoint_threshold": 0.005,
    "match_threshold": 0.2,
    "ransac_type": "auto",
    "ransac_thresh": 1.0,
    "ransac_min_inliers": 8,
    "roi_x_min": 0.25,
    "roi_x_max": 0.75,
    "roi_y0_min": 0.10,
    "roi_y0_max": 0.40,
    "roi_y1_min": 0.60,
    "roi_y1_max": 0.90,
}

SUPERGLUE_KEYS = {
    "resized_width",
    "resized_height",
    "superglue",
    "max_keypoints",
    "nms_radius",
    "keypoint_threshold",
    "match_threshold",
    "same_side_only",
    "ransac_type",
    "ransac_thresh",
    "ransac_min_inliers",
    "roi_x_min",
    "roi_x_max",
    "roi_y0_min",
    "roi_y0_max",
    "roi_y1_min",
    "roi_y1_max",
}

ESTIMATION_KEYS = {
    "resized_width",
    "resized_height",
    "xdiff_threshold_resized",
    "max_abs_dx",
    "min_abs_dy",
    "max_abs_dy",
    "y_direction",
    "cluster_bin_size",
    "cluster_tolerance",
    "min_inliers",
    "default_dx",
    "default_dy",
    "smooth_radius",
    "max_dx_deviation",
    "max_dy_deviation",
}


class WorkflowError(RuntimeError):
    """Raised for a user-actionable workflow failure."""


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def deep_update(target: Dict[str, Any], updates: Mapping[str, Any]) -> Dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, Mapping) and isinstance(target.get(key), dict):
            deep_update(target[key], value)
        else:
            target[key] = value
    return target


def resolve_path(value: str, base: Path = ROOT) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise WorkflowError("{} does not exist: {}".format(label, path))


def require_dir(path: Path, label: str) -> None:
    if not path.is_dir():
        raise WorkflowError("{} does not exist: {}".format(label, path))


def ensure_inside(path: Path, parent: Path, label: str) -> None:
    resolved = path.resolve()
    allowed = parent.resolve()
    if resolved == allowed or allowed not in resolved.parents:
        raise WorkflowError("{} must stay inside {}: {}".format(label, allowed, resolved))


def reset_directory(path: Path, allowed_parent: Path) -> None:
    if path.exists():
        ensure_inside(path, allowed_parent, "Removal target")
        shutil.rmtree(str(path))
    path.mkdir(parents=True, exist_ok=True)


def remove_directory(path: Path, allowed_parent: Path) -> None:
    if path.exists():
        ensure_inside(path, allowed_parent, "Removal target")
        shutil.rmtree(str(path))


def list_images(path: Path) -> List[Path]:
    require_dir(path, "Image directory")
    images = [
        item
        for item in path.iterdir()
        if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(
        images,
        key=lambda item: [
            int(token) if token.isdigit() else token.lower()
            for token in re.split(r"(\d+)", item.name)
        ],
    )


def selected_images(paths: Sequence[Path], start: int, max_frames: Optional[int]) -> List[Path]:
    selected = list(paths[max(0, int(start)):])
    if max_frames is not None and int(max_frames) > 0:
        selected = selected[: int(max_frames)]
    if len(selected) < 2:
        raise WorkflowError("Stitching requires at least two selected rectified images")
    return selected


def module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def stage_enabled(config: Mapping[str, Any], name: str) -> bool:
    return bool(config.get("stages", {}).get(name, True))


def set_stage(
    manifest: Dict[str, Any],
    manifest_path: Path,
    name: str,
    status: str,
    **details: Any,
) -> None:
    value = {"status": status, "updated_at": now()}
    value.update(details)
    manifest.setdefault("stages", {})[name] = value
    write_json(manifest_path, manifest)


def run_command(command: Sequence[str], cwd: Path, log_path: Path) -> Dict[str, Any]:
    print("\n[command] {}".format(" ".join(str(item) for item in command)))
    result = subprocess.run(
        [str(item) for item in command],
        cwd=str(cwd),
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(result.stdout, encoding="utf-8")
    if result.stdout:
        print(result.stdout)
    command_record = {
        "command": [str(item) for item in command],
        "cwd": str(cwd),
        "returncode": int(result.returncode),
        "log": str(log_path),
    }
    if result.returncode != 0:
        raise WorkflowError("Command failed with code {}. See {}".format(result.returncode, log_path))
    return command_record


def load_stitching_module(module_dir: Path) -> Any:
    script = module_dir / "auto_stitching.py"
    require_file(script, "3_auto_2D entry point")
    module_name = "_cable_auto_stitching"
    spec = importlib.util.spec_from_file_location(module_name, str(script))
    if spec is None or spec.loader is None:
        raise WorkflowError("Cannot import {}".format(script))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def prepare_context(config_path: Path, config: Mapping[str, Any]) -> Dict[str, Any]:
    run_name = str(config.get("run_name", "")).strip()
    if not run_name or not re.fullmatch(r"[A-Za-z0-9._-]+", run_name):
        raise WorkflowError("run_name must contain only letters, digits, dot, underscore, or dash")

    storage = dict(config.get("storage", {}))
    runs_root = resolve_path(str(storage.get("runs_dir", "runs")))
    run_dir = (runs_root / run_name).resolve()
    ensure_inside(run_dir, runs_root, "Workflow run directory")

    preprocessing_cfg = dict(config.get("preprocessing", {}))
    preprocessing_dir = resolve_path(str(preprocessing_cfg.get("module_dir", "1_auto_preprocessing")))
    preprocessing_source = resolve_path(
        str(preprocessing_cfg.get("config", "1_auto_preprocessing/configs/default.json"))
    )
    preprocessing_output_subdir = str(preprocessing_cfg.get("output_subdir", "preprocessing"))
    if Path(preprocessing_output_subdir).is_absolute():
        raise WorkflowError("preprocessing.output_subdir must be relative to the workflow run directory")
    preprocessing_output = (run_dir / preprocessing_output_subdir).resolve()
    ensure_inside(preprocessing_output, run_dir, "Preprocessing output")

    inputs = dict(config.get("inputs", {}))
    rectified_override = inputs.get("rectified_dir")
    rectified_dir = (
        resolve_path(str(rectified_override))
        if rectified_override
        else preprocessing_output / "rectified"
    )

    segmentation_cfg = dict(config.get("segmentation", {}))
    segmentation_dir = resolve_path(str(segmentation_cfg.get("module_dir", "2_seg")))
    checkpoint = resolve_path(
        str(segmentation_cfg.get("checkpoint", "2_seg/pretrained/s9_deeplabv3plus_r50.pth"))
    )
    segmentation_override = inputs.get("segmentation_dir")
    segmentation_output = (
        resolve_path(str(segmentation_override))
        if segmentation_override
        else run_dir / "segmentation"
    )

    stitching_cfg = dict(config.get("stitching", {}))
    stitching_dir = resolve_path(str(stitching_cfg.get("module_dir", "3_auto_2D")))
    match_override = inputs.get("match_dir")
    match_dir = resolve_path(str(match_override)) if match_override else run_dir / "matching"

    return {
        "config_path": config_path.resolve(),
        "run_name": run_name,
        "runs_root": runs_root,
        "run_dir": run_dir,
        "temporary_dir": run_dir / "temporary",
        "logs_dir": run_dir / "logs",
        "manifest_path": run_dir / "workflow_manifest.json",
        "preprocessing_dir": preprocessing_dir,
        "preprocessing_source": preprocessing_source,
        "preprocessing_output": preprocessing_output,
        "rectified_dir": rectified_dir,
        "segmentation_dir": segmentation_dir,
        "segmentation_checkpoint": checkpoint,
        "segmentation_output": segmentation_output,
        "stitching_dir": stitching_dir,
        "matching_dir": match_dir,
        "stitching_output": run_dir / "stitching",
    }


def preflight(config: Mapping[str, Any], context: Mapping[str, Any]) -> List[str]:
    errors: List[str] = []

    def check_file(path: Path, label: str) -> None:
        if not path.is_file():
            errors.append("{} does not exist: {}".format(label, path))

    def check_dir(path: Path, label: str) -> None:
        if not path.is_dir():
            errors.append("{} does not exist: {}".format(label, path))

    if stage_enabled(config, "preprocessing"):
        check_file(context["preprocessing_source"], "Preprocessing config")
        check_file(context["preprocessing_dir"] / "run_pipeline.py", "Preprocessing entry point")
        if context["preprocessing_source"].is_file():
            try:
                preprocessing = read_json(context["preprocessing_source"])
                deep_update(preprocessing, dict(config.get("preprocessing", {}).get("overrides", {})))
                video = preprocessing.get("video")
                if video:
                    check_file(
                        resolve_path(str(video), context["preprocessing_dir"]),
                        "Input video",
                    )
                else:
                    errors.append("preprocessing.overrides.video is required")
                checkpoint = preprocessing.get("checkpoint", "checkpoints/hed_best.pth")
                check_file(
                    resolve_path(str(checkpoint), context["preprocessing_dir"]),
                    "HED checkpoint",
                )
            except (OSError, ValueError, TypeError) as exc:
                errors.append("Invalid preprocessing configuration: {}".format(exc))
    else:
        check_dir(context["rectified_dir"], "inputs.rectified_dir")

    if stage_enabled(config, "segmentation"):
        check_file(context["segmentation_dir"] / "infer.py", "Segmentation entry point")
        check_file(context["segmentation_checkpoint"], "Segmentation checkpoint")
        try:
            ensure_inside(context["segmentation_output"], context["run_dir"], "Segmentation output")
        except WorkflowError as exc:
            errors.append(str(exc))
        if not module_available("segmentation_models_pytorch"):
            errors.append(
                "No DeepLabV3+ implementation is available. Install segmentation-models-pytorch "
                "or restore workflow_support/segmentation_models_pytorch/."
            )
    elif stage_enabled(config, "render_defects"):
        check_dir(context["segmentation_output"], "inputs.segmentation_dir")

    if stage_enabled(config, "stitching"):
        check_file(context["stitching_dir"] / "auto_stitching.py", "Stitching entry point")
        stitching_cfg = dict(config.get("stitching", {}))
        if bool(stitching_cfg.get("run_superglue", True)):
            check_file(
                context["stitching_dir"] / "match_pairs_ransac_crop.py",
                "SuperGlue matcher",
            )
            weights_dir = context["stitching_dir"] / "models" / "weights"
            check_file(weights_dir / "superpoint_v1.pth", "SuperPoint checkpoint")
            superglue = str(stitching_cfg.get("matching", {}).get("superglue", "outdoor"))
            check_file(weights_dir / "superglue_{}.pth".format(superglue), "SuperGlue checkpoint")
            try:
                ensure_inside(context["matching_dir"], context["run_dir"], "Generated matching directory")
            except WorkflowError as exc:
                errors.append(str(exc))
        else:
            check_dir(context["matching_dir"], "Cached matching directory")

    if stage_enabled(config, "render_defects") and not stage_enabled(config, "stitching"):
        errors.append("render_defects requires stitching so that placements can be calculated")

    return errors


def create_preprocessing_config(config: Mapping[str, Any], context: Mapping[str, Any]) -> Path:
    source = read_json(context["preprocessing_source"])
    deep_update(source, dict(config.get("preprocessing", {}).get("overrides", {})))
    source["run_name"] = context["run_name"]
    source["output_dir"] = str(context["preprocessing_output"])
    target = context["temporary_dir"] / "preprocessing_config.json"
    write_json(target, source)
    return target


def validate_preprocessing_output(rectified_dir: Path) -> List[Path]:
    paths = list_images(rectified_dir)
    if len(paths) < 2:
        raise WorkflowError("Preprocessing must produce at least two rectified images: {}".format(rectified_dir))
    return paths


def run_preprocessing(
    config: Mapping[str, Any],
    context: Mapping[str, Any],
    manifest: Dict[str, Any],
    resume: bool,
) -> List[Path]:
    manifest_path = context["manifest_path"]
    rectified_dir = context["rectified_dir"]
    existing_manifest = context["preprocessing_output"] / "manifest.json"
    if resume and existing_manifest.is_file():
        existing = read_json(existing_manifest)
        if existing.get("status") == "completed":
            paths = validate_preprocessing_output(rectified_dir)
            set_stage(
                manifest,
                manifest_path,
                "preprocessing",
                "reused",
                output_dir=str(context["preprocessing_output"]),
                rectified_dir=str(rectified_dir),
                image_count=len(paths),
            )
            return paths

    remove_directory(context["preprocessing_output"], context["run_dir"])
    generated_config = create_preprocessing_config(config, context)
    command = [
        sys.executable,
        str(context["preprocessing_dir"] / "run_pipeline.py"),
        "--config",
        str(generated_config),
    ]
    set_stage(manifest, manifest_path, "preprocessing", "running")
    record = run_command(
        command,
        cwd=context["preprocessing_dir"],
        log_path=context["logs_dir"] / "preprocessing.log",
    )
    module_manifest = read_json(existing_manifest)
    if module_manifest.get("status") != "completed":
        raise WorkflowError("Preprocessing did not finish successfully: {}".format(existing_manifest))
    paths = validate_preprocessing_output(rectified_dir)
    set_stage(
        manifest,
        manifest_path,
        "preprocessing",
        "completed",
        command=record,
        output_dir=str(context["preprocessing_output"]),
        rectified_dir=str(rectified_dir),
        image_count=len(paths),
        module_manifest=str(existing_manifest),
    )
    return paths


def segmentation_paths(rectified_paths: Sequence[Path], output_dir: Path) -> List[Dict[str, Path]]:
    return [
        {
            "rectified": path,
            "overlay": output_dir / "{}_overlay.png".format(path.stem),
            "mask": output_dir / "{}_mask.png".format(path.stem),
        }
        for path in rectified_paths
    ]


def validate_segmentation_output(
    rectified_paths: Sequence[Path],
    output_dir: Path,
    allowed_classes: Iterable[int] = range(6),
) -> List[Dict[str, Path]]:
    groups = segmentation_paths(rectified_paths, output_dir)
    allowed = set(int(item) for item in allowed_classes)
    for group in groups:
        rectified = cv2.imread(str(group["rectified"]), cv2.IMREAD_UNCHANGED)
        overlay = cv2.imread(str(group["overlay"]), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(group["mask"]), cv2.IMREAD_GRAYSCALE)
        if rectified is None:
            raise WorkflowError("Cannot read rectified image: {}".format(group["rectified"]))
        if overlay is None:
            raise WorkflowError("Missing or unreadable overlay: {}".format(group["overlay"]))
        if mask is None:
            raise WorkflowError("Missing or unreadable mask: {}".format(group["mask"]))
        if overlay.shape[:2] != rectified.shape[:2]:
            raise WorkflowError("Overlay size mismatch: {}".format(group["overlay"]))
        if mask.shape[:2] != rectified.shape[:2]:
            raise WorkflowError("Mask size mismatch: {}".format(group["mask"]))
        unexpected = set(int(item) for item in np.unique(mask)) - allowed
        if unexpected:
            raise WorkflowError(
                "Mask contains unexpected classes {}: {}".format(sorted(unexpected), group["mask"])
            )
    return groups


def run_segmentation(
    config: Mapping[str, Any],
    context: Mapping[str, Any],
    manifest: Dict[str, Any],
    rectified_paths: Sequence[Path],
    resume: bool,
) -> List[Dict[str, Path]]:
    manifest_path = context["manifest_path"]
    output_dir = context["segmentation_output"]
    if resume and output_dir.is_dir():
        try:
            groups = validate_segmentation_output(rectified_paths, output_dir)
            set_stage(
                manifest,
                manifest_path,
                "segmentation",
                "reused",
                output_dir=str(output_dir),
                image_count=len(groups),
            )
            return groups
        except WorkflowError:
            pass

    reset_directory(output_dir, context["run_dir"])
    segmentation_cfg = dict(config.get("segmentation", {}))
    command = [
        sys.executable,
        str(context["segmentation_dir"] / "infer.py"),
        "--image_dir",
        str(context["rectified_dir"]),
        "--checkpoint",
        str(context["segmentation_checkpoint"]),
        "--output_dir",
        str(output_dir),
        "--alpha",
        str(float(segmentation_cfg.get("alpha", 0.45))),
    ]
    if bool(segmentation_cfg.get("tta", False)):
        command.append("--tta")
    if bool(segmentation_cfg.get("save_solid", False)):
        command.append("--save_mask")

    set_stage(manifest, manifest_path, "segmentation", "running")
    record = run_command(
        command,
        cwd=context["segmentation_dir"],
        log_path=context["logs_dir"] / "segmentation.log",
    )
    groups = validate_segmentation_output(rectified_paths, output_dir)
    set_stage(
        manifest,
        manifest_path,
        "segmentation",
        "completed",
        command=record,
        output_dir=str(output_dir),
        checkpoint=str(context["segmentation_checkpoint"]),
        image_count=len(groups),
    )
    return groups


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise WorkflowError("Failed to write image: {}".format(path))


def stitch_summary(records: Sequence[Any], canvas: Mapping[str, Any]) -> Dict[str, Any]:
    dx = np.asarray([record.used_dx for record in records], dtype=np.float64)
    dy = np.asarray([record.used_dy for record in records], dtype=np.float64)
    fallback_count = sum("fallback_previous" in record.status for record in records)
    smoothed_count = sum("smoothed_local_outlier" in record.status for record in records)
    fallback_ratio = float(fallback_count / len(records)) if records else 0.0
    result = dict(canvas)
    result.update(
        {
            "matching_backend": "SuperPoint + SuperGlue + ROI + RANSAC",
            "pair_count": len(records),
            "median_dx": float(np.median(dx)) if len(dx) else 0.0,
            "median_dy": float(np.median(dy)) if len(dy) else 0.0,
            "min_dy": float(np.min(dy)) if len(dy) else 0.0,
            "max_dy": float(np.max(dy)) if len(dy) else 0.0,
            "fallback_count": int(fallback_count),
            "fallback_ratio": fallback_ratio,
            "smoothed_count": int(smoothed_count),
        }
    )
    if fallback_ratio > 0.10:
        result["quality_warning"] = (
            "More than 10% of adjacent pairs used fallback_previous. "
            "Inspect matching artifacts and pair_shifts.csv."
        )
    return result


def build_placements(
    module: Any,
    paths: Sequence[Path],
    positions: Sequence[Tuple[float, float]],
    canvas: Mapping[str, Any],
    center_half_width: Optional[int],
) -> List[Dict[str, Any]]:
    placements = []
    for path, (x, y) in zip(paths, positions):
        bgr, validity = module.read_bgr_and_mask(path)
        strip, _, crop_left = module.crop_center_strip(bgr, validity, center_half_width)
        x_int = int(round(x))
        y_int = int(round(y))
        placements.append(
            {
                "frame_name": path.name,
                "frame_stem": path.stem,
                "x": float(x),
                "y": float(y),
                "canvas_x": x_int - int(canvas["min_x"]),
                "canvas_y": y_int - int(canvas["min_y"]),
                "source_width": int(bgr.shape[1]),
                "source_height": int(bgr.shape[0]),
                "source_crop_left": int(crop_left),
                "rendered_width": int(strip.shape[1]),
                "rendered_height": int(strip.shape[0]),
            }
        )
    return placements


def matching_parameters(config: Mapping[str, Any]) -> Dict[str, Any]:
    values = dict(DEFAULT_MATCHING)
    values.update(dict(config.get("stitching", {}).get("matching", {})))
    return values


def load_reusable_stitching(
    selected: Sequence[Path],
    output_dir: Path,
) -> Optional[Tuple[List[Tuple[float, float]], Dict[str, Any], List[Dict[str, Any]]]]:
    placements_path = output_dir / "placements.json"
    metadata_path = output_dir / "stitch_metadata.json"
    texture_path = output_dir / "texture_mosaic_rgba.png"
    if not (placements_path.is_file() and metadata_path.is_file() and texture_path.is_file()):
        return None
    placements = read_json(placements_path)
    if [item.get("frame_name") for item in placements] != [item.name for item in selected]:
        return None
    positions = [(float(item["x"]), float(item["y"])) for item in placements]
    return positions, read_json(metadata_path), placements


def apply_height_assistance(
    records: List[Any],
    paths: Sequence[Path],
    context: Mapping[str, Any],
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    """Use measured height differences for low-texture longitudinal motion.

    Feature diagnostics are retained separately. This mode is explicitly
    reported and never presented as feature-only image registration.
    """
    import bisect

    height_cfg = dict(config.get("height_assist", {}))
    csv_path = resolve_path(str(height_cfg["height_csv"]))
    timestamps: List[datetime] = []
    heights: List[float] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            timestamps.append(datetime.fromisoformat(row["timestamp"]))
            heights.append(float(row["height"]))
    if len(timestamps) < 2:
        raise WorkflowError("height_assist requires at least two height records")
    extraction = read_json(context["preprocessing_output"] / "frames.json")
    source_times = {item["output_file"]: float(item["source_time_sec"]) for item in extraction["images"]}
    video_start = datetime.fromisoformat(str(height_cfg["video_start"]))
    scale = float(height_cfg["pixels_per_height_unit"])
    direction = str(height_cfg.get("height_direction", "increasing"))
    if direction not in ("increasing", "decreasing"):
        raise WorkflowError("height_assist.height_direction must be increasing or decreasing")
    module = load_stitching_module(context["stitching_dir"])
    module.write_pair_diagnostics(records, context["stitching_output"] / "feature_pair_shifts.csv")
    values = []
    for record, path0, path1 in zip(records, paths, paths[1:]):
        name0 = path0.name.replace("_rect_subject.png", ".png")
        name1 = path1.name.replace("_rect_subject.png", ".png")
        t0 = video_start.timestamp() + source_times[name0]
        t1 = video_start.timestamp() + source_times[name1]
        i0 = min(max(bisect.bisect_left(timestamps, datetime.fromtimestamp(t0)), 0), len(timestamps) - 1)
        i1 = min(max(bisect.bisect_left(timestamps, datetime.fromtimestamp(t1)), 0), len(timestamps) - 1)
        delta = heights[i1] - heights[i0]
        # Short stationary and reverse-motion episodes are real, especially
        # near cable clamps. Preserve their signed displacement rather than
        # forcing every interval to follow the overall ascent/descent trend.
        record.used_dx = 0.0
        record.used_dy = float(delta * scale)
        record.status = "height_assisted|" + record.status.replace("fallback_previous", "feature_fallback")
        values.append({"frame0": path0.name, "frame1": path1.name, "height0": heights[i0], "height1": heights[i1], "used_dy": record.used_dy})
    report = {
        "enabled": True,
        "method": "measured_height_difference",
        "height_csv": str(csv_path),
        "video_start": video_start.isoformat(),
        "pixels_per_height_unit": scale,
        "height_direction": direction,
        "feature_fallback_count": sum("feature_fallback" in record.status for record in records),
        "stationary_or_reverse_pair_count": sum(
            (item["height1"] - item["height0"]) * (1.0 if direction == "increasing" else -1.0) <= 0
            for item in values
        ),
        "pairs": values,
    }
    write_json(context["stitching_output"] / "height_assist_report.json", report)
    return report


def run_stitching(
    config: Mapping[str, Any],
    context: Mapping[str, Any],
    manifest: Dict[str, Any],
    rectified_paths: Sequence[Path],
    resume: bool,
) -> Tuple[Any, List[Path], List[Tuple[float, float]], Dict[str, Any], List[Dict[str, Any]]]:
    manifest_path = context["manifest_path"]
    stitching_cfg = dict(config.get("stitching", {}))
    start = int(stitching_cfg.get("start", 0))
    raw_max_frames = stitching_cfg.get("max_frames")
    max_frames = None if raw_max_frames in (None, 0) else int(raw_max_frames)
    paths = selected_images(rectified_paths, start=start, max_frames=max_frames)
    output_dir = context["stitching_output"]
    module = load_stitching_module(context["stitching_dir"])

    if resume:
        reusable = load_reusable_stitching(paths, output_dir)
        if reusable is not None:
            positions, metadata, placements = reusable
            set_stage(
                manifest,
                manifest_path,
                "stitching",
                "reused",
                output_dir=str(output_dir),
                image_count=len(paths),
                pair_count=max(0, len(paths) - 1),
            )
            return module, paths, positions, metadata, placements

    reset_directory(output_dir, context["run_dir"])
    context["temporary_dir"].mkdir(parents=True, exist_ok=True)
    pairs_file = context["temporary_dir"] / "input_pairs.txt"
    module.generate_pairs_file(paths, pairs_file)

    params = matching_parameters(config)
    match_dir = context["matching_dir"]
    match_input_dir = context["rectified_dir"]
    if bool(params.get("photometric_normalization", False)):
        # Low-light cable images can contain useful detail with very little
        # contrast. Normalize only the matching copies; measurements, defect
        # masks and delivered textures continue to use the original pixels.
        match_input_dir = context["run_dir"] / "matching_inputs"
        reset_directory(match_input_dir, context["run_dir"])
        for path in paths:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise WorkflowError("Cannot read matching input: {}".format(path))
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            lightness = lab[:, :, 0]
            low, high = np.percentile(lightness, [1.0, 99.0])
            if high > low + 1.0:
                lightness = np.clip((lightness.astype(np.float32) - low) * 255.0 / (high - low), 0, 255).astype(np.uint8)
            lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lightness)
            write_image(match_input_dir / path.name, cv2.cvtColor(lab, cv2.COLOR_LAB2BGR))
    run_superglue = bool(stitching_cfg.get("run_superglue", True))
    if run_superglue:
        match_dir.mkdir(parents=True, exist_ok=True)
        superglue_kwargs = {key: params[key] for key in SUPERGLUE_KEYS}
        superglue_kwargs["resize_width"] = superglue_kwargs.pop("resized_width")
        superglue_kwargs["resize_height"] = superglue_kwargs.pop("resized_height")
        module.run_superglue_matching(
            repository_root=context["stitching_dir"],
            input_dir=match_input_dir,
            pairs_file=pairs_file,
            output_dir=match_dir,
            max_length=max(0, len(paths) - 1),
            viz=bool(stitching_cfg.get("superglue_viz", True)),
            cache=bool(stitching_cfg.get("reuse_match_cache", True)),
            force_cpu=bool(stitching_cfg.get("force_cpu", False)),
            **superglue_kwargs
        )
    else:
        module.validate_match_artifacts(paths, match_dir)

    estimation_kwargs = {key: params[key] for key in ESTIMATION_KEYS}
    records = module.estimate_sequence_translations(paths, match_dir=match_dir, **estimation_kwargs)
    height_report = None
    if bool(config.get("height_assist", {}).get("enabled", False)):
        height_report = apply_height_assistance(records, paths, context, config)
    positions = module.cumulative_positions(
        records,
        accumulate_dx=bool(stitching_cfg.get("accumulate_dx", True)),
    )
    center_half_width = stitching_cfg.get("center_half_width")
    center_half_width = None if center_half_width in (None, 0) else int(center_half_width)
    texture, canvas = module.compose_mosaic(
        paths,
        positions,
        center_half_width=center_half_width,
        feather_px=int(stitching_cfg.get("feather_px", 0)),
        blend_mode=str(stitching_cfg.get("blend_mode", "overlay")),
    )

    diagnostics_path = output_dir / "pair_shifts.csv"
    metadata_path = output_dir / "stitch_metadata.json"
    placements_path = output_dir / "placements.json"
    texture_rgba_path = output_dir / "texture_mosaic_rgba.png"
    texture_white_path = output_dir / "texture_mosaic_white_bg.png"
    preview_path = output_dir / "pair_match_preview.png"
    module.write_pair_diagnostics(records, diagnostics_path)
    write_image(texture_rgba_path, texture)
    write_image(texture_white_path, module.rgba_on_white(texture))
    preview_index = max(0, min(int(stitching_cfg.get("preview_pair_index", 10)), len(paths) - 2))
    module.draw_pair_artifact_preview(
        paths[preview_index],
        paths[preview_index + 1],
        match_dir=match_dir,
        output_path=preview_path,
        resized_width=int(params["resized_width"]),
        resized_height=int(params["resized_height"]),
    )

    metadata = stitch_summary(records, canvas)
    metadata.update(
        {
            "input_dir": str(context["rectified_dir"]),
            "matching_dir": str(match_dir),
            "output_dir": str(output_dir),
            "input_pairs": str(pairs_file),
            "first_frame": paths[0].name,
            "last_frame": paths[-1].name,
            "frame_count": len(paths),
            "accumulate_dx": bool(stitching_cfg.get("accumulate_dx", True)),
            "pair_shifts_csv": str(diagnostics_path),
            "texture_mosaic_rgba": str(texture_rgba_path),
            "texture_mosaic_white_bg": str(texture_white_path),
            "pair_match_preview": str(preview_path),
            "registration_method": "height_assisted" if height_report else "feature_matching",
            "height_assist": ({key: value for key, value in height_report.items() if key != "pairs"} if height_report else None),
        }
    )
    placements = build_placements(module, paths, positions, canvas, center_half_width)
    write_json(metadata_path, metadata)
    write_json(placements_path, placements)
    set_stage(
        manifest,
        manifest_path,
        "stitching",
        "completed",
        output_dir=str(output_dir),
        matching_dir=str(match_dir),
        image_count=len(paths),
        pair_count=len(records),
        fallback_ratio=metadata["fallback_ratio"],
        quality_warning=metadata.get("quality_warning"),
    )
    return module, paths, positions, metadata, placements


def crop_gray_center(image: np.ndarray, half_width: Optional[int]) -> np.ndarray:
    if half_width is None or half_width <= 0 or 2 * half_width + 1 >= image.shape[1]:
        return image
    width = min(image.shape[1], 2 * int(half_width) + 1)
    left = max(0, (image.shape[1] - width) // 2)
    return image[:, left : left + width]


def compose_class_mask(
    paths: Sequence[Path],
    positions: Sequence[Tuple[float, float]],
    canvas: Mapping[str, Any],
    center_half_width: Optional[int],
) -> Tuple[np.ndarray, np.ndarray]:
    height = int(canvas["canvas_height"])
    width = int(canvas["canvas_width"])
    result = np.zeros((height, width), dtype=np.uint8)
    coverage = np.zeros((height, width), dtype=np.uint8)
    allowed = set(CLASS_COLORS_RGB)
    for path, (x, y) in zip(paths, positions):
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise WorkflowError("Cannot read class mask: {}".format(path))
        mask = crop_gray_center(mask, center_half_width)
        unexpected = set(int(item) for item in np.unique(mask)) - allowed
        if unexpected:
            raise WorkflowError("Unexpected classes {} in {}".format(sorted(unexpected), path))
        x0 = int(round(x)) - int(canvas["min_x"])
        y0 = int(round(y)) - int(canvas["min_y"])
        x1 = x0 + mask.shape[1]
        y1 = y0 + mask.shape[0]
        result[y0:y1, x0:x1] = mask
        coverage[y0:y1, x0:x1] = 255
    return result, coverage


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    rgb = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    for class_id, color in CLASS_COLORS_RGB.items():
        rgb[mask == class_id] = color
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def mask_statistics(mask: np.ndarray, coverage: np.ndarray) -> Dict[str, Any]:
    valid = coverage > 0
    covered_pixels = int(np.count_nonzero(valid))
    classes = {}
    for class_id in sorted(CLASS_COLORS_RGB):
        count = int(np.count_nonzero((mask == class_id) & valid))
        classes[str(class_id)] = {
            "pixels": count,
            "fraction_of_covered_area": float(count / covered_pixels) if covered_pixels else 0.0,
        }
    return {
        "covered_pixels": covered_pixels,
        "canvas_pixels": int(mask.size),
        "classes": classes,
    }


def run_defect_rendering(
    context: Mapping[str, Any],
    manifest: Dict[str, Any],
    module: Any,
    rectified_paths: Sequence[Path],
    positions: Sequence[Tuple[float, float]],
    metadata: Mapping[str, Any],
    resume: bool,
) -> Dict[str, Any]:
    manifest_path = context["manifest_path"]
    output_dir = context["stitching_output"]
    overlay_rgba_path = output_dir / "defect_overlay_mosaic_rgba.png"
    overlay_white_path = output_dir / "defect_overlay_mosaic_white_bg.png"
    mask_path = output_dir / "defect_mask_mosaic.png"
    color_mask_path = output_dir / "defect_mask_mosaic_color.png"
    coverage_path = output_dir / "defect_coverage.png"
    statistics_path = output_dir / "defect_statistics.json"
    required = [
        overlay_rgba_path,
        overlay_white_path,
        mask_path,
        color_mask_path,
        coverage_path,
        statistics_path,
    ]
    if resume and all(path.is_file() for path in required):
        set_stage(
            manifest,
            manifest_path,
            "render_defects",
            "reused",
            output_dir=str(output_dir),
        )
        return read_json(statistics_path)

    groups = validate_segmentation_output(rectified_paths, context["segmentation_output"])
    overlay_paths = [item["overlay"] for item in groups]
    mask_paths = [item["mask"] for item in groups]
    center_half_width = metadata.get("center_half_width")
    center_half_width = None if center_half_width in (None, 0) else int(center_half_width)
    overlay_mosaic, overlay_canvas = module.compose_mosaic(
        overlay_paths,
        positions,
        center_half_width=center_half_width,
        feather_px=0,
        blend_mode="overlay",
    )
    for key in ("canvas_width", "canvas_height", "min_x", "min_y"):
        if int(overlay_canvas[key]) != int(metadata[key]):
            raise WorkflowError("Overlay canvas differs from texture canvas for {}".format(key))
    mask_mosaic, coverage = compose_class_mask(
        mask_paths,
        positions,
        metadata,
        center_half_width=center_half_width,
    )
    statistics = mask_statistics(mask_mosaic, coverage)
    statistics["outputs"] = {
        "defect_overlay_mosaic_rgba": str(overlay_rgba_path),
        "defect_overlay_mosaic_white_bg": str(overlay_white_path),
        "defect_mask_mosaic": str(mask_path),
        "defect_mask_mosaic_color": str(color_mask_path),
        "defect_coverage": str(coverage_path),
    }
    write_image(overlay_rgba_path, overlay_mosaic)
    write_image(overlay_white_path, module.rgba_on_white(overlay_mosaic))
    write_image(mask_path, mask_mosaic)
    write_image(color_mask_path, colorize_mask(mask_mosaic))
    write_image(coverage_path, coverage)
    write_json(statistics_path, statistics)
    set_stage(
        manifest,
        manifest_path,
        "render_defects",
        "completed",
        output_dir=str(output_dir),
        statistics=str(statistics_path),
    )
    return statistics


def iter_workflow(
    config_path: Path, config: Dict[str, Any], args: argparse.Namespace
) -> Iterator[str]:
    """Run the shared pipeline, yielding milestones after outputs are recorded."""
    from workflow_steps import (
        center_crop_inputs,
        common_coverage_crop,
        cylindrical_unwrap,
        evaluate_stitching_quality,
    )

    context = prepare_context(config_path, config)
    errors = preflight(config, context)
    if args.preflight_only:
        if errors:
            print("Preflight failed:")
            for error in errors:
                print("  - {}".format(error))
            raise SystemExit(2)
        print("Preflight passed for {}".format(context["run_name"]))
        return
    if errors:
        raise WorkflowError("Preflight failed:\n- " + "\n- ".join(errors))

    run_dir = context["run_dir"]
    if run_dir.exists():
        if args.force:
            reset_directory(run_dir, context["runs_root"])
        elif not args.resume:
            raise WorkflowError(
                "Workflow output already exists: {}. Use --resume or --force.".format(run_dir)
            )
    else:
        try:
            run_dir.mkdir(parents=True, exist_ok=args.resume)
        except FileExistsError as exc:
            raise WorkflowError("Workflow output was just created by another run: {}".format(run_dir)) from exc
    context["temporary_dir"].mkdir(parents=True, exist_ok=True)
    context["logs_dir"].mkdir(parents=True, exist_ok=True)

    manifest_path = context["manifest_path"]
    if args.resume and manifest_path.is_file():
        manifest = read_json(manifest_path)
        manifest["resumed_at"] = now()
    else:
        manifest = {
            "run_name": context["run_name"],
            "started_at": now(),
            "status": "running",
            "config_path": str(config_path.resolve()),
            "config": config,
            "python": sys.executable,
            "stages": {},
        }
    write_json(manifest_path, manifest)

    try:
        yield "started"
        if stage_enabled(config, "preprocessing"):
            rectified_paths = run_preprocessing(config, context, manifest, args.resume)
        else:
            rectified_paths = validate_preprocessing_output(context["rectified_dir"])
            set_stage(
                manifest,
                manifest_path,
                "preprocessing",
                "skipped",
                rectified_dir=str(context["rectified_dir"]),
                image_count=len(rectified_paths),
            )
        yield "preprocessing"

        source_frames_dir = context["preprocessing_output"] / "frames"
        source_sheath_masks_dir = context["preprocessing_output"] / "segmentation" / "masks"
        source_rectified_dir = context["rectified_dir"]
        cylinder_cfg = dict(config.get("cylindrical_unwrap", {}))
        if bool(cylinder_cfg.get("enabled", False)):
            frames_dir = resolve_path(str(cylinder_cfg.get("frames_dir", source_frames_dir)))
            masks_dir = resolve_path(str(cylinder_cfg.get("sheath_masks_dir", source_sheath_masks_dir)))
            reference_dir = resolve_path(str(cylinder_cfg.get("reference_rectified_dir", source_rectified_dir)))
            cylinder_report = cylindrical_unwrap(
                frames_dir=frames_dir,
                sheath_masks_dir=masks_dir,
                reference_rectified_dir=reference_dir,
                output_dir=context["run_dir"] / "cylindrical",
                config=cylinder_cfg,
            )
            set_stage(
                manifest,
                manifest_path,
                "cylindrical_unwrap",
                "completed",
                output_dir=str(context["run_dir"] / "cylindrical"),
                frame_count=len(cylinder_report["frames"]),
                model="empirical_not_optically_calibrated",
            )
        else:
            set_stage(manifest, manifest_path, "cylindrical_unwrap", "skipped")

        if stage_enabled(config, "segmentation"):
            run_segmentation(config, context, manifest, rectified_paths, args.resume)
        elif stage_enabled(config, "render_defects"):
            validate_segmentation_output(rectified_paths, context["segmentation_output"])
            set_stage(
                manifest,
                manifest_path,
                "segmentation",
                "skipped",
                output_dir=str(context["segmentation_output"]),
            )
        else:
            set_stage(manifest, manifest_path, "segmentation", "skipped")
        yield "segmentation"

        transform_cfg = dict(config.get("input_transform", {}))
        width_fraction = float(transform_cfg.get("center_width_fraction", 1.0))
        height_fraction = float(transform_cfg.get("center_height_fraction", 1.0))
        width_outlier_ratio = float(transform_cfg.get("width_outlier_ratio", 0.0))
        if width_fraction < 1.0 or height_fraction < 1.0 or width_outlier_ratio > 0:
            crop_report = center_crop_inputs(
                rectified_dir=context["rectified_dir"],
                segmentation_dir=context["segmentation_output"] if stage_enabled(config, "render_defects") else None,
                output_dir=context["run_dir"] / "processed_inputs",
                width_fraction=width_fraction,
                height_fraction=height_fraction,
                width_outlier_ratio=width_outlier_ratio,
            )
            context["rectified_dir"] = Path(crop_report["rectified_dir"])
            if crop_report["segmentation_dir"]:
                context["segmentation_output"] = Path(crop_report["segmentation_dir"])
            rectified_paths = validate_preprocessing_output(context["rectified_dir"])
            if stage_enabled(config, "render_defects"):
                validate_segmentation_output(rectified_paths, context["segmentation_output"])
            set_stage(
                manifest,
                manifest_path,
                "input_transform",
                "completed",
                rectified_dir=str(context["rectified_dir"]),
                segmentation_dir=str(context["segmentation_output"]),
                frame_count=crop_report["frame_count"],
                excluded_frames=crop_report["excluded_frames"],
            )
        else:
            set_stage(manifest, manifest_path, "input_transform", "skipped")
        yield "input_transform"

        if stage_enabled(config, "stitching"):
            module, stitched_paths, positions, metadata, placements = run_stitching(
                config,
                context,
                manifest,
                rectified_paths,
                args.resume,
            )
        else:
            raise WorkflowError("stitching must be enabled for this workflow")
        yield "stitching"

        quality_cfg = dict(config.get("quality_control", {}))
        if bool(quality_cfg.get("enabled", True)):
            quality = evaluate_stitching_quality(context["stitching_output"], metadata, quality_cfg)
            set_stage(
                manifest,
                manifest_path,
                "quality_control",
                quality["status"],
                report=str(context["stitching_output"] / "quality_report.json"),
                errors=quality["errors"],
                warnings=quality["warnings"],
            )
            if quality["errors"] and bool(quality_cfg.get("fail_on_error", True)):
                raise WorkflowError(
                    "Stitching quality checks failed; inspect matching images and quality_report.json: "
                    + " | ".join(quality["errors"])
                )
        else:
            set_stage(manifest, manifest_path, "quality_control", "skipped")
        yield "quality_control"

        if stage_enabled(config, "render_defects"):
            run_defect_rendering(
                context,
                manifest,
                module,
                stitched_paths,
                positions,
                metadata,
                args.resume,
            )
        else:
            set_stage(manifest, manifest_path, "render_defects", "skipped")
        yield "render_defects"

        common_crop_cfg = dict(config.get("postprocessing", {}).get("common_coverage_crop", {}))
        final_dir = context["run_dir"] / "final"
        if bool(common_crop_cfg.get("enabled", False)):
            crop_report = common_coverage_crop(
                stitching_dir=context["stitching_output"],
                output_dir=final_dir,
                safety_margin_px=int(common_crop_cfg.get("safety_margin_px", 1)),
                extra_crop=common_crop_cfg.get("extra_crop", {}),
            )
            set_stage(
                manifest,
                manifest_path,
                "common_coverage_crop",
                "completed",
                output_dir=str(final_dir),
                final_canvas=crop_report["final_canvas"],
            )
        else:
            set_stage(manifest, manifest_path, "common_coverage_crop", "skipped")

        cleanup = bool(config.get("storage", {}).get("cleanup_temporary_on_success", False))
        cleanup = cleanup or bool(args.cleanup_temporary)
        if cleanup and context["temporary_dir"].exists():
            reset_directory(context["temporary_dir"], context["run_dir"])
            context["temporary_dir"].rmdir()

        manifest["status"] = "completed"
        manifest["finished_at"] = now()
        manifest["outputs"] = {
            "preprocessing_output": str(context["preprocessing_output"]),
            "rectified_dir": str(context["rectified_dir"]),
            "segmentation_dir": str(context["segmentation_output"]),
            "matching_dir": str(context["matching_dir"]),
            "stitching_dir": str(context["stitching_output"]),
            "final_dir": str(final_dir) if bool(common_crop_cfg.get("enabled", False)) else None,
            "cylindrical_dir": str(context["run_dir"] / "cylindrical") if bool(cylinder_cfg.get("enabled", False)) else None,
        }
        write_json(manifest_path, manifest)
        print("\nWorkflow completed: {}".format(context["run_dir"]))
    except (GeneratorExit, KeyboardInterrupt):
        manifest["status"] = "interrupted"
        manifest["finished_at"] = now()
        write_json(manifest_path, manifest)
        raise
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["finished_at"] = now()
        manifest["error"] = str(exc)
        manifest["traceback"] = traceback.format_exc()
        write_json(manifest_path, manifest)
        raise
    yield "completed"


def execute(config_path: Path, config: Dict[str, Any], args: argparse.Namespace) -> None:
    for _ in iter_workflow(config_path, config, args):
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Workflow JSON configuration")
    parser.add_argument("--force", action="store_true", help="Replace an existing workflow run")
    parser.add_argument("--resume", action="store_true", help="Reuse valid stage outputs")
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Validate paths and dependencies without running stages",
    )
    parser.add_argument(
        "--cleanup-temporary",
        action="store_true",
        help="Remove runs/<run_name>/temporary after a successful run",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    require_file(config_path, "Workflow config")
    config = read_json(config_path)
    execute(config_path, config, args)


if __name__ == "__main__":
    try:
        main()
    except WorkflowError as exc:
        print("\nWorkflow error: {}".format(exc), file=sys.stderr)
        raise SystemExit(1)
