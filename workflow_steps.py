#!/usr/bin/env python3
"""Reusable input-transform, quality-control, and post-processing steps."""

from __future__ import annotations

import csv
import json
import math
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
CLASS_NAMES = {1: "erosion", 2: "crack", 3: "dirt", 4: "scar", 5: "wrinkle"}


def natural_key(path: Path) -> List[Any]:
    return [int(token) if token.isdigit() else token.lower() for token in re.split(r"(\d+)", path.name)]


def list_images(directory: Path) -> List[Path]:
    return sorted(
        [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS],
        key=natural_key,
    )


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _reset_output(directory: Path) -> None:
    if directory.exists():
        shutil.rmtree(str(directory))
    directory.mkdir(parents=True, exist_ok=True)


def center_crop_inputs(
    rectified_dir: Path,
    segmentation_dir: Optional[Path],
    output_dir: Path,
    width_fraction: float = 0.70,
    height_fraction: float = 0.70,
    width_outlier_ratio: float = 1.5,
) -> Dict[str, Any]:
    """Filter gross rectification outliers, then crop all image products identically."""
    if not 0.1 <= width_fraction <= 1.0 or not 0.1 <= height_fraction <= 1.0:
        raise ValueError("Center crop fractions must be in [0.1, 1.0]")
    candidates = []
    for path in list_images(rectified_dir):
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise RuntimeError("Cannot read rectified image: {}".format(path))
        candidates.append((path, int(image.shape[1])))
    if len(candidates) < 2:
        raise RuntimeError("At least two rectified images are required")
    median_width = float(np.median([width for _, width in candidates]))
    excluded = []
    rectified_paths = []
    for path, width in candidates:
        ratio = width / median_width if median_width > 0 else math.inf
        if width_outlier_ratio > 0 and not (1.0 / width_outlier_ratio <= ratio <= width_outlier_ratio):
            excluded.append({"frame_name": path.name, "width": width, "width_to_median": ratio})
        else:
            rectified_paths.append(path)
    if len(rectified_paths) < 2:
        raise RuntimeError("Fewer than two rectified images remain after width-outlier filtering")
    _reset_output(output_dir)
    rect_out = output_dir / "rectified"
    seg_out = output_dir / "segmentation"
    rect_out.mkdir()
    if segmentation_dir is not None:
        seg_out.mkdir()

    records = []
    for rect_path in rectified_paths:
        rect = cv2.imread(str(rect_path), cv2.IMREAD_UNCHANGED)
        if rect is None:
            raise RuntimeError("Cannot read rectified image: {}".format(rect_path))
        height, width = rect.shape[:2]
        crop_w = max(2, int(round(width * width_fraction)))
        crop_h = max(2, int(round(height * height_fraction)))
        left = (width - crop_w) // 2
        top = (height - crop_h) // 2
        right, bottom = left + crop_w, top + crop_h
        if not cv2.imwrite(str(rect_out / rect_path.name), rect[top:bottom, left:right]):
            raise RuntimeError("Cannot write cropped image: {}".format(rect_path.name))

        if segmentation_dir is not None:
            for kind, suffix in (("overlay", "_overlay.png"), ("mask", "_mask.png")):
                source = segmentation_dir / (rect_path.stem + suffix)
                target = seg_out / source.name
                image = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
                if image is None:
                    raise RuntimeError("Missing segmentation product: {}".format(source))
                if image.shape[:2] != (height, width):
                    raise RuntimeError("Segmentation shape mismatch: {}".format(source))
                if not cv2.imwrite(str(target), image[top:bottom, left:right]):
                    raise RuntimeError("Cannot write cropped segmentation: {}".format(target))

        records.append({
            "frame_name": rect_path.name,
            "source_size": [width, height],
            "crop_box_left_top_right_bottom": [left, top, right, bottom],
            "crop_size": [crop_w, crop_h],
        })

    report = {
        "source_rectified_dir": str(rectified_dir),
        "source_segmentation_dir": str(segmentation_dir) if segmentation_dir else None,
        "rectified_dir": str(rect_out),
        "segmentation_dir": str(seg_out) if segmentation_dir else None,
        "width_fraction": width_fraction,
        "height_fraction": height_fraction,
        "median_source_width": median_width,
        "width_outlier_ratio": width_outlier_ratio,
        "source_frame_count": len(candidates),
        "frame_count": len(records),
        "excluded_frames": excluded,
        "frames": records,
    }
    write_json(output_dir / "crop_manifest.json", report)
    return report


def evaluate_stitching_quality(
    stitching_dir: Path,
    metadata: Mapping[str, Any],
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    """Turn hidden fallbacks and weak matches into an explicit quality report."""
    pair_path = stitching_dir / "pair_shifts.csv"
    with pair_path.open(encoding="utf-8-sig", newline="") as handle:
        pairs = list(csv.DictReader(handle))
    min_matches = int(config.get("min_superglue_matches", 6))
    min_inliers = int(config.get("min_cluster_inliers", 4))
    warning_matches = int(config.get("warning_superglue_matches", 12))
    fail_on_fallback = bool(config.get("fail_on_fallback", True))
    fail_on_smoothing = bool(config.get("fail_on_smoothing", True))
    errors: List[str] = []
    warnings: List[str] = []
    records = []

    for pair in pairs:
        matches = int(float(pair.get("superglue_matches", 0)))
        inliers = int(float(pair.get("cluster_inliers", 0)))
        status = pair.get("status", "")
        fallback = "fallback" in status
        smoothed = "smoothed" in status
        pair_name = "{} -> {}".format(pair.get("frame0"), pair.get("frame1"))
        if matches < min_matches:
            errors.append("{}: only {} retained matches (minimum {})".format(pair_name, matches, min_matches))
        elif matches < warning_matches:
            warnings.append("{}: {} retained matches; inspect the match image".format(pair_name, matches))
        if inliers < min_inliers:
            errors.append("{}: only {} translation inliers (minimum {})".format(pair_name, inliers, min_inliers))
        if fallback:
            message = "{}: fallback displacement was used".format(pair_name)
            (errors if fail_on_fallback else warnings).append(message)
        if smoothed:
            message = "{}: displacement was replaced by local smoothing".format(pair_name)
            (errors if fail_on_smoothing else warnings).append(message)
        records.append({
            "pair": pair_name,
            "superglue_matches": matches,
            "cluster_inliers": inliers,
            "fallback": fallback,
            "smoothed": smoothed,
            "status": status,
        })

    if not pairs:
        errors.append("No adjacent-pair diagnostics were generated")
    report = {
        "status": "failed" if errors else ("warning" if warnings else "passed"),
        "pair_count": len(pairs),
        "fallback_count": int(metadata.get("fallback_count", 0)),
        "smoothed_count": int(metadata.get("smoothed_count", 0)),
        "thresholds": {
            "min_superglue_matches": min_matches,
            "min_cluster_inliers": min_inliers,
            "warning_superglue_matches": warning_matches,
            "fail_on_fallback": fail_on_fallback,
            "fail_on_smoothing": fail_on_smoothing,
        },
        "errors": errors,
        "warnings": warnings,
        "pairs": records,
    }
    write_json(stitching_dir / "quality_report.json", report)
    return report


def _font(size: int) -> ImageFont.ImageFont:
    candidates = ("arial.ttf", "C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _save_edge_comparison(before_path: Path, after_path: Path, output_path: Path) -> None:
    display_h, margin, gap = 850, 30, 60
    images = []
    for label, path in (("Before crop", before_path), ("After crop", after_path)):
        image = Image.open(path).convert("RGB")
        width = max(1, round(image.width * display_h / image.height))
        images.append((label, image.resize((width, display_h), Image.Resampling.LANCZOS)))
    canvas_w = margin * 2 + sum(im.width for _, im in images) + gap
    canvas = Image.new("RGB", (canvas_w, 960), "white")
    draw = ImageDraw.Draw(canvas)
    x = margin
    for label, image in images:
        draw.text((x, 25), label, fill=(25, 32, 42), font=_font(23))
        canvas.paste(image, (x, 85))
        x += image.width + gap
    canvas.save(output_path)


def common_coverage_crop(
    stitching_dir: Path,
    output_dir: Path,
    safety_margin_px: int = 1,
    extra_crop: Optional[Mapping[str, int]] = None,
) -> Dict[str, Any]:
    """Crop every mosaic product to the rectangle covered on every image row."""
    _reset_output(output_dir)
    texture_rgba_path = stitching_dir / "texture_mosaic_rgba.png"
    texture_rgba = np.asarray(Image.open(texture_rgba_path).convert("RGBA"))
    covered = texture_rgba[:, :, 3] > 0
    rows = np.where(covered.any(axis=1))[0]
    if not len(rows):
        raise RuntimeError("Cannot crop an empty mosaic")
    # Find the maximum-area all-covered rectangle. Per-row extrema are not
    # sufficient when reverse motion creates holes or separated strips, and
    # isolated one-pixel rows must not erase an otherwise useful mosaic.
    width = covered.shape[1]
    heights = np.zeros(width, dtype=np.int32)
    best_area = 0
    left, top, right, bottom = 0, 0, 0, 0
    for y in range(covered.shape[0]):
        heights = np.where(covered[y], heights + 1, 0)
        stack: List[int] = []
        for x in range(width + 1):
            current = int(heights[x]) if x < width else 0
            while stack and int(heights[stack[-1]]) >= current:
                height = int(heights[stack.pop()])
                start = stack[-1] + 1 if stack else 0
                area = height * (x - start)
                if height > 0 and area > best_area:
                    best_area = area
                    left, right = start, x
                    top, bottom = y - height + 1, y + 1
            stack.append(x)
    if best_area <= 0:
        raise RuntimeError("No fully covered rectangle exists in the mosaic")
    margin = max(0, int(safety_margin_px))
    left, right = left + margin, right - margin
    top, bottom = top + margin, bottom - margin
    extra = dict(extra_crop or {})
    left += max(0, int(extra.get("left", 0)))
    right -= max(0, int(extra.get("right", 0)))
    top += max(0, int(extra.get("top", 0)))
    bottom -= max(0, int(extra.get("bottom", 0)))
    if right <= left or bottom <= top:
        raise RuntimeError("Invalid common-coverage crop: {}".format((left, top, right, bottom)))
    if not covered[top:bottom, left:right].all():
        raise RuntimeError("Common-coverage crop still contains uncovered pixels")

    product_names = [
        "texture_mosaic_rgba.png", "texture_mosaic_white_bg.png",
        "defect_overlay_mosaic_rgba.png", "defect_overlay_mosaic_white_bg.png",
        "defect_mask_mosaic.png", "defect_mask_mosaic_color.png", "defect_coverage.png",
    ]
    for filename in product_names:
        source = stitching_dir / filename
        if source.is_file():
            with Image.open(source) as image:
                image.crop((left, top, right, bottom)).save(output_dir / filename)
    for filename in ("pair_shifts.csv", "pair_match_preview.png", "quality_report.json"):
        source = stitching_dir / filename
        if source.is_file():
            shutil.copy2(str(source), str(output_dir / filename))

    mask_path = output_dir / "defect_mask_mosaic.png"
    statistics = None
    if mask_path.is_file():
        mask = np.asarray(Image.open(mask_path))
        valid = covered[top:bottom, left:right]
        covered_pixels = int(valid.sum())
        classes = {}
        for class_id in range(6):
            pixels = int(np.count_nonzero((mask == class_id) & valid))
            classes[str(class_id)] = {
                "pixels": pixels,
                "fraction_of_covered_area": pixels / covered_pixels if covered_pixels else 0.0,
            }
        statistics = {"covered_pixels": covered_pixels, "canvas_pixels": int(mask.size), "classes": classes}
        write_json(output_dir / "defect_statistics.json", statistics)
        with (output_dir / "defect_statistics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["class_id", "class_name", "pixels", "fraction_of_covered_area_percent"])
            for class_id, name in CLASS_NAMES.items():
                item = classes[str(class_id)]
                writer.writerow([class_id, name, item["pixels"], "{:.6f}".format(item["fraction_of_covered_area"] * 100)])

    report = {
        "method": "largest horizontal rectangle whose every row is fully covered, with safety and configured extra crop",
        "source_canvas": [int(texture_rgba.shape[1]), int(texture_rgba.shape[0])],
        "crop_box_left_top_right_bottom": [left, top, right, bottom],
        "final_canvas": [right - left, bottom - top],
        "all_output_pixels_covered": True,
        "extra_crop": {key: max(0, int(extra.get(key, 0))) for key in ("left", "right", "top", "bottom")},
        "defect_statistics": statistics,
    }
    write_json(output_dir / "crop_report.json", report)
    if (output_dir / "texture_mosaic_white_bg.png").is_file():
        _save_edge_comparison(
            stitching_dir / "texture_mosaic_white_bg.png",
            output_dir / "texture_mosaic_white_bg.png",
            output_dir / "edge_alignment_comparison.png",
        )
    return report


def cylindrical_unwrap(
    frames_dir: Path,
    sheath_masks_dir: Path,
    reference_rectified_dir: Path,
    output_dir: Path,
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    """Empirical pinhole + circular-cylinder arc unwrap; no optical calibration claim."""
    distortion_dir = Path(__file__).resolve().parent / "1_auto_preprocessing/src/auto_preprocessing/distortion"
    if str(distortion_dir) not in sys.path:
        sys.path.insert(0, str(distortion_dir))
    from distortion_simplified_ba import fill_small_holes, interp_missing_1d, largest_cc, median_filter_1d, per_row_minmax

    focal_mm = float(config.get("focal_length_mm", 2.8))
    sensor_width_mm = float(config.get("sensor_width_mm", 4.8))
    diameter_mm = float(config.get("cable_diameter_mm", 70.0))
    radius_mm = diameter_mm / 2.0
    if focal_mm <= 0 or sensor_width_mm <= 0 or diameter_mm <= 0:
        raise ValueError("Camera and cable dimensions must be positive")
    frame_paths = list_images(frames_dir)
    references = [cv2.imread(str(p), cv2.IMREAD_UNCHANGED) for p in list_images(reference_rectified_dir)]
    references = [im for im in references if im is not None]
    if len(frame_paths) < 2 or not references:
        raise RuntimeError("Cylindrical unwrap needs source frames and reference rectified images")
    _reset_output(output_dir)
    rect_dir = output_dir / "rectified"
    rect_dir.mkdir()
    output_width = int(config.get("output_width", 0)) or int(round(np.median([im.shape[1] for im in references])))
    processed_width = cv2.imread(str(frame_paths[0]), cv2.IMREAD_GRAYSCALE).shape[1]
    fx = focal_mm / sensor_width_mm * processed_width
    cx = float(config.get("principal_point_x", (processed_width - 1) / 2.0))
    smooth_window = int(config.get("boundary_smooth_window", 9))
    geometries = []
    raw_images = []

    for frame_path in frame_paths:
        raw = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        mask_path = sheath_masks_dir / (frame_path.stem + "_between.png")
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if raw is None or mask is None:
            raise RuntimeError("Missing frame or sheath mask: {}".format(mask_path))
        mask = fill_small_holes(largest_cc((mask > 0).astype(np.uint8)), k=5)
        left, right, rows = per_row_minmax(mask)
        if len(rows) < raw.shape[0] * 0.5:
            raise RuntimeError("Sheath mask covers too few rows: {}".format(mask_path))
        left = median_filter_1d(interp_missing_1d(left), smooth_window)
        right = median_filter_1d(interp_missing_1d(right), smooth_window)
        beta_l = np.arctan((left.astype(np.float64) - cx) / fx)
        beta_r = np.arctan((right.astype(np.float64) - cx) / fx)
        alpha = np.maximum((beta_r - beta_l) / 2.0, 1e-4)
        beta0 = (beta_r + beta_l) / 2.0
        distance = radius_mm / np.sin(alpha)
        geometries.append((beta0, alpha, distance))
        raw_images.append(raw)

    all_alpha = np.concatenate([g[1] for g in geometries])
    percentile = float(config.get("common_angle_percentile", 2.5))
    safety = float(config.get("angle_safety_fraction", 0.98))
    theta_limit = float(np.percentile(all_alpha, percentile) * safety)
    if theta_limit <= 0:
        raise RuntimeError("Invalid common cylindrical viewing angle")
    theta = np.linspace(-theta_limit, theta_limit, output_width, dtype=np.float32)
    records = []

    for frame_path, raw, (beta0, alpha, distance) in zip(frame_paths, raw_images, geometries):
        mapx = np.zeros((raw.shape[0], output_width), np.float32)
        mapy = np.repeat(np.arange(raw.shape[0], dtype=np.float32)[:, None], output_width, axis=1)
        for y in range(raw.shape[0]):
            local_limit = min(theta_limit, float(alpha[y]) * 0.995)
            local_theta = theta * (local_limit / theta_limit)
            radial = distance[y] - radius_mm * np.cos(local_theta)
            x = radial * np.sin(beta0[y]) + radius_mm * np.sin(local_theta) * np.cos(beta0[y])
            z = radial * np.cos(beta0[y]) - radius_mm * np.sin(local_theta) * np.sin(beta0[y])
            z = np.maximum(z, 1e-6)
            mapx[y] = cx + fx * x / z
        rectified = cv2.remap(raw, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        target = rect_dir / (frame_path.stem + "_rect_subject.png")
        if not cv2.imwrite(str(target), rectified):
            raise RuntimeError("Cannot write cylindrical image: {}".format(target))
        records.append({
            "frame": frame_path.name,
            "output_width": output_width,
            "output_height": int(raw.shape[0]),
            "median_axis_to_camera_distance_mm_estimated": float(np.median(distance)),
            "median_front_surface_distance_mm_estimated": float(np.median(distance - radius_mm)),
        })

    report = {
        "model": "empirical pinhole camera plus circular-cylinder arc unwrap",
        "optical_distortion_coefficients": "not calibrated; no radial/tangential optical correction applied",
        "focal_length_mm_nominal": focal_mm,
        "sensor_width_mm_assumed": sensor_width_mm,
        "cable_diameter_mm": diameter_mm,
        "processed_image_width": processed_width,
        "fx_pixels_at_processed_resolution": fx,
        "cx_pixels_at_processed_resolution": cx,
        "common_half_angle_deg": float(np.degrees(theta_limit)),
        "common_visible_arc_width_mm_estimated": float(2 * theta_limit * radius_mm),
        "transverse_arc_mm_per_pixel_estimated": float(2 * theta_limit * radius_mm / output_width),
        "output_size_per_frame": [output_width, int(raw_images[0].shape[0])],
        "note": "Model estimates only. Vertical scale and optical distortion are not metrically calibrated.",
        "rectified_dir": str(rect_dir),
        "frames": records,
    }
    write_json(output_dir / "model_parameters.json", report)
    return report
