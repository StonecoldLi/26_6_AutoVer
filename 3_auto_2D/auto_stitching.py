#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Automatic 2D stitching based on the repository SuperGlue pipeline.

The feature-matching stage is delegated to ``match_pairs_ransac_crop.py``.
That script runs SuperPoint + SuperGlue, limits matching to configured regions,
applies RANSAC, and writes auditable NPZ, CSV, and visualization artifacts.

This module reads the final ``*_pairs_kept.csv`` files, restores points from
the resized matching coordinates to original-image coordinates, estimates one
translation for each adjacent pair, and places frames into a shared 2D canvas.
Later frames overwrite earlier frames by default, which keeps original pixels
sharp instead of averaging all overlapping images.
"""

import argparse
import csv
import json
import math
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
WORKSPACE_ROOT = Path(__file__).resolve().parent


@dataclass
class PairShift:
    pair_index: int
    frame0: str
    frame1: str
    source_csv: str
    ransac_model: str
    superglue_matches: int
    motion_matches: int
    cluster_inliers: int
    raw_dx: float
    raw_dy: float
    used_dx: float
    used_dy: float
    status: str


def natural_key(text: str) -> List[object]:
    """Sort frame_2 before frame_10."""
    return [
        int(token) if token.isdigit() else token.lower()
        for token in re.split(r"(\d+)", text)
    ]


def list_images_sorted(folder: Path) -> List[Path]:
    folder = Path(folder)
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError("Image directory does not exist: %s" % folder)
    paths = [
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    paths.sort(key=lambda path: natural_key(path.name))
    if len(paths) < 2:
        raise ValueError("Need at least two images in %s" % folder)
    return paths


def generate_pairs_file(image_paths: Sequence[Path], output_path: Path) -> Path:
    """Write adjacent image names in the format expected by match_pairs scripts."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="\n") as handle:
        for path0, path1 in zip(image_paths[:-1], image_paths[1:]):
            handle.write("%s %s\n" % (path0.name, path1.name))
    return output_path


def artifact_prefix(path0: Path, path1: Path) -> str:
    return "%s_%s" % (Path(path0).stem, Path(path1).stem)


def artifact_paths(match_dir: Path, path0: Path, path1: Path) -> Dict[str, Path]:
    prefix = artifact_prefix(path0, path1)
    match_dir = Path(match_dir)
    return {
        "npz": match_dir / ("%s_matches.npz" % prefix),
        "viz": match_dir / ("%s_matches.png" % prefix),
        "csv_all": match_dir / ("%s_pairs_all.csv" % prefix),
        "csv_kept": match_dir / ("%s_pairs_kept.csv" % prefix),
    }


def validate_match_artifacts(
    image_paths: Sequence[Path],
    match_dir: Path,
) -> None:
    missing = []
    for path0, path1 in zip(image_paths[:-1], image_paths[1:]):
        csv_path = artifact_paths(match_dir, path0, path1)["csv_kept"]
        if not csv_path.exists():
            missing.append(csv_path.name)
    if missing:
        preview = ", ".join(missing[:3])
        raise FileNotFoundError(
            "Missing %d SuperGlue artifact CSV files in %s, including: %s. "
            "Run with --run-superglue or generate artifacts with "
            "match_pairs_ransac_crop.py first."
            % (len(missing), Path(match_dir), preview)
        )


def run_superglue_matching(
    repository_root: Path,
    input_dir: Path,
    pairs_file: Path,
    output_dir: Path,
    max_length: Optional[int] = None,
    resize_width: int = 640,
    resize_height: int = 480,
    superglue: str = "outdoor",
    max_keypoints: int = 2000,
    nms_radius: int = 6,
    keypoint_threshold: float = 0.005,
    match_threshold: float = 0.2,
    same_side_only: bool = False,
    ransac_type: str = "auto",
    ransac_thresh: float = 1.0,
    ransac_min_inliers: int = 8,
    roi_x_min: float = 0.25,
    roi_x_max: float = 0.75,
    roi_y0_min: float = 0.10,
    roi_y0_max: float = 0.40,
    roi_y1_min: float = 0.60,
    roi_y1_max: float = 0.90,
    viz: bool = True,
    cache: bool = True,
    force_cpu: bool = False,
) -> None:
    """Run SuperPoint + SuperGlue; non-positive resize keeps original image sizes."""
    repository_root = Path(repository_root).resolve()
    script = repository_root / "match_pairs_ransac_crop.py"
    if not script.exists():
        raise FileNotFoundError("Cannot find repository matcher: %s" % script)

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    keep_original_size = int(resize_width) <= 0 or int(resize_height) <= 0
    resize_args = ["--resize", "-1"] if keep_original_size else [
        "--resize", str(int(resize_width)), str(int(resize_height)), "--resize_float",
    ]
    command = [
        sys.executable,
        str(script),
        "--input_dir", str(Path(input_dir).resolve()),
        "--input_pairs", str(Path(pairs_file).resolve()),
        "--output_dir", str(output_dir),
        *resize_args,
        "--superglue", str(superglue),
        "--max_keypoints", str(int(max_keypoints)),
        "--nms_radius", str(int(nms_radius)),
        "--keypoint_threshold", str(float(keypoint_threshold)),
        "--match_threshold", str(float(match_threshold)),
        "--pre_crop",
        "--roi_x_min", str(float(roi_x_min)),
        "--roi_x_max", str(float(roi_x_max)),
        "--roi_y0_min", str(float(roi_y0_min)),
        "--roi_y0_max", str(float(roi_y0_max)),
        "--roi_y1_min", str(float(roi_y1_min)),
        "--roi_y1_max", str(float(roi_y1_max)),
        "--ransac",
        "--ransac_type", str(ransac_type),
        "--ransac_thresh", str(float(ransac_thresh)),
        "--ransac_min_inliers", str(int(ransac_min_inliers)),
    ]
    if same_side_only:
        command.append("--same_side_only")
    if max_length is not None and int(max_length) > 0:
        command.extend(["--max_length", str(int(max_length))])
    if viz:
        command.append("--viz")
    if cache:
        command.append("--cache")
    if force_cpu:
        command.append("--force_cpu")

    print("Running repository SuperGlue matcher:")
    print(" ".join(command))
    subprocess.run(command, cwd=str(repository_root), check=True)


def read_bgr_and_mask(
    path: Path,
    alpha_threshold: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Read BGR image and preserve RGBA alpha as a validity mask."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError("Cannot read image: %s" % path)

    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        mask = np.full(image.shape, 255, dtype=np.uint8)
    elif image.shape[2] == 4:
        bgr = image[..., :3]
        mask = np.where(image[..., 3] >= alpha_threshold, 255, 0).astype(np.uint8)
    elif image.shape[2] == 3:
        bgr = image
        mask = np.full(image.shape[:2], 255, dtype=np.uint8)
    else:
        raise ValueError("Unsupported image shape %s for %s" % (image.shape, path))
    return bgr, mask


def crop_center_strip(
    image: np.ndarray,
    mask: np.ndarray,
    half_width: Optional[int],
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Return a centered vertical strip and its source x offset."""
    _, width = image.shape[:2]
    if half_width is None or half_width <= 0 or 2 * half_width + 1 >= width:
        return image, mask, 0
    strip_width = min(width, 2 * int(half_width) + 1)
    left = max(0, (width - strip_width) // 2)
    right = left + strip_width
    return image[:, left:right], mask[:, left:right], left


def _read_pairs_csv(csv_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = []
    with open(csv_path, "r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            try:
                rows.append([
                    float(row["x0"]),
                    float(row["y0"]),
                    float(row["x1"]),
                    float(row["y1"]),
                    float(row.get("confidence", 0.0)),
                ])
            except (KeyError, TypeError, ValueError):
                continue
    if not rows:
        empty = np.zeros((0, 2), dtype=np.float64)
        return empty, empty.copy(), np.zeros(0, dtype=np.float64)
    data = np.asarray(rows, dtype=np.float64)
    return data[:, :2], data[:, 2:4], data[:, 4]


def _read_ransac_model(npz_path: Path) -> str:
    if not npz_path.exists():
        return "unknown"
    with np.load(str(npz_path), allow_pickle=True) as data:
        if "ransac_model_type" not in data.files:
            return "unknown"
        return str(np.asarray(data["ransac_model_type"]).item())


def _restore_original_points(
    points0_resized: np.ndarray,
    points1_resized: np.ndarray,
    path0: Path,
    path1: Path,
    resized_width: int,
    resized_height: int,
) -> Tuple[np.ndarray, np.ndarray]:
    points0 = points0_resized.astype(np.float64).copy()
    points1 = points1_resized.astype(np.float64).copy()
    if int(resized_width) <= 0 or int(resized_height) <= 0:
        return points0, points1
    bgr0, _ = read_bgr_and_mask(path0)
    bgr1, _ = read_bgr_and_mask(path1)
    height0, width0 = bgr0.shape[:2]
    height1, width1 = bgr1.shape[:2]
    points0[:, 0] *= float(width0) / float(resized_width)
    points0[:, 1] *= float(height0) / float(resized_height)
    points1[:, 0] *= float(width1) / float(resized_width)
    points1[:, 1] *= float(height1) / float(resized_height)
    return points0, points1


def _motion_mask(
    deltas: np.ndarray,
    max_abs_dx: float,
    min_abs_dy: float,
    max_abs_dy: float,
    y_direction: str,
) -> np.ndarray:
    keep = (
        (np.abs(deltas[:, 0]) <= float(max_abs_dx))
        & (np.abs(deltas[:, 1]) >= float(min_abs_dy))
        & (np.abs(deltas[:, 1]) <= float(max_abs_dy))
    )
    if y_direction == "positive":
        keep &= deltas[:, 1] >= 0
    elif y_direction == "negative":
        keep &= deltas[:, 1] <= 0
    elif y_direction != "either":
        raise ValueError("y_direction must be positive, negative, or either")
    return keep


def _dominant_translation_cluster(
    deltas: np.ndarray,
    bin_size: float,
    tolerance: float,
) -> Tuple[np.ndarray, float, float]:
    """Select the densest dx/dy grid cell, then expand around its median."""
    if len(deltas) == 0:
        return np.zeros(0, dtype=bool), math.nan, math.nan
    bins = np.floor(deltas / float(bin_size)).astype(np.int32)
    unique_bins, counts = np.unique(bins, axis=0, return_counts=True)
    best_bin = unique_bins[int(np.argmax(counts))]
    coarse = np.all(bins == best_bin, axis=1)
    seed = np.median(deltas[coarse], axis=0)
    keep = (
        (np.abs(deltas[:, 0] - seed[0]) <= float(tolerance))
        & (np.abs(deltas[:, 1] - seed[1]) <= float(tolerance))
    )
    if not np.any(keep):
        keep = coarse
    dx, dy = np.median(deltas[keep], axis=0)
    return keep, float(dx), float(dy)


def match_pair_translation_from_artifacts(
    path0: Path,
    path1: Path,
    match_dir: Path,
    pair_index: int = 0,
    resized_width: int = 640,
    resized_height: int = 480,
    xdiff_threshold_resized: float = 10.0,
    max_abs_dx: float = 35.0,
    min_abs_dy: float = 100.0,
    max_abs_dy: float = 800.0,
    y_direction: str = "positive",
    cluster_bin_size: float = 4.0,
    cluster_tolerance: float = 8.0,
    min_inliers: int = 2,
) -> PairShift:
    """Estimate original-image translation from RANSAC-kept SuperGlue matches."""
    artifacts = artifact_paths(match_dir, path0, path1)
    points0_resized, points1_resized, _ = _read_pairs_csv(artifacts["csv_kept"])
    superglue_matches = len(points0_resized)
    ransac_model = _read_ransac_model(artifacts["npz"])

    resized_dx = points1_resized[:, 0] - points0_resized[:, 0]
    axis_mask = np.abs(resized_dx) <= float(xdiff_threshold_resized)
    points0, points1 = _restore_original_points(
        points0_resized[axis_mask],
        points1_resized[axis_mask],
        path0,
        path1,
        resized_width=resized_width,
        resized_height=resized_height,
    )
    deltas = points1 - points0
    direction_used = y_direction
    if y_direction == "auto":
        motion_mask = (
            (np.abs(deltas[:, 0]) <= float(max_abs_dx))
            & (np.abs(deltas[:, 1]) >= float(min_abs_dy))
            & (np.abs(deltas[:, 1]) <= float(max_abs_dy))
        ) if len(deltas) else np.zeros(0, dtype=bool)
        constrained_deltas = deltas[motion_mask]
        candidates = []
        for direction, sign_mask in (
            ("positive", constrained_deltas[:, 1] >= 0),
            ("negative", constrained_deltas[:, 1] < 0),
        ):
            candidate_deltas = constrained_deltas[sign_mask]
            candidate_cluster, candidate_dx, candidate_dy = _dominant_translation_cluster(
                candidate_deltas,
                bin_size=cluster_bin_size,
                tolerance=cluster_tolerance,
            )
            candidates.append((int(candidate_cluster.sum()), direction, candidate_cluster, candidate_dx, candidate_dy))
        _, direction_used, cluster_mask, dx, dy = max(candidates, key=lambda item: item[0])
    else:
        motion_mask = _motion_mask(
            deltas,
            max_abs_dx=max_abs_dx,
            min_abs_dy=min_abs_dy,
            max_abs_dy=max_abs_dy,
            y_direction=y_direction,
        ) if len(deltas) else np.zeros(0, dtype=bool)
        constrained_deltas = deltas[motion_mask]
        cluster_mask, dx, dy = _dominant_translation_cluster(
            constrained_deltas,
            bin_size=cluster_bin_size,
            tolerance=cluster_tolerance,
        )
    valid = int(cluster_mask.sum()) >= int(min_inliers)
    if not valid:
        dx = math.nan
        dy = math.nan
    status = "superglue_ransac_%s|y_%s" % (ransac_model.lower(), direction_used)
    if not valid:
        status += "|insufficient_translation_cluster"

    return PairShift(
        pair_index=int(pair_index),
        frame0=Path(path0).name,
        frame1=Path(path1).name,
        source_csv=str(artifacts["csv_kept"]),
        ransac_model=ransac_model,
        superglue_matches=int(superglue_matches),
        motion_matches=int(len(constrained_deltas)),
        cluster_inliers=int(cluster_mask.sum()),
        raw_dx=float(dx),
        raw_dy=float(dy),
        used_dx=float(dx),
        used_dy=float(dy),
        status=status,
    )


def _replace_invalid_with_previous(
    records: List[PairShift],
    default_dx: float,
    default_dy: float,
) -> None:
    last_dx = float(default_dx)
    last_dy = float(default_dy)
    for record in records:
        if np.isfinite(record.raw_dx) and np.isfinite(record.raw_dy):
            record.used_dx = float(record.raw_dx)
            record.used_dy = float(record.raw_dy)
            last_dx = record.used_dx
            last_dy = record.used_dy
        else:
            record.used_dx = last_dx
            record.used_dy = last_dy
            record.status += "|fallback_previous"


def _smooth_large_outliers(
    records: List[PairShift],
    radius: int,
    max_dx_deviation: float,
    max_dy_deviation: float,
) -> None:
    """Replace isolated shifts that disagree strongly with nearby values."""
    if radius <= 0 or not records:
        return
    dx_values = np.asarray([record.used_dx for record in records], dtype=np.float64)
    dy_values = np.asarray([record.used_dy for record in records], dtype=np.float64)
    new_dx = dx_values.copy()
    new_dy = dy_values.copy()

    for index, record in enumerate(records):
        left = max(0, index - radius)
        right = min(len(records), index + radius + 1)
        median_dx = float(np.median(dx_values[left:right]))
        median_dy = float(np.median(dy_values[left:right]))
        if (
            abs(record.used_dx - median_dx) > float(max_dx_deviation)
            or abs(record.used_dy - median_dy) > float(max_dy_deviation)
        ):
            new_dx[index] = median_dx
            new_dy[index] = median_dy
            record.status += "|smoothed_local_outlier"

    for index, record in enumerate(records):
        record.used_dx = float(new_dx[index])
        record.used_dy = float(new_dy[index])


def estimate_sequence_translations(
    image_paths: Sequence[Path],
    match_dir: Path,
    default_dx: float = 0.0,
    default_dy: float = 540.0,
    smooth_radius: int = 4,
    max_dx_deviation: float = 15.0,
    max_dy_deviation: float = 80.0,
    **match_kwargs,
) -> List[PairShift]:
    records = []
    for index in range(len(image_paths) - 1):
        records.append(match_pair_translation_from_artifacts(
            image_paths[index],
            image_paths[index + 1],
            match_dir=match_dir,
            pair_index=index,
            **match_kwargs,
        ))
    _replace_invalid_with_previous(
        records,
        default_dx=default_dx,
        default_dy=default_dy,
    )
    _smooth_large_outliers(
        records,
        radius=int(smooth_radius),
        max_dx_deviation=float(max_dx_deviation),
        max_dy_deviation=float(max_dy_deviation),
    )
    return records


def cumulative_positions(
    records: Sequence[PairShift],
    accumulate_dx: bool = True,
) -> List[Tuple[float, float]]:
    """Accumulate image placements in one shared 2D coordinate system."""
    positions = [(0.0, 0.0)]
    for record in records:
        x, y = positions[-1]
        next_x = x - float(record.used_dx) if accumulate_dx else x
        positions.append((next_x, y - float(record.used_dy)))
    return positions


def _soft_weight(mask: np.ndarray, feather_px: int) -> np.ndarray:
    valid = (mask > 0).astype(np.uint8)
    if feather_px <= 0:
        return valid.astype(np.float32)
    padded = cv2.copyMakeBorder(valid, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
    return np.clip(distance / float(feather_px), 0.0, 1.0).astype(np.float32)


def compose_mosaic(
    image_paths: Sequence[Path],
    positions: Sequence[Tuple[float, float]],
    center_half_width: Optional[int] = None,
    feather_px: int = 0,
    blend_mode: str = "overlay",
    alpha_threshold: int = 1,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Place frames into one canvas using sharp overlay or weighted average."""
    if len(image_paths) != len(positions):
        raise ValueError("image_paths and positions must have the same length")
    if blend_mode not in {"overlay", "average"}:
        raise ValueError("blend_mode must be overlay or average")

    placements = []
    min_x = math.inf
    min_y = math.inf
    max_x = -math.inf
    max_y = -math.inf
    for path, (x, y) in zip(image_paths, positions):
        bgr, mask = read_bgr_and_mask(path, alpha_threshold=alpha_threshold)
        strip, strip_mask, _ = crop_center_strip(bgr, mask, center_half_width)
        x_int = int(round(x))
        y_int = int(round(y))
        placements.append((Path(path), x_int, y_int))
        min_x = min(min_x, x_int)
        min_y = min(min_y, y_int)
        max_x = max(max_x, x_int + strip.shape[1])
        max_y = max(max_y, y_int + strip.shape[0])

    min_x = int(min_x)
    min_y = int(min_y)
    max_x = int(max_x)
    max_y = int(max_y)
    canvas_width = max_x - min_x
    canvas_height = max_y - min_y
    if canvas_width <= 0 or canvas_height <= 0:
        raise ValueError("Computed mosaic canvas is empty")

    if blend_mode == "average":
        color_sum = np.zeros((canvas_height, canvas_width, 3), dtype=np.float32)
        weight_sum = np.zeros((canvas_height, canvas_width), dtype=np.float32)
        coverage = np.zeros((canvas_height, canvas_width), dtype=np.uint8)
        for path, x, y in placements:
            bgr, mask = read_bgr_and_mask(path, alpha_threshold=alpha_threshold)
            strip, strip_mask, _ = crop_center_strip(bgr, mask, center_half_width)
            x0 = x - min_x
            y0 = y - min_y
            x1 = x0 + strip.shape[1]
            y1 = y0 + strip.shape[0]
            weight = _soft_weight(strip_mask, int(feather_px))
            color_sum[y0:y1, x0:x1] += strip.astype(np.float32) * weight[..., None]
            weight_sum[y0:y1, x0:x1] += weight
            coverage[y0:y1, x0:x1] = np.maximum(coverage[y0:y1, x0:x1], strip_mask)

        bgr = np.zeros_like(color_sum, dtype=np.uint8)
        nonzero = weight_sum > 1e-6
        bgr[nonzero] = np.clip(
            color_sum[nonzero] / weight_sum[nonzero, None],
            0,
            255,
        ).astype(np.uint8)
        alpha = np.where(nonzero, coverage, 0).astype(np.uint8)
    else:
        color = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
        coverage = np.zeros((canvas_height, canvas_width), dtype=bool)
        for path, x, y in placements:
            bgr, mask = read_bgr_and_mask(path, alpha_threshold=alpha_threshold)
            strip, strip_mask, _ = crop_center_strip(bgr, mask, center_half_width)
            x0 = x - min_x
            y0 = y - min_y
            x1 = x0 + strip.shape[1]
            y1 = y0 + strip.shape[0]
            source = strip
            incoming = strip_mask > 0
            region = color[y0:y1, x0:x1]
            existing = coverage[y0:y1, x0:x1]
            new_only = incoming & ~existing
            overlap = incoming & existing
            region[new_only] = source[new_only]
            if int(feather_px) <= 0:
                region[overlap] = source[overlap]
            else:
                weight = _soft_weight(strip_mask, int(feather_px))
                incoming_weight = weight[overlap, None]
                blended = (
                    region[overlap].astype(np.float32) * (1.0 - incoming_weight)
                    + source[overlap].astype(np.float32) * incoming_weight
                )
                region[overlap] = np.clip(blended, 0, 255).astype(np.uint8)
            existing |= incoming

        bgr = color
        alpha = np.where(coverage, 255, 0).astype(np.uint8)

    return np.dstack([bgr, alpha]), {
        "canvas_width": int(canvas_width),
        "canvas_height": int(canvas_height),
        "min_x": int(min_x),
        "min_y": int(min_y),
        "max_x": int(max_x),
        "max_y": int(max_y),
        "center_half_width": None if center_half_width is None else int(center_half_width),
        "feather_px": int(feather_px),
        "blend_mode": blend_mode,
    }


def rgba_on_white(bgra: np.ndarray) -> np.ndarray:
    alpha = bgra[..., 3:4].astype(np.float32) / 255.0
    return np.clip(
        bgra[..., :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha),
        0,
        255,
    ).astype(np.uint8)


def write_pair_diagnostics(records: Sequence[PairShift], output_csv: Path) -> None:
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(PairShift.__dataclass_fields__.keys())
    with open(output_csv, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))


def draw_pair_artifact_preview(
    path0: Path,
    path1: Path,
    match_dir: Path,
    output_path: Path,
    resized_width: int = 640,
    resized_height: int = 480,
) -> Path:
    """Copy repository visualization, or draw a compact fallback visualization."""
    artifacts = artifact_paths(match_dir, path0, path1)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if artifacts["viz"].exists():
        shutil.copyfile(str(artifacts["viz"]), str(output_path))
        return output_path

    bgr0, _ = read_bgr_and_mask(path0)
    bgr1, _ = read_bgr_and_mask(path1)
    image0 = cv2.resize(bgr0, (int(resized_width), int(resized_height)))
    image1 = cv2.resize(bgr1, (int(resized_width), int(resized_height)))
    points0_all, points1_all, _ = _read_pairs_csv(artifacts["csv_all"])
    points0_kept, points1_kept, _ = _read_pairs_csv(artifacts["csv_kept"])
    canvas = np.hstack([image0, image1])
    offset = int(resized_width)
    for point0, point1 in zip(points0_all, points1_all):
        p0 = tuple(int(round(value)) for value in point0)
        p1 = (int(round(point1[0])) + offset, int(round(point1[1])))
        cv2.line(canvas, p0, p1, (160, 160, 160), 1, cv2.LINE_AA)
    for point0, point1 in zip(points0_kept, points1_kept):
        p0 = tuple(int(round(value)) for value in point0)
        p1 = (int(round(point1[0])) + offset, int(round(point1[1])))
        cv2.line(canvas, p0, p1, (0, 220, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(output_path), canvas)
    return output_path


def _summary(records: Sequence[PairShift], metadata: Dict[str, object]) -> Dict[str, object]:
    dx = np.asarray([record.used_dx for record in records], dtype=np.float64)
    dy = np.asarray([record.used_dy for record in records], dtype=np.float64)
    fallback_count = sum("fallback_previous" in record.status for record in records)
    smoothed_count = sum("smoothed_local_outlier" in record.status for record in records)
    fallback_ratio = float(fallback_count / len(records)) if records else 0.0
    result = dict(metadata)
    result.update({
        "matching_backend": "SuperPoint + SuperGlue + ROI + RANSAC",
        "pair_count": int(len(records)),
        "median_dx": float(np.median(dx)) if len(dx) else 0.0,
        "median_dy": float(np.median(dy)) if len(dy) else 0.0,
        "min_dy": float(np.min(dy)) if len(dy) else 0.0,
        "max_dy": float(np.max(dy)) if len(dy) else 0.0,
        "fallback_count": int(fallback_count),
        "fallback_ratio": fallback_ratio,
        "smoothed_count": int(smoothed_count),
    })
    if fallback_ratio > 0.10:
        result["quality_warning"] = (
            "More than 10% of adjacent pairs used fallback_previous. "
            "Inspect SuperGlue artifacts and pair_shifts.csv before using the mosaic."
        )
    return result


def run_pipeline(
    input_dir: Path,
    match_dir: Path,
    output_dir: Path,
    start: int = 0,
    max_frames: Optional[int] = None,
    center_half_width: Optional[int] = None,
    feather_px: int = 0,
    blend_mode: str = "overlay",
    preview_pair_index: int = 0,
    accumulate_dx: bool = True,
    **match_kwargs,
) -> Dict[str, object]:
    input_dir = Path(input_dir).resolve()
    match_dir = Path(match_dir).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = list_images_sorted(input_dir)
    start = max(0, int(start))
    paths = paths[start:]
    if max_frames is not None and int(max_frames) > 0:
        paths = paths[:int(max_frames)]
    if len(paths) < 2:
        raise ValueError("Selected range must include at least two images")
    validate_match_artifacts(paths, match_dir)

    sequence_only_keys = {
        "default_dx",
        "default_dy",
        "smooth_radius",
        "max_dx_deviation",
        "max_dy_deviation",
    }
    sequence_kwargs = {
        key: value for key, value in match_kwargs.items()
        if key in sequence_only_keys
    }
    pair_kwargs = {
        key: value for key, value in match_kwargs.items()
        if key not in sequence_only_keys
    }
    records = estimate_sequence_translations(
        paths,
        match_dir=match_dir,
        **sequence_kwargs,
        **pair_kwargs,
    )
    positions = cumulative_positions(records, accumulate_dx=accumulate_dx)
    mosaic_bgra, canvas_metadata = compose_mosaic(
        paths,
        positions,
        center_half_width=center_half_width,
        feather_px=feather_px,
        blend_mode=blend_mode,
    )

    diagnostics_path = output_dir / "pair_shifts.csv"
    rgba_path = output_dir / "stitched_rgba.png"
    rgb_path = output_dir / "stitched_rgb_white_bg.png"
    metadata_path = output_dir / "stitch_metadata.json"
    preview_path = output_dir / "pair_match_preview.png"
    write_pair_diagnostics(records, diagnostics_path)
    cv2.imwrite(str(rgba_path), mosaic_bgra)
    cv2.imwrite(str(rgb_path), rgba_on_white(mosaic_bgra))
    preview_pair_index = max(0, min(int(preview_pair_index), len(paths) - 2))
    draw_pair_artifact_preview(
        paths[preview_pair_index],
        paths[preview_pair_index + 1],
        match_dir=match_dir,
        output_path=preview_path,
        resized_width=int(pair_kwargs.get("resized_width", 640)),
        resized_height=int(pair_kwargs.get("resized_height", 480)),
    )

    summary = _summary(records, canvas_metadata)
    summary.update({
        "input_dir": str(input_dir),
        "match_dir": str(match_dir),
        "output_dir": str(output_dir),
        "first_frame": paths[0].name,
        "last_frame": paths[-1].name,
        "frame_count": int(len(paths)),
        "accumulate_dx": bool(accumulate_dx),
        "diagnostics_csv": str(diagnostics_path),
        "stitched_rgba": str(rgba_path),
        "stitched_rgb_white_bg": str(rgb_path),
        "pair_match_preview": str(preview_path),
    })
    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    summary["metadata_json"] = str(metadata_path)
    return summary


def _parse_optional_positive_int(value: str) -> Optional[int]:
    parsed = int(value)
    return None if parsed <= 0 else parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automatic SuperGlue + ROI + RANSAC 2D cable image stitching",
    )
    parser.add_argument("--input-dir", type=Path, required=True,
                        help="Input image directory")
    parser.add_argument("--match-dir", type=Path, required=True,
                        help="Directory for SuperGlue matching artifacts")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Directory for stitching outputs")
    parser.add_argument("--pairs-file", type=Path, default=None,
                        help="Adjacent-pair list. Generated under output-dir when omitted")
    parser.add_argument("--repository-root", type=Path, default=WORKSPACE_ROOT,
                        help="Workspace containing match_pairs_ransac_crop.py and models/")
    parser.add_argument("--run-superglue", action="store_true",
                        help="Run repository match_pairs_ransac_crop.py before stitching")
    parser.add_argument("--reuse-match-cache", action="store_true",
                        help="Pass --cache to repository matcher")
    parser.add_argument("--superglue-viz", action="store_true",
                        help="Generate *_matches.png visualization files")
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--max-frames", type=_parse_optional_positive_int, default=None,
                        help="Use <=0 or omit for the full sequence")
    parser.add_argument("--center-half-width", type=_parse_optional_positive_int, default=None,
                        help="Optional output center strip half width. Default keeps full width")
    parser.add_argument("--feather-px", type=int, default=0)
    parser.add_argument("--blend-mode", choices=["overlay", "average"], default="overlay")
    parser.add_argument("--preview-pair-index", type=int, default=10)
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument("--accumulate-dx", dest="accumulate_dx", action="store_true")
    placement.add_argument("--lock-x", dest="accumulate_dx", action="store_false")
    parser.set_defaults(accumulate_dx=True)

    parser.add_argument("--resized-width", type=int, default=640)
    parser.add_argument("--resized-height", type=int, default=480)
    parser.add_argument("--xdiff-threshold-resized", type=float, default=10.0)
    parser.add_argument("--max-abs-dx", type=float, default=35.0)
    parser.add_argument("--min-abs-dy", type=float, default=100.0)
    parser.add_argument("--max-abs-dy", type=float, default=800.0)
    parser.add_argument("--y-direction", choices=["positive", "negative", "either", "auto"], default="positive")
    parser.add_argument("--cluster-bin-size", type=float, default=4.0)
    parser.add_argument("--cluster-tolerance", type=float, default=8.0)
    parser.add_argument("--min-inliers", type=int, default=2)
    parser.add_argument("--default-dx", type=float, default=0.0)
    parser.add_argument("--default-dy", type=float, default=540.0)
    parser.add_argument("--smooth-radius", type=int, default=4)
    parser.add_argument("--max-dx-deviation", type=float, default=15.0)
    parser.add_argument("--max-dy-deviation", type=float, default=80.0)

    parser.add_argument("--superglue", choices=["indoor", "outdoor"], default="outdoor")
    parser.add_argument("--max-keypoints", type=int, default=2000)
    parser.add_argument("--nms-radius", type=int, default=6)
    parser.add_argument("--keypoint-threshold", type=float, default=0.005)
    parser.add_argument("--match-threshold", type=float, default=0.2)
    parser.add_argument("--ransac-type", choices=["auto", "fundamental", "homography"], default="auto")
    parser.add_argument("--ransac-thresh", type=float, default=1.0)
    parser.add_argument("--ransac-min-inliers", type=int, default=8)
    parser.add_argument("--roi-x-min", type=float, default=0.25)
    parser.add_argument("--roi-x-max", type=float, default=0.75)
    parser.add_argument("--roi-y0-min", type=float, default=0.10)
    parser.add_argument("--roi-y0-max", type=float, default=0.40)
    parser.add_argument("--roi-y1-min", type=float, default=0.60)
    parser.add_argument("--roi-y1-max", type=float, default=0.90)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_paths = list_images_sorted(args.input_dir)
    selected_paths = input_paths[max(0, int(args.start)):]
    if args.max_frames is not None:
        selected_paths = selected_paths[:int(args.max_frames)]
    pairs_file = args.pairs_file
    if pairs_file is None:
        pairs_file = Path(args.output_dir) / "input_pairs.txt"
        generate_pairs_file(selected_paths, pairs_file)

    if args.run_superglue:
        run_superglue_matching(
            repository_root=args.repository_root,
            input_dir=args.input_dir,
            pairs_file=pairs_file,
            output_dir=args.match_dir,
            max_length=max(0, len(selected_paths) - 1),
            resize_width=args.resized_width,
            resize_height=args.resized_height,
            superglue=args.superglue,
            max_keypoints=args.max_keypoints,
            nms_radius=args.nms_radius,
            keypoint_threshold=args.keypoint_threshold,
            match_threshold=args.match_threshold,
            ransac_type=args.ransac_type,
            ransac_thresh=args.ransac_thresh,
            ransac_min_inliers=args.ransac_min_inliers,
            roi_x_min=args.roi_x_min,
            roi_x_max=args.roi_x_max,
            roi_y0_min=args.roi_y0_min,
            roi_y0_max=args.roi_y0_max,
            roi_y1_min=args.roi_y1_min,
            roi_y1_max=args.roi_y1_max,
            viz=args.superglue_viz,
            cache=args.reuse_match_cache,
            force_cpu=args.force_cpu,
        )

    summary = run_pipeline(
        input_dir=args.input_dir,
        match_dir=args.match_dir,
        output_dir=args.output_dir,
        start=args.start,
        max_frames=args.max_frames,
        center_half_width=args.center_half_width,
        feather_px=args.feather_px,
        blend_mode=args.blend_mode,
        preview_pair_index=args.preview_pair_index,
        accumulate_dx=args.accumulate_dx,
        resized_width=args.resized_width,
        resized_height=args.resized_height,
        xdiff_threshold_resized=args.xdiff_threshold_resized,
        max_abs_dx=args.max_abs_dx,
        min_abs_dy=args.min_abs_dy,
        max_abs_dy=args.max_abs_dy,
        y_direction=args.y_direction,
        cluster_bin_size=args.cluster_bin_size,
        cluster_tolerance=args.cluster_tolerance,
        min_inliers=args.min_inliers,
        default_dx=args.default_dx,
        default_dy=args.default_dy,
        smooth_radius=args.smooth_radius,
        max_dx_deviation=args.max_dx_deviation,
        max_dy_deviation=args.max_dy_deviation,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
