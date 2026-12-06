#! /usr/bin/env python3
# -*- coding: utf-8 -*-
#
# SuperGlue pairs matcher with:
# 1) Optional PRE-CROP to ROI (runs SuperPoint/SuperGlue only inside ROIs)
# 2) ROI post-filter (when not pre-cropping)
# 3) NEW: Same-side filter (keep matches where kp0/kp1 are on the same half: left-left or right-right)
# 4) RANSAC filtering (fundamental/homography/auto)
# 5) CSV export (resized/full-image coords): x0,y0,x1,y1,confidence,[roi_ok],[same_side_ok],[ransac_inlier]
#
# Example:
#   python superglue_pairs_ransac_roi_xy_precrop_same_side.py \
#     --input_pairs assets/scannet_sample_pairs_with_gt.txt \
#     --input_dir assets/scannet_sample_images \
#     --output_dir dump_match_pairs_precrop_same_side \
#     --viz --fast_viz --ransac --pre_crop
#
from pathlib import Path
import argparse
import random
import numpy as np
import matplotlib.cm as cm
import torch
import cv2
import csv

from models.matching import Matching
from models.utils import (
    compute_pose_error, compute_epipolar_error,
    estimate_pose, make_matching_plot,
    error_colormap, AverageTimer, pose_auc, read_image,
    rotate_intrinsics, rotate_pose_inplane, scale_intrinsics
)

torch.set_grad_enabled(False)

# ------------------------- RANSAC -------------------------
def ransac_filter(mkpts0, mkpts1,
                  method='auto',
                  reproj_thresh=1.0,
                  confidence=0.999,
                  max_iters=5000,
                  min_inliers=8):
    N = len(mkpts0)
    if N < 4:
        return np.zeros(N, dtype=bool), {'type': None, 'M': None}

    pts0 = mkpts0.astype(np.float32)
    pts1 = mkpts1.astype(np.float32)

    def _fit_F():
        if len(pts0) < 8:
            return None, None
        F, mask = cv2.findFundamentalMat(
            pts0, pts1, method=cv2.FM_RANSAC,
            ransacReprojThreshold=reproj_thresh,
            confidence=confidence, maxIters=max_iters
        )
        if mask is None or F is None:
            return None, None
        mask = mask.ravel().astype(bool)
        if mask.sum() < min_inliers:
            return None, None
        return mask, F

    def _fit_H():
        if len(pts0) < 4:
            return None, None
        H, mask = cv2.findHomography(
            pts0, pts1, method=cv2.RANSAC,
            ransacReprojThreshold=reproj_thresh,
            maxIters=max_iters, confidence=confidence
        )
        if mask is None or H is None:
            return None, None
        mask = mask.ravel().astype(bool)
        if mask.sum() < min_inliers:
            return None, None
        return mask, H

    if method == 'fundamental':
        mask, M = _fit_F()
        return (mask if mask is not None else np.zeros(N, dtype=bool),
                {'type': 'F' if mask is not None else None, 'M': M})
    elif method == 'homography':
        mask, M = _fit_H()
        return (mask if mask is not None else np.zeros(N, dtype=bool),
                {'type': 'H' if mask is not None else None, 'M': M})
    else:
        maskF, F = _fit_F()
        maskH, H = _fit_H()
        sF = maskF.sum() if maskF is not None else -1
        sH = maskH.sum() if maskH is not None else -1
        if sF <= 0 and sH <= 0:
            return np.zeros(N, dtype=bool), {'type': None, 'M': None}
        if sF >= sH:
            return maskF, {'type': 'F', 'M': F}
        else:
            return maskH, {'type': 'H', 'M': H}

# ------------------------- ROI mask (post) -------------------------
def build_roi_mask_for_pairs(
    mkpts0, mkpts1,
    image0_shape, image1_shape,
    x_range=(0.3, 0.7),
    y0_range=(0.0, 0.4),
    y1_range=(0.6, 1.0),
):
    H0, W0 = image0_shape[:2]
    H1, W1 = image1_shape[:2]

    x0 = mkpts0[:, 0]; x1 = mkpts1[:, 0]
    y0 = mkpts0[:, 1]; y1 = mkpts1[:, 1]

    xmask0 = (x0 >= W0 * x_range[0]) & (x0 <= W0 * x_range[1])
    xmask1 = (x1 >= W1 * x_range[0]) & (x1 <= W1 * x_range[1])

    ymask0 = (y0 >= H0 * y0_range[0]) & (y0 <= H0 * y0_range[1])
    ymask1 = (y1 >= H1 * y1_range[0]) & (y1 <= H1 * y1_range[1])

    return xmask0 & xmask1 & ymask0 & ymask1

# ------------------------- NEW: same-side mask -------------------------
def build_same_side_mask(mkpts0, mkpts1, image0_shape, image1_shape):
    """只保留处于各自图像同一半区（左/右）的匹配。"""
    W0 = image0_shape[1]; W1 = image1_shape[1]
    mid0 = W0 * 0.5; mid1 = W1 * 0.5
    side0_right = mkpts0[:, 0] >= mid0  # True=右半，False=左半
    side1_right = mkpts1[:, 0] >= mid1
    return side0_right == side1_right  # 同侧为 True

# ------------------------- CSV writer -------------------------
def _write_pairs_csv(csv_path, pts0, pts1, conf=None, extra_flags=None):
    header = ['x0', 'y0', 'x1', 'y1', 'confidence']
    if extra_flags:
        header.extend(extra_flags.keys())
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        n = len(pts0)
        for i in range(n):
            row = [float(pts0[i,0]), float(pts0[i,1]),
                   float(pts1[i,0]), float(pts1[i,1]),
                   float(conf[i]) if conf is not None else 0.0]
            if extra_flags:
                for k in extra_flags.keys():
                    v = bool(extra_flags[k][i]) if i < len(extra_flags[k]) else False
                    row.append(1 if v else 0)
            writer.writerow(row)

# ------------------------- crop rect -------------------------
def compute_crop_rect(img_shape, x_range, y_range):
    H, W = img_shape[:2]
    x0 = int(np.floor(W * x_range[0]))
    x1 = int(np.ceil (W * x_range[1]))
    y0 = int(np.floor(H * y_range[0]))
    y1 = int(np.ceil (H * y_range[1]))
    x0 = np.clip(x0, 0, W-2); x1 = np.clip(x1, x0+2, W)
    y0 = np.clip(y0, 0, H-2); y1 = np.clip(y1, y0+2, H)
    return x0, y0, x1, y1

# ============================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='SuperGlue matcher (+ optional PRE-CROP ROI, + SAME-SIDE filter, + RANSAC, + CSV export)',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # I/O
    parser.add_argument('--input_pairs', type=str, default='assets/scannet_sample_pairs_with_gt.txt')
    parser.add_argument('--input_dir', type=str, default='assets/scannet_sample_images/')
    parser.add_argument('--output_dir', type=str, default='dump_match_pairs/')

    # General
    parser.add_argument('--max_length', type=int, default=-1)
    parser.add_argument('--resize', type=int, nargs='+', default=[640, 480],
                        help='2 numbers WxH, 1 number=long side, -1=don’t resize')
    parser.add_argument('--resize_float', action='store_true')

    # PRE-CROP
    parser.add_argument('--pre_crop', action='store_true',
                        help='Crop images to ROI BEFORE matching.')

    # SuperGlue/SuperPoint
    parser.add_argument('--superglue', choices={'indoor', 'outdoor'}, default='indoor')
    parser.add_argument('--max_keypoints', type=int, default=1024)
    parser.add_argument('--keypoint_threshold', type=float, default=0.005)
    parser.add_argument('--nms_radius', type=int, default=4)
    parser.add_argument('--sinkhorn_iterations', type=int, default=20)
    parser.add_argument('--match_threshold', type=float, default=0.2)

    # Viz/Eval/Cache
    parser.add_argument('--viz', action='store_true')
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--fast_viz', action='store_true')
    parser.add_argument('--cache', action='store_true')
    parser.add_argument('--show_keypoints', action='store_true')
    parser.add_argument('--viz_extension', type=str, default='png', choices=['png', 'pdf'])
    parser.add_argument('--opencv_display', action='store_true')
    parser.add_argument('--shuffle', action='store_true')
    parser.add_argument('--force_cpu', action='store_true')

    # RANSAC
    parser.add_argument('--ransac', action='store_true')
    parser.add_argument('--ransac_type', type=str, default='auto', choices=['auto', 'fundamental', 'homography'])
    parser.add_argument('--ransac_thresh', type=float, default=1.0)
    parser.add_argument('--ransac_confidence', type=float, default=0.999)
    parser.add_argument('--ransac_maxiters', type=int, default=5000)
    parser.add_argument('--ransac_min_inliers', type=int, default=8)
    parser.add_argument('--viz_outliers', action='store_true')

    # ROI ranges (percent)
    parser.add_argument('--roi_x_min', type=float, default=0.15)
    parser.add_argument('--roi_x_max', type=float, default=0.85)
    parser.add_argument('--roi_y0_min', type=float, default=0.00)
    parser.add_argument('--roi_y0_max', type=float, default=0.30)
    parser.add_argument('--roi_y1_min', type=float, default=0.70)
    parser.add_argument('--roi_y1_max', type=float, default=1.00)

    # NEW: same-side filter switch (默认启用，符合你的需求)
    parser.add_argument('--same_side_only', action='store_true', default=False,
                        help='Keep matches only if kp0/kp1 are on the same half (left-left or right-right).')

    opt = parser.parse_args()
    print(opt)

    # Sanity checks
    def _chk(lo, hi, name):
        assert 0.0 <= lo < hi <= 1.0, f'{name} must satisfy 0<=min<max<=1'
    _chk(opt.roi_x_min, opt.roi_x_max, 'roi_x')
    _chk(opt.roi_y0_min, opt.roi_y0_max, 'roi_y0')
    _chk(opt.roi_y1_min, opt.roi_y1_max, 'roi_y1')

    assert not (opt.opencv_display and not opt.viz), 'Must use --viz with --opencv_display'
    assert not (opt.opencv_display and not opt.fast_viz), 'Cannot use --opencv_display without --fast_viz'
    assert not (opt.fast_viz and not opt.viz), 'Must use --viz with --fast_viz'
    assert not (opt.fast_viz and opt.viz_extension == 'pdf'), 'Cannot use pdf extension with --fast_viz'

    if len(opt.resize) == 2 and opt.resize[1] == -1:
        opt.resize = opt.resize[0:1]
    if len(opt.resize) == 2:
        print('Will resize to {}x{} (WxH)'.format(opt.resize[0], opt.resize[1]))
    elif len(opt.resize) == 1 and opt.resize[0] > 0:
        print('Will resize max dimension to {}'.format(opt.resize[0]))
    elif len(opt.resize) == 1:
        print('Will not resize images')
    else:
        raise ValueError('Cannot specify more than two integers for --resize')

    with open(opt.input_pairs, 'r') as f:
        pairs = [l.split() for l in f.readlines()]

    if opt.max_length > -1:
        pairs = pairs[0:np.min([len(pairs), opt.max_length])]

    if opt.shuffle:
        random.Random(0).shuffle(pairs)

    if opt.eval:
        if not all([len(p) == 38 for p in pairs]):
            raise ValueError('All pairs should have ground truth info for evaluation.')

    device = 'cuda' if torch.cuda.is_available() and not opt.force_cpu else 'cpu'
    print('Running inference on device "{}"'.format(device))
    config = {
        'superpoint': {
            'nms_radius': opt.nms_radius,
            'keypoint_threshold': opt.keypoint_threshold,
            'max_keypoints': opt.max_keypoints
        },
        'superglue': {
            'weights': opt.superglue,
            'sinkhorn_iterations': opt.sinkhorn_iterations,
            'match_threshold': opt.match_threshold,
        }
    }
    matching = Matching(config).eval().to(device)

    input_dir = Path(opt.input_dir)
    output_dir = Path(opt.output_dir); output_dir.mkdir(exist_ok=True, parents=True)

    timer = AverageTimer(newline=True)

    for i, pair in enumerate(pairs):
        name0, name1 = pair[:2]
        stem0, stem1 = Path(name0).stem, Path(name1).stem
        matches_path = output_dir / f'{stem0}_{stem1}_matches.npz'
        eval_path = output_dir / f'{stem0}_{stem1}_evaluation.npz'
        viz_path = output_dir / f'{stem0}_{stem1}_matches.{opt.viz_extension}'
        viz_eval_path = output_dir / f'{stem0}_{stem1}_evaluation.{opt.viz_extension}'
        csv_all_path = output_dir / f'{stem0}_{stem1}_pairs_all.csv'
        csv_kept_path = output_dir / f'{stem0}_{stem1}_pairs_kept.csv'

        do_match = True; do_eval = opt.eval; do_viz = opt.viz; do_viz_eval = opt.eval and opt.viz

        if opt.cache and matches_path.exists():
            results = np.load(matches_path, allow_pickle=True)
            kpts0, kpts1 = results['keypoints0'], results['keypoints1']
            matches = results['matches']; conf = results['match_confidence']
            do_match = False
        if opt.cache and opt.eval and eval_path.exists():
            results = np.load(eval_path)
            err_R, err_t = results['error_R'], results['error_t']
            precision = results['precision']; matching_score = results['matching_score']
            num_correct = results['num_correct']; epi_errs = results['epipolar_errors']
            do_eval = False
        if opt.cache and opt.viz and viz_path.exists():
            do_viz = False
        if opt.cache and opt.viz and opt.eval and viz_eval_path.exists():
            do_viz_eval = False

        if not (do_match or do_eval or do_viz or do_viz_eval):
            timer.print('Finished pair {:5} of {:5}'.format(i, len(pairs)))
            continue

        # EXIF rotations
        if len(pair) >= 5:
            rot0, rot1 = int(pair[2]), int(pair[3])
        else:
            rot0, rot1 = 0, 0

        # Load images (possibly resized)
        image0, inp0, scales0 = read_image(input_dir / name0, device, opt.resize, rot0, opt.resize_float)
        image1, inp1, scales1 = read_image(input_dir / name1, device, opt.resize, rot1, opt.resize_float)
        if image0 is None or image1 is None:
            print('Problem reading image pair:', input_dir / name0, input_dir / name1)
            exit(1)
        timer.update('load_image')

        # PRE-CROP (optional)
        pre_crop_used = False
        crop0_xyxy = (0, 0, image0.shape[1], image0.shape[0])
        crop1_xyxy = (0, 0, image1.shape[1], image1.shape[0])
        if opt.pre_crop:
            pre_crop_used = True
            x0a, y0a, x0b, y0b = compute_crop_rect(image0.shape, (opt.roi_x_min, opt.roi_x_max),
                                                   (opt.roi_y0_min, opt.roi_y0_max))
            x1a, y1a, x1b, y1b = compute_crop_rect(image1.shape, (opt.roi_x_min, opt.roi_x_max),
                                                   (opt.roi_y1_min, opt.roi_y1_max))
            crop0_xyxy = (x0a, y0a, x0b, y0b)
            crop1_xyxy = (x1a, y1a, x1b, y1b)

            image0_crop = image0[y0a:y0b, x0a:x0b]
            image1_crop = image1[y1a:y1b, x1a:x1b]
            inp0 = inp0[:, :, y0a:y0b, x0a:x0b]
            inp1 = inp1[:, :, y1a:y1b, x1a:x1b]

        # Matching
        if do_match:
            pred = matching({'image0': inp0, 'image1': inp1})
            pred = {k: v[0].cpu().numpy() for k, v in pred.items()}
            kpts0_c, kpts1_c = pred['keypoints0'], pred['keypoints1']
            matches, conf = pred['matches0'], pred['matching_scores0']
            timer.update('matcher')

            # back to FULL image coords if pre-cropped
            if pre_crop_used:
                x0_off, y0_off = crop0_xyxy[0], crop0_xyxy[1]
                x1_off, y1_off = crop1_xyxy[0], crop1_xyxy[1]
                kpts0 = kpts0_c + np.array([x0_off, y0_off], dtype=np.float32)
                kpts1 = kpts1_c + np.array([x1_off, y1_off], dtype=np.float32)
            else:
                kpts0, kpts1 = kpts0_c, kpts1_c

        # Save basic
        out_matches = {
            'keypoints0': kpts0,
            'keypoints1': kpts1,
            'matches': matches,
            'match_confidence': conf,
            'pre_crop_used': np.array([1 if pre_crop_used else 0], dtype=np.int32),
            'crop0_xyxy': np.array(crop0_xyxy, dtype=np.int32),
            'crop1_xyxy': np.array(crop1_xyxy, dtype=np.int32),
        }

        # Valid matches
        valid = matches > -1
        mkpts0_all = kpts0[valid]
        mkpts1_all = kpts1[matches[valid]]
        mconf_all  = conf[valid]
        valid_idx0 = np.where(valid)[0]

        # Build masks for ALL valid (for CSV flags)
        roi_mask_valid_full = np.ones(len(mkpts0_all), dtype=bool) if opt.pre_crop else build_roi_mask_for_pairs(
            mkpts0_all, mkpts1_all, image0.shape, image1.shape,
            x_range=(opt.roi_x_min, opt.roi_x_max),
            y0_range=(opt.roi_y0_min, opt.roi_y0_max),
            y1_range=(opt.roi_y1_min, opt.roi_y1_max),
        )
        same_side_mask_full = build_same_side_mask(mkpts0_all, mkpts1_all, image0.shape, image1.shape) if opt.same_side_only \
                              else np.ones(len(mkpts0_all), dtype=bool)

        # Apply ROI to ALL valid (as before)
        mkpts0_roi = mkpts0_all[roi_mask_valid_full]
        mkpts1_roi = mkpts1_all[roi_mask_valid_full]
        mconf_roi  = mconf_all[roi_mask_valid_full]
        roi_idx0   = valid_idx0[roi_mask_valid_full]

        # NEW: apply same-side filter (after ROI, before RANSAC)
        if opt.same_side_only:
            ss_mask_roi = build_same_side_mask(mkpts0_roi, mkpts1_roi, image0.shape, image1.shape)
        else:
            ss_mask_roi = np.ones(len(mkpts0_roi), dtype=bool)

        mkpts0_ss = mkpts0_roi[ss_mask_roi]
        mkpts1_ss = mkpts1_roi[ss_mask_roi]
        mconf_ss  = mconf_roi[ss_mask_roi]
        idx_ss    = roi_idx0[ss_mask_roi]

        # RANSAC
        if opt.ransac:
            inlier_mask, model_info = ransac_filter(
                mkpts0_ss, mkpts1_ss,
                method=opt.ransac_type,
                reproj_thresh=opt.ransac_thresh,
                confidence=opt.ransac_confidence,
                max_iters=opt.ransac_maxiters,
                min_inliers=opt.ransac_min_inliers
            )
        else:
            inlier_mask = np.ones(len(mkpts0_ss), dtype=bool)
            model_info = {'type': None, 'M': None}

        mkpts0_f = mkpts0_ss[inlier_mask]
        mkpts1_f = mkpts1_ss[inlier_mask]
        mconf_f  = mconf_ss[inlier_mask]

        # matches_ransac aligned to original matches
        matches_ransac = -1 * np.ones_like(matches)
        if len(mkpts0_f) > 0:
            inlier_idx0 = idx_ss[inlier_mask]
            matches_ransac[inlier_idx0] = matches[inlier_idx0]

        # Build inlier/flags arrays in ALL-valid space (for CSV)
        inlier_mask_full = np.zeros(len(mkpts0_all), dtype=bool)
        if len(inlier_mask) > 0:
            # map back: roi_mask -> same_side -> ransac
            # indices of ROI-accepted in ALL-valid:
            idx_roi_in_all = np.where(roi_mask_valid_full)[0]
            # indices of SS-accepted within ROI:
            idx_ss_in_roi = np.where(ss_mask_roi)[0]
            # compose to ALL-valid indices for SS-accepted:
            idx_ss_in_all = idx_roi_in_all[idx_ss_in_roi]
            # now apply RANSAC mask:
            inlier_mask_full[idx_ss_in_all[inlier_mask]] = True

        # Save extended fields
        out_matches['roi_x_range']  = np.array([opt.roi_x_min, opt.roi_x_max], dtype=np.float32)
        out_matches['roi_y0_range'] = np.array([opt.roi_y0_min, opt.roi_y0_max], dtype=np.float32)
        out_matches['roi_y1_range'] = np.array([opt.roi_y1_min, opt.roi_y1_max], dtype=np.float32)
        out_matches['roi_mask_valid']  = roi_mask_valid_full.astype(np.uint8)
        out_matches['same_side_only']  = np.array([1 if opt.same_side_only else 0], dtype=np.int32)
        out_matches['same_side_ok']    = same_side_mask_full.astype(np.uint8)
        out_matches['inlier_mask']     = inlier_mask.astype(np.uint8) if len(inlier_mask)>0 else np.zeros(0, np.uint8)
        out_matches['matches_ransac']  = matches_ransac
        out_matches['filtered_confidence'] = mconf_f
        out_matches['ransac_model_type']   = model_info['type'] if model_info['type'] is not None else 'none'

        # Export CSVs
        out_matches['pairs_all_xy0'] = mkpts0_all
        out_matches['pairs_all_xy1'] = mkpts1_all
        out_matches['pairs_all_conf'] = mconf_all
        out_matches['pairs_kept_xy0'] = mkpts0_f
        out_matches['pairs_kept_xy1'] = mkpts1_f
        out_matches['pairs_kept_conf'] = mconf_f

        np.savez(str(matches_path), **out_matches)

        _write_pairs_csv(
            csv_all_path,
            mkpts0_all, mkpts1_all, mconf_all,
            extra_flags={'roi_ok': roi_mask_valid_full,
                         'same_side_ok': same_side_mask_full,
                         'ransac_inlier': inlier_mask_full}
        )
        _write_pairs_csv(
            csv_kept_path,
            mkpts0_f, mkpts1_f, mconf_f,
            extra_flags=None
        )

        # For downstream (viz/eval)
        use_mkpts0 = mkpts0_f
        use_mkpts1 = mkpts1_f
        use_mconf  = mconf_f

        # Eval (optional)
        if do_eval:
            assert len(pair) == 38, 'Pair does not have ground truth info'
            K0 = np.array(pair[4:13]).astype(float).reshape(3, 3)
            K1 = np.array(pair[13:22]).astype(float).reshape(3, 3)
            T_0to1 = np.array(pair[22:]).astype(float).reshape(4, 4)

            K0 = scale_intrinsics(K0, scales0)
            K1 = scale_intrinsics(K1, scales1)

            if rot0 != 0 or rot1 != 0:
                cam0_T_w = np.eye(4)
                cam1_T_w = T_0to1
                if rot0 != 0:
                    K0 = rotate_intrinsics(K0, image0.shape, rot0)
                    cam0_T_w = rotate_pose_inplane(cam0_T_w, rot0)
                if rot1 != 0:
                    K1 = rotate_intrinsics(K1, image1.shape, rot1)
                    cam1_T_w = rotate_pose_inplane(cam1_T_w, rot1)
                cam1_T_cam0 = cam1_T_w @ np.linalg.inv(cam0_T_w)
                T_0to1 = cam1_T_cam0

            epi_errs = compute_epipolar_error(use_mkpts0, use_mkpts1, T_0to1, K0, K1)
            correct = epi_errs < 5e-4
            num_correct = int(np.sum(correct))
            precision = float(np.mean(correct)) if len(correct) > 0 else 0.0
            matching_score = num_correct / len(kpts0) if len(kpts0) > 0 else 0.0

            thresh = 1.0
            ret = estimate_pose(use_mkpts0, use_mkpts1, K0, K1, thresh)
            if ret is None:
                err_t, err_R = np.inf, np.inf
            else:
                R, t, inliers_pose = ret
                err_t, err_R = compute_pose_error(T_0to1, R, t)

            out_eval = {
                'error_t': err_t,
                'error_R': err_R,
                'precision': precision,
                'matching_score': matching_score,
                'num_correct': num_correct,
                'epipolar_errors': epi_errs
            }
            np.savez(str(eval_path), **out_eval)
            timer.update('eval')

        # Visualization
        if opt.viz:
            # 安全地准备颜色（避免 np 数组布尔歧义）
            if use_mconf.size > 0:
                color_in = cm.jet(use_mconf)
            else:
                color_in = np.zeros((0, 4), dtype=np.float32)

            text = [
                'SuperGlue {} ROI{} + {} + {}'.format(
                    '(PRE-CROP)' if opt.pre_crop else '',
                    '' if opt.pre_crop else f'(X:{opt.roi_x_min:.2f}-{opt.roi_x_max:.2f}; '
                                            f'Y0:{opt.roi_y0_min:.2f}-{opt.roi_y0_max:.2f}; '
                                            f'Y1:{opt.roi_y1_min:.2f}-{opt.roi_y1_max:.2f})',
                    'SameSide' if opt.same_side_only else 'NoSameSide',
                    'RANSAC' if opt.ransac else 'No-RANSAC'
                ),
                'Keypoints: {}:{}'.format(len(kpts0), len(kpts1)),
                'Matches (kept): {}'.format(len(use_mkpts0)),
            ]
            if rot0 != 0 or rot1 != 0:
                text.append(f'Rotation: {rot0}:{rot1}')

            k_thresh = matching.superpoint.config['keypoint_threshold']
            m_thresh = matching.superglue.config['match_threshold']
            small_text = [
                f'Keypoint Threshold: {k_thresh:.4f}',
                f'Match Threshold: {m_thresh:.2f}',
                f'Image Pair: {stem0}:{stem1}',
            ]

            if opt.viz_outliers and len(mkpts0_all) > 0:
                # 外点 = 非(ROI & SameSide & RANSAC内点)
                keep_mask_full = roi_mask_valid_full & same_side_mask_full & inlier_mask_full
                out_mask_full = ~keep_mask_full
                mkpts0_out = mkpts0_all[out_mask_full]
                mkpts1_out = mkpts1_all[out_mask_full]
                color_out = np.full((len(mkpts0_out), 4), [0.7, 0.7, 0.7, 0.6], dtype=np.float32)

                make_matching_plot(
                    image0, image1, kpts0, kpts1,
                    mkpts0_out, mkpts1_out, color_out,
                    text + ['(showing outliers)'], viz_path,
                    opt.show_keypoints, opt.fast_viz, opt.opencv_display,
                    'Matches (outliers first)', small_text
                )

            make_matching_plot(
                image0, image1, kpts0, kpts1,
                use_mkpts0, use_mkpts1, color_in,
                text, viz_path, opt.show_keypoints,
                opt.fast_viz, opt.opencv_display, 'Matches', small_text
            )
            timer.update('viz_match')

        if opt.eval and opt.viz:
            color = np.clip((epi_errs - 0) / (1e-3 - 0), 0, 1) if len(use_mkpts0) > 0 else np.zeros(0)
            color = error_colormap(1 - color)
            deg, delta = ('°', '$\\Delta$') if not opt.fast_viz else (' deg', 'Delta ')
            e_t = 'FAIL' if np.isinf(err_t) else '{:.1f}{}'.format(err_t, deg)
            e_R = 'FAIL' if np.isinf(err_R) else '{:.1f}{}'.format(err_R, deg)
            text = [
                'SuperGlue {} ROI + {} + {}'.format(
                    '(PRE-CROP)' if opt.pre_crop else '',
                    'SameSide' if opt.same_side_only else 'NoSameSide',
                    'RANSAC' if opt.ransac else 'No-RANSAC'),
                '{}R: {}'.format(delta, e_R), '{}t: {}'.format(delta, e_t),
                'inliers: {}/{}'.format(len(use_mkpts0), (matches > -1).sum()),
            ]
            if rot0 != 0 or rot1 != 0:
                text.append('Rotation: {}:{}'.format(rot0, rot1))
            k_thresh = matching.superpoint.config['keypoint_threshold']
            m_thresh = matching.superglue.config['match_threshold']
            small_text = [
                'Keypoint Threshold: {:.4f}'.format(k_thresh),
                'Match Threshold: {:.2f}'.format(m_thresh),
                'Image Pair: {}:{}'.format(stem0, stem1),
            ]
            make_matching_plot(
                image0, image1, kpts0, kpts1,
                use_mkpts0, use_mkpts1, color, text, viz_eval_path,
                opt.show_keypoints, opt.fast_viz,
                opt.opencv_display, 'Relative Pose', small_text
            )
            timer.update('viz_eval')

        timer.print('Finished pair {:5} of {:5}'.format(i, len(pairs)))

    if opt.eval:
        pose_errors, precisions, matching_scores = [], [], []
        for pair in pairs:
            name0, name1 = pair[:2]
            stem0, stem1 = Path(name0).stem, Path(name1).stem
            results = np.load(output_dir / f'{stem0}_{stem1}_evaluation.npz')
            pose_error = np.maximum(results['error_t'], results['error_R'])
            pose_errors.append(pose_error)
            precisions.append(results['precision'])
            matching_scores.append(results['matching_score'])
        thresholds = [5, 10, 20]
        aucs = [100. * yy for yy in pose_auc(pose_errors, thresholds)]
        prec = 100. * float(np.mean(precisions)) if precisions else 0.0
        ms = 100. * float(np.mean(matching_scores)) if matching_scores else 0.0
        print('Evaluation Results (mean over {} pairs):'.format(len(pairs)))
        print('AUC@5\t AUC@10\t AUC@20\t Prec\t MScore\t')
        print('{:.2f}\t {:.2f}\t {:.2f}\t {:.2f}\t {:.2f}\t'.format(
            aucs[0], aucs[1], aucs[2], prec, ms))
