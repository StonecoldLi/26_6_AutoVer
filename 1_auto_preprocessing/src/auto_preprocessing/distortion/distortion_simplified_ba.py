# batch_rectify_equal_width.py
# -*- coding: utf-8 -*-
import argparse, sys
from pathlib import Path
import numpy as np
import cv2

# ---------- I/O ----------
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

def read_image_with_min3ch(path: Path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    # 灰度转3通道；RGBA/彩色保持不变
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img

def read_mask_binary(path: Path):
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    return (m > 0).astype(np.uint8)

def largest_cc(mask):
    num, labels = cv2.connectedComponents(mask, connectivity=8)
    if num <= 1:
        return mask
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    k = np.argmax(counts)
    return (labels == k).astype(np.uint8)

def fill_small_holes(mask, k=5):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

# ---------- 边界与统计 ----------
def per_row_minmax(mask):
    h, w = mask.shape
    rows = np.where(mask.sum(axis=1) > 0)[0]
    xL = np.full(h, np.nan, np.float32)
    xR = np.full(h, np.nan, np.float32)
    for y in rows:
        xs = np.where(mask[y] > 0)[0]
        if xs.size >= 2:
            xL[y] = float(xs.min()); xR[y] = float(xs.max())
    return xL, xR, rows

def interp_missing_1d(arr):
    y = arr.copy().astype(np.float32)
    n = y.size
    idx = np.arange(n)
    good = ~np.isnan(y)
    if good.sum() == 0:
        return y
    y[~good] = np.interp(idx[~good], idx[good], y[good])
    return y

def median_filter_1d(arr, k=9):
    if k <= 1: return arr
    if k % 2 == 0: k += 1
    pad = k // 2
    a = np.pad(arr, (pad, pad), mode='edge')
    out = np.empty_like(arr)
    for i in range(arr.size):
        out[i] = np.median(a[i:i+k])
    return out

def refwidth_mid(xL, xR, rows, center_band_frac=0.10):
    if rows.size == 0:
        return None
    y0, y1 = rows.min(), rows.max()
    H = float(y1 - y0 + 1)
    band = max(1, int(round(center_band_frac * H)))
    y_mid = int(round(0.5 * (y0 + y1)))
    y_lo, y_hi = max(y0, y_mid - band // 2), min(y1, y_mid + band // 2)
    sel = np.arange(y_lo, y_hi + 1)
    w = (xR[sel] - xL[sel])
    w = w[np.isfinite(w) & (w > 1)]
    if w.size == 0:
        return None
    return float(np.median(w))

# ---------- 核心：逐行等宽（新画布，不裁主体） ----------
def rectify_equal_width_no_crop(img, mask, center_band_frac=0.10, smooth_win=9):
    H, W = mask.shape
    m = largest_cc(mask.astype(np.uint8))
    m = fill_small_holes(m, k=5)

    xL, xR, rows = per_row_minmax(m)
    if rows.size == 0:
        return None, None, {"note": "empty mask"}

    xL = median_filter_1d(interp_missing_1d(xL), k=smooth_win)
    xR = median_filter_1d(interp_missing_1d(xR), k=smooth_win)

    Wt = refwidth_mid(xL, xR, rows, center_band_frac=center_band_frac)
    if Wt is None or Wt <= 1:
        return None, None, {"note": "invalid ref width"}
    W_out = int(np.ceil(Wt)); W_out = max(W_out, 2)

    mapx = np.zeros((H, W_out), np.float32)
    mapy = np.zeros((H, W_out), np.float32)
    xs = (np.arange(W_out, dtype=np.float32) + 0.5) / float(W_out)
    for y in range(H): mapy[y, :] = y
    for y in rows:
        wy = xR[y] - xL[y]
        mapx[y, :] = xL[y] if wy <= 1 else (xL[y] + xs * wy)

    out_img = cv2.remap(img, mapx, mapy, interpolation=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
    return out_img, (xL, xR, rows, Wt, W_out), {}

# ---------- 批处理 ----------
def find_mask_for_image(img_path: Path, mask_dir: Path):
    base = img_path.stem  # 不含扩展名
    candidates = []
    for ext in IMG_EXTS:
        p = mask_dir / f"{base}_between{ext}"
        if p.exists():
            candidates.append(p)
    # 兼容大小写扩展
    if not candidates:
        for ext in IMG_EXTS:
            p = mask_dir / f"{base}_between{ext.upper()}"
            if p.exists():
                candidates.append(p)
    return candidates[0] if candidates else None

def iter_images(input_dir: Path):
    seen = set()
    for ext in IMG_EXTS | {e.upper() for e in IMG_EXTS}:
        for path in input_dir.glob(f"*{ext}"):
            key = str(path.resolve()).lower()
            if key not in seen:
                seen.add(key)
                yield path

def process_folder(A: Path, B: Path, C: Path,
                   center_band_frac=0.10, smooth_win=9, suffix="_rect_subject"):
    C.mkdir(parents=True, exist_ok=True)
    images = sorted(list(iter_images(A)))
    if not images:
        print(f"[WARN] No images found in {A}")
        return

    total = len(images); ok_cnt = 0; skip_cnt = 0
    for idx, img_path in enumerate(images, 1):
        print(f"[{idx}/{total}] {img_path.name}")
        mask_path = find_mask_for_image(img_path, B)
        if mask_path is None:
            print(f"  -> SKIP: mask not found for {img_path.name} in {B} (need '{img_path.stem}_between.*')")
            skip_cnt += 1
            continue

        try:
            img  = read_image_with_min3ch(img_path)
            mask = read_mask_binary(mask_path)
            out_img, stats, note = rectify_equal_width_no_crop(
                img, mask,
                center_band_frac=center_band_frac,
                smooth_win=smooth_win
            )
            if out_img is None:
                print(f"  -> SKIP: {note.get('note','invalid')}")
                skip_cnt += 1
                continue

            out_name = f"{img_path.stem}{suffix}.png"
            out_path = C / out_name
            cv2.imwrite(str(out_path), out_img)
            # 简短日志
            xL, xR, rows, Wt, W_out = stats
            widths = (xR[rows] - xL[rows])
            medw = float(np.nanmedian(widths)) if rows.size else float('nan')
            print(f"  -> SAVED: {out_name} | mid-band Wt={Wt:.2f}, canvas W={W_out}, src median={medw:.2f}")
            ok_cnt += 1
        except Exception as e:
            print(f"  -> ERROR: {e}")
            skip_cnt += 1
    print(f"\n[DONE] ok={ok_cnt}, skipped={skip_cnt}, out_dir={C}")

# ---------- CLI ----------
def parse_args():
    ap = argparse.ArgumentParser(description="Batch: row-wise equal-width rectification (mid-band median width)")
    ap.add_argument("--input-dir", required=True, help="A 文件夹：原图目录")
    ap.add_argument("--mask-dir",  required=True, help="B 文件夹：mask 目录（文件名=原图名_between.*）")
    ap.add_argument("--output-dir", required=True, help="C 文件夹：输出目录")
    ap.add_argument("--center-band-frac", type=float, default=0.10, help="中部 band 高度占比 (建议 0.05~0.2)")
    ap.add_argument("--smooth-win", type=int, default=9, help="左右边界的行向中值滤波窗口 (奇数)")
    ap.add_argument("--suffix", default="_rect_subject", help="输出文件名后缀（默认 '_rect_subject'）")
    return ap.parse_args()

def main():
    args = parse_args()
    A = Path(args.input_dir); B = Path(args.mask_dir); C = Path(args.output_dir)
    if not A.exists() or not A.is_dir():
        print(f"[ERR] input-dir not found: {A}"); sys.exit(1)
    if not B.exists() or not B.is_dir():
        print(f"[ERR] mask-dir not found: {B}"); sys.exit(1)
    process_folder(A, B, C, center_band_frac=args.center_band_frac,
                   smooth_win=args.smooth_win, suffix=args.suffix)

if __name__ == "__main__":
    main()
