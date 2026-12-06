"""Inference script for cable sheath defect segmentation with optional TTA."""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF

if importlib.util.find_spec("segmentation_models_pytorch") is None:
    support = Path(__file__).resolve().parent.parent / "workflow_support"
    if (support / "segmentation_models_pytorch" / "__init__.py").is_file():
        sys.path.insert(0, str(support))

from config import CLASS_COLORS, CLASS_NAMES, NUM_CLASSES
from models import build_model

INPUT_SIZE = 512
NORM = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

# ── Ground truth mask → overlay (for evaluation) ──
def colorize(mask, colors=CLASS_COLORS):
    """Solid color map from class indices."""
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for cid, color in colors.items():
        rgb[mask == cid] = color
    return rgb

# ── Prediction → transparent overlay on original image ──
def blend_overlay(image, pred, alpha=0.45, colors=CLASS_COLORS):
    """Blend defect regions onto original image with transparency.
    
    Args:
        image: PIL Image (original, any size)
        pred: numpy array (H,W) class indices, same size as image
        alpha: transparency (0=invisible, 1=opaque)
        colors: dict class_id → (R,G,B)
    
    Returns:
        PIL Image with defect regions highlighted
    """
    image_np = np.array(image.convert("RGB")).astype(np.float32)
    h, w = pred.shape
    overlay = image_np.copy()
    
    for cid, color in colors.items():
        if cid == 0:  # skip background
            continue
        mask = pred == cid
        color_arr = np.array(color, dtype=np.float32)
        overlay[mask] = overlay[mask] * (1 - alpha) + color_arr * alpha
    
    return Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))


@torch.no_grad()
def predict_single(model, image_pil, device):
    img = T.ToTensor()(image_pil.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR))
    img = NORM(img).unsqueeze(0).to(device)
    return F.softmax(model(img), dim=1)

@torch.no_grad()
def predict_tta(model, image_pil, device, scales=[0.75, 1.0, 1.25], hflip=True):
    probs, n = None, 0
    for scale in scales:
        s = int(INPUT_SIZE * scale)
        ps = ((s + 31) // 32) * 32
        img = T.ToTensor()(image_pil.resize((ps, ps), Image.BILINEAR))
        img = NORM(img).unsqueeze(0)
        for do_flip in ([False, True] if hflip else [False]):
            x = TF.hflip(img) if do_flip else img
            logits = model(x.to(device))
            logits = logits[:, :, :s, :s]
            logits = F.interpolate(logits, size=(INPUT_SIZE, INPUT_SIZE), mode="bilinear", align_corners=False)
            if do_flip: logits = TF.hflip(logits)
            p = F.softmax(logits, dim=1).cpu()
            probs = p if probs is None else probs + p
            n += 1
    return probs / n

def main():
    parser = argparse.ArgumentParser(description="Cable Sheath Defect Segmentation Inference")
    parser.add_argument("--image_dir", required=True, help="Directory with input images")
    parser.add_argument(
        "--checkpoint",
        default=str(Path(__file__).resolve().parent / "pretrained" / "s9_deeplabv3plus_r50.pth"),
        help="Model checkpoint (defaults to the included DeepLabV3+ weights)",
    )
    parser.add_argument("--output_dir", default="./preds", help="Output directory")
    parser.add_argument("--tta", action="store_true", help="Multi-scale and horizontal-flip TTA (slower)")
    parser.add_argument("--alpha", type=float, default=0.45, help="Overlay transparency (0-1)")
    parser.add_argument("--save_mask", action="store_true", help="Also save solid color mask")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = build_model("deeplabv3plus", backbone="resnet50", pretrained=None).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        ckpt = ckpt["model_state_dict"]
    model.load_state_dict({k.replace("module.", ""): v for k, v in ckpt.items()}, strict=False)
    model.eval()
    print(f"Model loaded: {args.checkpoint}")

    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    images = sorted(Path(args.image_dir).glob("*"))
    images = [f for f in images if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
    print(f"Processing {len(images)} images...")

    for img_path in images:
        image = Image.open(img_path).convert("RGB")
        orig_size = image.size  
        image_512 = image.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
        
        predict_fn = predict_tta if args.tta else predict_single
        probs = predict_fn(model, image_512, device)
        pred_512 = probs.squeeze(0).argmax(0).cpu().numpy().astype(np.uint8)
        
        # Resize prediction to original image size
        pred_full = np.array(Image.fromarray(pred_512).resize(orig_size, Image.NEAREST))
        
        # 1) Transparent overlay → mapped onto original image
        overlay = blend_overlay(image, pred_full, alpha=args.alpha)
        overlay.save(out / f"{img_path.stem}_overlay.png")
        
        # 2) Class index mask (grayscale, for downstream use)
        Image.fromarray(pred_full).save(out / f"{img_path.stem}_mask.png")
        
        # 3) Optional solid color mask
        if args.save_mask:
            solid = colorize(pred_full)
            Image.fromarray(solid).save(out / f"{img_path.stem}_solid.png")

    print(f"Done! {len(images)} images → {out}/")
    print(f"  *_overlay.png : transparent defect overlay on original image")
    print(f"  *_mask.png    : class index grayscale (0-5)")

if __name__ == "__main__":
    main()
