"""
Cable Sheath Defect Segmentation — Model Factory
=================================================
Supports: DeepLabV3+, UNet (any SMP backbone), SegFormer, HRNet
"""

import torch
import torch.nn as nn

from config import NUM_CLASSES


def build_model(model_name: str = "deeplabv3plus", backbone: str = "resnet50",
                pretrained: str = "imagenet"):
    """
    Build a segmentation model.
    
    Args:
        model_name: "deeplabv3plus" | "unet" | "unet_resnet34" | "segformer_b0" | "hrnet_w18"
        backbone: encoder name (e.g., resnet50, mit_b0, efficientnet-b3)
        pretrained: "imagenet" or None
    
    Returns:
        nn.Module
    """
    
    if model_name in ("deeplabv3plus", "unet"):
        import segmentation_models_pytorch as smp
        if model_name == "deeplabv3plus":
            model_cls = smp.DeepLabV3Plus
        else:
            model_cls = smp.Unet
        
        model = model_cls(
            encoder_name=backbone,
            encoder_weights=pretrained,
            in_channels=3,
            classes=NUM_CLASSES,
        )
        return model
    
    elif model_name == "unet_resnet34":
        import segmentation_models_pytorch as smp
        model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=pretrained,
            in_channels=3,
            classes=NUM_CLASSES,
        )
        return model
    
    elif model_name == "segformer_b0":
        from transformers import SegformerForSemanticSegmentation
        model = SegformerForSemanticSegmentation.from_pretrained(
            "nvidia/mit-b0",
            num_labels=NUM_CLASSES,
            ignore_mismatched_sizes=True,
        )
        return model
    
    elif model_name == "hrnet_w18":
        import timm
        
        class HRNetSeg(nn.Module):
            def __init__(self, backbone_name="hrnet_w18", num_classes=NUM_CLASSES):
                super().__init__()
                self.backbone = timm.create_model(
                    backbone_name,
                    pretrained=True,
                    features_only=True,
                    out_indices=(3,),
                )
                in_channels = self.backbone.feature_info.channels()[-1]
                self.head = nn.Sequential(
                    nn.Conv2d(in_channels, 256, 3, padding=1),
                    nn.BatchNorm2d(256),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(256, num_classes, 1),
                )
            
            def forward(self, x):
                feats = self.backbone(x)
                return self.head(feats[0])
        
        return HRNetSeg()
    
    else:
        raise ValueError(f"Unknown model: {model_name}")


def load_checkpoint(model, checkpoint_path: str, device: str = "cpu"):
    """Load model weights from checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    if isinstance(ckpt, dict):
        if "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        elif "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        else:
            state_dict = ckpt
    else:
        state_dict = ckpt
    
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=False)
    print(f"Loaded checkpoint from {checkpoint_path}")
    return model


if __name__ == "__main__":
    model = build_model("deeplabv3plus")
    x = torch.randn(1, 3, 384, 512)
    with torch.no_grad():
        y = model(x)
    print(f"Input: {x.shape} -> Output: {y.shape}")
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")
