"""Offline inference compatibility for SMP DeepLabV3Plus with a ResNet50 encoder.

This intentionally implements only the architecture used by 2_seg/infer.py.
Install the official segmentation-models-pytorch package if other architectures
are needed.
"""

from __future__ import annotations

from typing import Iterable, List

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50


__version__ = "offline-compatibility"


class ResNet50Encoder(nn.Module):
    def __init__(self, in_channels: int = 3) -> None:
        super().__init__()
        if in_channels != 3:
            raise ValueError("Offline compatibility supports only three-channel input")
        backbone = resnet50(weights=None, replace_stride_with_dilation=[False, False, True])
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        features = [x]
        x = self.relu(self.bn1(self.conv1(x)))
        features.append(x)
        x = self.layer1(self.maxpool(x))
        features.append(x)
        x = self.layer2(x)
        features.append(x)
        x = self.layer3(x)
        features.append(x)
        x = self.layer4(x)
        features.append(x)
        return features


class SeparableConv2d(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        padding: int = 0,
        dilation: int = 1,
        bias: bool = False,
    ) -> None:
        super().__init__(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size,
                padding=padding,
                dilation=dilation,
                groups=in_channels,
                bias=bias,
            ),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias),
        )


class ASPPPooling(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        for module in self:
            x = module(x)
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class ASPP(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        atrous_rates: Iterable[int],
    ) -> None:
        super().__init__()
        modules = [
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(),
            )
        ]
        for rate in atrous_rates:
            modules.append(
                nn.Sequential(
                    SeparableConv2d(
                        in_channels,
                        out_channels,
                        kernel_size=3,
                        padding=int(rate),
                        dilation=int(rate),
                        bias=False,
                    ),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(),
                )
            )
        modules.append(ASPPPooling(in_channels, out_channels))
        self.convs = nn.ModuleList(modules)
        self.project = nn.Sequential(
            nn.Conv2d(len(modules) * out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Dropout(0.5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.project(torch.cat([module(x) for module in self.convs], dim=1))


class DeepLabV3PlusDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.aspp = nn.Sequential(
            ASPP(2048, 256, atrous_rates=(12, 24, 36)),
            SeparableConv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )
        self.up = nn.UpsamplingBilinear2d(scale_factor=4)
        self.block1 = nn.Sequential(
            nn.Conv2d(256, 48, kernel_size=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(),
        )
        self.block2 = nn.Sequential(
            SeparableConv2d(304, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )

    def forward(self, *features: torch.Tensor) -> torch.Tensor:
        aspp_features = self.up(self.aspp(features[-1]))
        high_res_features = self.block1(features[-4])
        return self.block2(torch.cat([aspp_features, high_res_features], dim=1))


class DeepLabV3Plus(nn.Module):
    def __init__(
        self,
        encoder_name: str = "resnet50",
        encoder_weights: str = None,
        in_channels: int = 3,
        classes: int = 1,
        **_: object,
    ) -> None:
        super().__init__()
        if encoder_name != "resnet50":
            raise ValueError("Offline compatibility supports only encoder_name='resnet50'")
        self.encoder = ResNet50Encoder(in_channels=in_channels)
        self.decoder = DeepLabV3PlusDecoder()
        self.segmentation_head = nn.Sequential(
            nn.Conv2d(256, classes, kernel_size=1),
            nn.UpsamplingBilinear2d(scale_factor=4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.segmentation_head(self.decoder(*self.encoder(x)))


class Unet(nn.Module):
    def __init__(self, *_: object, **__: object) -> None:
        super().__init__()
        raise NotImplementedError(
            "Offline compatibility implements only DeepLabV3Plus inference. "
            "Install segmentation-models-pytorch for Unet."
        )
