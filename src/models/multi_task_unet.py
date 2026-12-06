import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from typing import Tuple, Dict, Any, Optional

class ConvBlock(nn.Module):
    """Double 3x3 Conv + BatchNorm + ReLU block for U-Net Decoder."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)

class DecoderBlock(nn.Module):
    """Upsampling block with skip-connection concatenation."""
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = ConvBlock(in_channels // 2 + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.up(x)
        if skip is not None:
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)

class MultiTaskUNet(nn.Module):
    """
    Multi-Task U-Net Architecture (Medical Image Processing & DL Backbone).
    - Shared Encoder: Pretrained EfficientNet-B0 extracting multi-scale hierarchical features.
    - Segmentation Decoder: 4-Stage U-Net decoder reconstructing pixel-level pneumothorax mask.
    - Classification Head: Dual Global Pooling (GAP + GMP) -> Dense MLP predicting disease probability.
    - ZERO RL Input: RL attention/localization is completely decoupled from classifier inputs.
    """
    def __init__(self, in_channels: int = 3, num_classes: int = 1, pretrained: bool = True):
        super().__init__()
        # Backbone: EfficientNet-B0
        backbone = models.efficientnet_b0(weights=None)
        cached_weights = os.path.expanduser("~/.cache/torch/hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth")
        if pretrained and os.path.exists(cached_weights):
            try:
                state_dict = torch.load(cached_weights, map_location="cpu")
                backbone.load_state_dict(state_dict)
            except Exception as e:
                print(f"Note: Loaded model with random init: {e}")

        # Encoder stages
        self.stage0 = backbone.features[:2]     # (B, 16, H/2, W/2)
        self.stage1 = backbone.features[2]      # (B, 24, H/4, W/4)
        self.stage2 = backbone.features[3]      # (B, 40, H/8, W/8)
        self.stage3 = backbone.features[4:6]    # (B, 112, H/16, W/16)
        self.stage4 = backbone.features[6:9]    # (B, 1280, H/32, W/32) Bottleneck

        # Classification Head (from Bottleneck stage4)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.gmp = nn.AdaptiveMaxPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(1280 * 2, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(64, num_classes)
        )

        # Segmentation Decoder (with skip connections)
        # stage4 (1280) -> up(640) + stage3 (112) = 752 -> 256
        self.dec4 = DecoderBlock(1280, 112, 256)
        # stage3 (256) -> up(128) + stage2 (40) = 168 -> 128
        self.dec3 = DecoderBlock(256, 40, 128)
        # stage2 (128) -> up(64) + stage1 (24) = 88 -> 64
        self.dec2 = DecoderBlock(128, 24, 64)
        # stage1 (64) -> up(32) + stage0 (16) = 48 -> 32
        self.dec1 = DecoderBlock(64, 16, 32)
        
        self.final_up = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.final_seg = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, num_classes, kernel_size=1)
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Encoder hierarchy
        e0 = self.stage0(x)     # 16, H/2, W/2
        e1 = self.stage1(e0)    # 24, H/4, W/4
        e2 = self.stage2(e1)    # 40, H/8, W/8
        e3 = self.stage3(e2)    # 112, H/16, W/16
        e4 = self.stage4(e3)    # 1280, H/32, W/32 (Bottleneck)

        # Classification Branch
        gap_feat = self.gap(e4).flatten(1)
        gmp_feat = self.gmp(e4).flatten(1)
        cls_feat = torch.cat([gap_feat, gmp_feat], dim=1)
        cls_logit = self.classifier(cls_feat).squeeze(-1) # (B,)

        # Segmentation Branch
        d4 = self.dec4(e4, e3)     # 256, H/16, W/16
        d3 = self.dec3(d4, e2)     # 128, H/8, W/8
        d2 = self.dec2(d3, e1)     # 64, H/4, W/4
        d1 = self.dec1(d2, e0)     # 32, H/2, W/2
        up = self.final_up(d1)     # 16, H, W
        seg_logit = self.final_seg(up) # (B, 1, H, W)

        return {
            "cls_logit": cls_logit,
            "seg_logit": seg_logit
        }

class MultiTaskLoss(nn.Module):
    """
    Combined Dice + BCE Multi-Task Loss with Imbalance Weighting & Positive-Conditioned Dice.
    Prevents negative-mask gradient destruction of positive segmentation masks.
    """
    def __init__(self, lambda_seg: float = 0.7, lambda_cls: float = 0.3, pos_weight: float = 2.0, smooth: float = 1.0):
        super().__init__()
        self.lambda_seg = lambda_seg
        self.lambda_cls = lambda_cls
        self.smooth = smooth
        self.pos_weight = torch.tensor([pos_weight])
        self.bce_cls = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)

    def dice_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = torch.sigmoid(pred)
        intersection = (pred * target).sum(dim=(2, 3))
        cardinality = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice.mean()

    def forward(self, preds: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cls_target = targets["cls"].float().to(device)
        seg_target = targets["seg"].float().to(device)

        # 1. Classification loss
        self.bce_cls.pos_weight = self.pos_weight.to(device)
        loss_cls = self.bce_cls(preds["cls_logit"], cls_target)

        # 2. Segmentation loss
        seg_pred = preds["seg_logit"]
        # Pixel-weighted BCE on segmentation
        loss_seg_bce = F.binary_cross_entropy_with_logits(
            seg_pred, 
            seg_target, 
            pos_weight=torch.tensor([6.0], device=device)
        )
        
        # Condition Dice loss strictly on positive cases (where true mask has non-zero area)
        pos_mask_indices = (cls_target == 1)
        if pos_mask_indices.sum() > 0:
            loss_seg_dice = self.dice_loss(seg_pred[pos_mask_indices], seg_target[pos_mask_indices])
        else:
            loss_seg_dice = torch.tensor(0.0, device=device)

        loss_seg = loss_seg_dice + 0.4 * loss_seg_bce
        loss_total = self.lambda_seg * loss_seg + self.lambda_cls * loss_cls
        return loss_total, loss_seg, loss_cls
