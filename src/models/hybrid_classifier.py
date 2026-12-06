import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
import cv2
import os
import random
from typing import Dict, Tuple, List, Optional
from src.agents.base import get_device

class AsymmetricLoss(nn.Module):
    """
    Asymmetric Loss for Imbalanced Medical Binary Classification (Ridnik et al., 2021; Nie et al., MARL 2023).
    Addresses severe false-negative clinical penalty by dynamically shifting focus between positive and negative samples.
    """
    def __init__(self, gamma_neg: float = 4.0, gamma_pos: float = 1.0, clip: float = 0.05, eps: float = 1e-8):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(logits)
        p_pos = p
        p_neg = 1.0 - p

        if self.clip is not None and self.clip > 0:
            p_neg = (p_neg + self.clip).clamp(max=1.0)

        loss_pos = targets * torch.log(p_pos.clamp(min=self.eps)) * ((1.0 - p_pos) ** self.gamma_pos)
        loss_neg = (1.0 - targets) * torch.log(p_neg.clamp(min=self.eps)) * (p_pos ** self.gamma_neg)

        loss = - (loss_pos + loss_neg)
        return loss.mean()

class DualBranchEfficientNet(nn.Module):
    """
    Stage 3: Dual-Branch Hybrid Ensemble with Learned Gating Fusion.
    - Branch 1: Global Context Feature Extractor (EfficientNet-B0)
    - Branch 2: Local Attention ROI Crop Feature Extractor (EfficientNet-B0)
    - Fusion Head: Non-linear MLP gating network combining global + local + RL IoU confidence
    """
    def __init__(self, pretrained: bool = True, dropout_rate: float = 0.3):
        super().__init__()
        self.device = get_device()

        # Branch 1: Global full radiograph backbone
        eff1 = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        eff1.features[0][0] = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False) # 1-channel grayscale
        self.branch_global = eff1.features
        self.pool_global = nn.AdaptiveAvgPool2d(1)

        # Branch 2: Local candidate crop backbone
        eff2 = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        eff2.features[0][0] = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.branch_crop = eff2.features
        self.pool_crop = nn.AdaptiveAvgPool2d(1)

        feat_dim = 1280 # EfficientNet-B0 penultimate channel count

        # Learned Gating Fusion Network
        self.fusion_head = nn.Sequential(
            nn.Linear(feat_dim * 2 + 1, 512), # 1280 (global) + 1280 (crop) + 1 (RL confidence)
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.7),
            nn.Linear(128, 1)
        )

        # Standalone heads for ablation benchmarks (single-branch evaluation)
        self.head_global_only = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 1)
        )

        self.head_crop_only = nn.Sequential(
            nn.Linear(feat_dim + 1, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 1)
        )

        self.to(self.device)

    def forward(self, x_global: torch.Tensor, x_crop: torch.Tensor, rl_conf: torch.Tensor, mode: str = "fusion") -> torch.Tensor:
        """
        Forward pass.
        Args:
            x_global: (B, 1, 256, 256) Full preprocessed image
            x_crop:   (B, 1, 64, 64) or (B, 1, 128, 128) RL proposed ROI crop
            rl_conf:  (B, 1) RL agent localization IoU confidence score
            mode:     'fusion' (2-branch), 'global_only', or 'crop_only'
        """
        if mode == "global_only":
            f_g = self.branch_global(x_global)
            f_g = self.pool_global(f_g).flatten(1)
            return self.head_global_only(f_g)
        elif mode == "crop_only":
            f_c = self.branch_crop(x_crop)
            f_c = self.pool_crop(f_c).flatten(1)
            f_comb = torch.cat([f_c, rl_conf], dim=-1)
            return self.head_crop_only(f_comb)

        # Standard 2-Branch Learned Fusion
        f_g = self.branch_global(x_global)
        f_g = self.pool_global(f_g).flatten(1) # (B, 1280)

        f_c = self.branch_crop(x_crop)
        f_c = self.pool_crop(f_c).flatten(1) # (B, 1280)

        f_merged = torch.cat([f_g, f_c, rl_conf], dim=-1) # (B, 2561)
        logits = self.fusion_head(f_merged)
        return logits

def apply_real_data_augmentation(img: np.ndarray, crop: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Applies medically valid augmentations:
    - Small rotation (+-10 deg)
    - Contrast/Brightness jitter
    - Does NOT invert lateral pleural orientation arbitrarily
    """
    angle = random.uniform(-10.0, 10.0)
    H, W = img.shape[:2]
    M = cv2.getRotationMatrix2D((W / 2, H / 2), angle, 1.0)
    aug_img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    h_c, w_c = crop.shape[:2]
    M_c = cv2.getRotationMatrix2D((w_c / 2, h_c / 2), angle * 0.5, 1.0)
    aug_crop = cv2.warpAffine(crop, M_c, (w_c, h_c), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    # Intensity jitter (+-15%)
    jitter = random.uniform(0.85, 1.15)
    aug_img = np.clip(aug_img.astype(np.float32) * jitter, 0, 255).astype(np.uint8)
    aug_crop = np.clip(aug_crop.astype(np.float32) * jitter, 0, 255).astype(np.uint8)

    return aug_img, aug_crop
