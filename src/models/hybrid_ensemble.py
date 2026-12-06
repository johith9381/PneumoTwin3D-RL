import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from typing import Dict, Tuple, Optional

from src.models.multi_task_unet import MultiTaskUNet

class ExpertDenseNet(nn.Module):
    """
    Expert B: Independent DenseNet-121 Classifier (CheXNet Backbone).
    Trained independently on SIIM-ACR radiographs with hard-negative mining.
    """
    def __init__(self, num_classes: int = 1, pretrained: bool = False):
        super().__init__()
        backbone = models.densenet121(weights=None)
        self.features = backbone.features
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(1024, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.30),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        feat = F.relu(feat, inplace=True)
        pooled = self.gap(feat).flatten(1)
        logit = self.classifier(pooled).squeeze(-1)
        return logit

class DualExpertEnsemble(nn.Module):
    """
    Independent Dual-Expert Hybrid Classifier.
    - Expert A: MultiTaskUNet (EfficientNet-B0 + U-Net Segmentation Decoder)
    - Expert B: DenseNet-121 (CheXNet Backbone)
    - Combination: Simple arithmetic mean of output probabilities (P_final = 0.5*P_A + 0.5*P_B).
    - ZERO Learned Fusion, ZERO Shared Latents, ZERO RL Input Contamination.
    """
    def __init__(self, expert_a: Optional[MultiTaskUNet] = None, expert_b: Optional[ExpertDenseNet] = None):
        super().__init__()
        self.expert_a = expert_a or MultiTaskUNet(pretrained=False)
        self.expert_b = expert_b or ExpertDenseNet()

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Expert A forward pass
        out_a = self.expert_a(x)
        prob_a = torch.sigmoid(out_a["cls_logit"])
        seg_logit = out_a["seg_logit"]

        # Expert B forward pass
        logit_b = self.expert_b(x)
        prob_b = torch.sigmoid(logit_b)

        # Simple probability averaging
        prob_ensemble = 0.5 * prob_a + 0.5 * prob_b

        return {
            "prob_ensemble": prob_ensemble,
            "prob_a": prob_a,
            "prob_b": prob_b,
            "cls_logit_a": out_a["cls_logit"],
            "cls_logit_b": logit_b,
            "seg_logit": seg_logit
        }
