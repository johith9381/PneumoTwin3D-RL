import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from typing import Dict, Tuple

def get_device() -> torch.device:
    """
    Cross-platform device detection:
    1. macOS Metal Performance Shaders (torch.backends.mps.is_available())
    2. NVIDIA CUDA (torch.cuda.is_available())
    3. CPU fallback
    NEVER hardcode 'cuda' or use torch.distributed.
    """
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")

class CNNFeatureExtractor(nn.Module):
    """
    Lightweight CNN Encoder taking cropped ROI patch (1, 64, 64), 
    bbox coordinates (4,), and action history (4,).
    Outputs 128-dim state embedding vector.
    """
    def __init__(self, embed_dim: int = 128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1), # (16, 32, 32)
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), # (32, 16, 16)
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), # (64, 8, 8)
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)) # (64, 4, 4) = 1024
        )

        self.aux_fc = nn.Sequential(
            nn.Linear(4 + 4, 32),
            nn.ReLU()
        )

        self.out_fc = nn.Sequential(
            nn.Linear(64 * 4 * 4 + 32, embed_dim),
            nn.ReLU()
        )

    def forward(self, crop: torch.Tensor, bbox: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        # crop: (B, 1, 64, 64)
        # bbox: (B, 4)
        # history: (B, 4)
        feat_img = self.conv(crop)
        feat_img = feat_img.view(feat_img.size(0), -1)

        aux = torch.cat([bbox, history], dim=-1)
        feat_aux = self.aux_fc(aux)

        concat = torch.cat([feat_img, feat_aux], dim=-1)
        state_embed = self.out_fc(concat)
        return state_embed

class BaseAgent:
    """Abstract Base Class for all RL Agent Variants."""
    def __init__(self, action_dim: int = 8):
        self.action_dim = action_dim
        self.device = get_device()

    def select_action(self, obs: Dict, eval_mode: bool = False) -> int:
        raise NotImplementedError

    def train_step(self, *args, **kwargs):
        raise NotImplementedError

    def save_checkpoint(self, path: str, episode: int, extra_state: Dict = None):
        raise NotImplementedError

    def load_checkpoint(self, path: str) -> int:
        raise NotImplementedError
