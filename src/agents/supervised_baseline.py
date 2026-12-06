import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision.models as models
import os
import cv2
import numpy as np
import pandas as pd
from typing import Dict, Tuple
from src.agents.base import get_device

class AsymmetricLoss(nn.Module):
    """
    Asymmetric Loss for Multi-Label / Imbalanced Binary Classification.
    Cited from Nie et al., MARL 2023 / Ridnik et al., 2021.
    """
    def __init__(self, gamma_neg: float = 4.0, gamma_pos: float = 1.0, clip: float = 0.05, eps: float = 1e-8):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # x: logits (B, 1) or probabilities
        # y: targets (B, 1) binary
        p = torch.sigmoid(x)
        p_pos = p
        p_neg = 1.0 - p

        # Asymmetric Clipping for negative class
        if self.clip is not None and self.clip > 0:
            p_neg = (p_neg + self.clip).clamp(max=1.0)

        # Positive and negative losses
        loss_pos = y * torch.log(p_pos.clamp(min=self.eps)) * ((1.0 - p_pos) ** self.gamma_pos)
        loss_neg = (1.0 - y) * torch.log(p_neg.clamp(min=self.eps)) * (p_pos ** self.gamma_neg)

        loss = - (loss_pos + loss_neg)
        return loss.mean()

class SupervisedResNetBaseline(nn.Module):
    """
    Non-RL Supervised CNN Baseline (ResNet18 + Asymmetric Loss).
    Benchmark comparison point against sequential RL decision agents.
    """
    def __init__(self, pretrained: bool = False):
        super().__init__()
        self.device = get_device()
        # Custom lightweight ResNet backbone for fast CPU/MPS training
        self.model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        # Adapt first conv for 1-channel grayscale chest X-rays
        self.model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.model.fc = nn.Linear(self.model.fc.in_features, 1)
        self.to(self.device)

        self.criterion = AsymmetricLoss()
        self.optimizer = optim.Adam(self.parameters(), lr=1e-3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def train_epoch(self, train_df: pd.DataFrame, batch_size: int = 16) -> float:
        self.train()
        total_loss = 0.0
        num_batches = 0

        indices = list(range(len(train_df)))
        np.random.shuffle(indices)

        for i in range(0, len(indices), batch_size):
            batch_indices = indices[i:i + batch_size]
            batch_imgs = []
            batch_labels = []

            for idx in batch_indices:
                row = train_df.iloc[idx]
                img = cv2.imread(row['ImagePath'], cv2.IMREAD_GRAYSCALE)
                if img is None:
                    img = np.zeros((256, 256), dtype=np.uint8)
                img = cv2.resize(img, (256, 256))
                tensor_img = (torch.from_numpy(img).float() / 255.0).unsqueeze(0) # (1, 256, 256)
                batch_imgs.append(tensor_img)
                batch_labels.append(float(row['HasPneumothorax']))

            x_b = torch.stack(batch_imgs).to(self.device)
            y_b = torch.tensor(batch_labels, dtype=torch.float32).unsqueeze(1).to(self.device)

            self.optimizer.zero_grad()
            logits = self(x_b)
            loss = self.criterion(logits, y_b)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        return total_loss / max(1, num_batches)

    def predict_probs(self, test_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        self.eval()
        all_probs = []
        all_targets = []

        with torch.no_grad():
            for idx in range(len(test_df)):
                row = test_df.iloc[idx]
                img = cv2.imread(row['ImagePath'], cv2.IMREAD_GRAYSCALE)
                if img is None:
                    img = np.zeros((256, 256), dtype=np.uint8)
                img = cv2.resize(img, (256, 256))
                tensor_img = (torch.from_numpy(img).float() / 255.0).unsqueeze(0).unsqueeze(0).to(self.device)
                
                logits = self(tensor_img)
                prob = torch.sigmoid(logits).item()
                all_probs.append(prob)
                all_targets.append(int(row['HasPneumothorax']))

        return np.array(all_probs), np.array(all_targets)

    def save_checkpoint(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.state_dict(), path)

    def load_checkpoint(self, path: str):
        if os.path.exists(path):
            self.load_state_dict(torch.load(path, map_location=self.device))
