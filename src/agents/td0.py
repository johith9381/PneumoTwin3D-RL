import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import os
from typing import Dict, Tuple
from src.agents.base import BaseAgent, CNNFeatureExtractor, get_device

class TD0ValueNetwork(nn.Module):
    """
    Value Function Approximation V(s; w) for Semi-Gradient TD(0).
    Topic: On-policy prediction with approximation (22AIE401).
    """
    def __init__(self):
        super().__init__()
        self.feature_extractor = CNNFeatureExtractor(embed_dim=128)
        self.value_head = nn.Linear(128, 1)

    def forward(self, crop: torch.Tensor, bbox: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        embed = self.feature_extractor(crop, bbox, history)
        val = self.value_head(embed)
        return val.squeeze(-1)

class TD0Agent(BaseAgent):
    """
    Semi-Gradient TD(0) Agent for State Value Prediction & Policy Evaluation.
    Combines epsilon-greedy heuristic region movement with learned TD(0) state values.
    """
    def __init__(self, action_dim: int = 7, lr: float = 1e-3, gamma: float = 0.95):
        super().__init__(action_dim=action_dim)
        self.gamma = gamma
        self.val_net = TD0ValueNetwork().to(self.device)
        self.optimizer = optim.Adam(self.val_net.parameters(), lr=lr)

    def _prepare_obs(self, obs: Dict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        crop = torch.from_numpy(obs["crop"]).unsqueeze(0).to(self.device) # (1, 1, 64, 64)
        bbox = torch.from_numpy(obs["bbox"]).unsqueeze(0).to(self.device) # (1, 4)
        hist = torch.from_numpy(obs["history"]).unsqueeze(0).to(self.device) # (1, 4)
        return crop, bbox, hist

    def get_value(self, obs: Dict) -> float:
        self.val_net.eval()
        with torch.no_grad():
            crop, bbox, hist = self._prepare_obs(obs)
            val = self.val_net(crop, bbox, hist)
        return val.item()

    def select_action(self, obs: Dict, eval_mode: bool = False, epsilon: float = 0.1) -> int:
        if not eval_mode and np.random.rand() < epsilon:
            return np.random.randint(0, self.action_dim)
        
        w, h = obs["bbox"][2], obs["bbox"][3]
        if w > 0.45 and h > 0.45:
            return 4 # Zoom in
        return np.random.choice(range(self.action_dim))

    def train_step(self, obs: Dict, reward: float, next_obs: Dict, done: bool) -> float:
        """Semi-gradient TD(0) update rule: w <- w + alpha * [R + gamma*V(s', w) - V(s, w)] * grad V(s, w)"""
        self.val_net.train()
        crop, bbox, hist = self._prepare_obs(obs)
        n_crop, n_bbox, n_hist = self._prepare_obs(next_obs)

        current_val = self.val_net(crop, bbox, hist)

        with torch.no_grad():
            if done:
                target_val = torch.tensor(reward, dtype=torch.float32, device=self.device)
            else:
                target_val = reward + self.gamma * self.val_net(n_crop, n_bbox, n_hist)

        loss = F.mse_loss(current_val.view(-1), target_val.view(-1))
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def save_checkpoint(self, path: str, episode: int, extra_state: Dict = None):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        state = {
            "episode": episode,
            "val_net": self.val_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "extra_state": extra_state or {}
        }
        torch.save(state, path)

    def load_checkpoint(self, path: str) -> int:
        if not os.path.exists(path):
            return 0
        state = torch.load(path, map_location=self.device)
        self.val_net.load_state_dict(state["val_net"])
        self.optimizer.load_state_dict(state["optimizer"])
        return state["episode"]
