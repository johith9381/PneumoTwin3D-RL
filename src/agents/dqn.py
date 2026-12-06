import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
import os
from collections import deque
from typing import Dict, Tuple, List
from src.agents.base import BaseAgent, CNNFeatureExtractor

class ReplayBuffer:
    """Experience Replay Buffer for Off-Policy DQN."""
    def __init__(self, capacity: int = 5000):
        self.buffer = deque(maxlen=capacity)

    def push(self, obs: Dict, action: int, reward: float, next_obs: Dict, done: bool):
        self.buffer.append((obs, action, reward, next_obs, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        crops = np.array([b[0]["crop"] for b in batch])
        bboxes = np.array([b[0]["bbox"] for b in batch])
        histories = np.array([b[0]["history"] for b in batch])

        actions = np.array([b[1] for b in batch], dtype=np.int64)
        rewards = np.array([b[2] for b in batch], dtype=np.float32)

        next_crops = np.array([b[3]["crop"] for b in batch])
        next_bboxes = np.array([b[3]["bbox"] for b in batch])
        next_histories = np.array([b[3]["history"] for b in batch])

        dones = np.array([b[4] for b in batch], dtype=np.float32)

        return (crops, bboxes, histories), actions, rewards, (next_crops, next_bboxes, next_histories), dones

    def __len__(self):
        return len(self.buffer)

class DQNetwork(nn.Module):
    def __init__(self, action_dim: int = 7):
        super().__init__()
        self.feature_extractor = CNNFeatureExtractor(embed_dim=128)
        self.q_head = nn.Linear(128, action_dim)

    def forward(self, crop: torch.Tensor, bbox: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        embed = self.feature_extractor(crop, bbox, history)
        return self.q_head(embed)

class DQNAgent(BaseAgent):
    """
    Off-Policy Deep Q-Network Agent with Experience Replay & Target Network.
    Topic: Off-policy methods with approximation (22AIE401).
    """
    def __init__(self, action_dim: int = 7, lr: float = 1e-3, gamma: float = 0.95, buffer_capacity: int = 5000, target_update_freq: int = 200):
        super().__init__(action_dim=action_dim)
        self.gamma = gamma
        self.target_update_freq = target_update_freq
        self.train_step_count = 0

        self.policy_net = DQNetwork(action_dim=action_dim).to(self.device)
        self.target_net = DQNetwork(action_dim=action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)

    def _prepare_obs(self, obs: Dict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        crop = torch.from_numpy(obs["crop"]).unsqueeze(0).to(self.device)
        bbox = torch.from_numpy(obs["bbox"]).unsqueeze(0).to(self.device)
        hist = torch.from_numpy(obs["history"]).unsqueeze(0).to(self.device)
        return crop, bbox, hist

    def select_action(self, obs: Dict, eval_mode: bool = False, epsilon: float = 0.1) -> int:
        if not eval_mode and np.random.rand() < epsilon:
            return np.random.randint(0, self.action_dim)

        self.policy_net.eval()
        with torch.no_grad():
            crop, bbox, hist = self._prepare_obs(obs)
            q_vals = self.policy_net(crop, bbox, hist)
            action = torch.argmax(q_vals, dim=-1).item()
        return action

    def store_transition(self, obs: Dict, action: int, reward: float, next_obs: Dict, done: bool):
        self.replay_buffer.push(obs, action, reward, next_obs, done)

    def train_step(self, batch_size: int = 32) -> float:
        if len(self.replay_buffer) < batch_size:
            return 0.0

        self.policy_net.train()
        (crops, bboxes, hists), actions, rewards, (n_crops, n_bboxes, n_hists), dones = self.replay_buffer.sample(batch_size)

        t_crops = torch.from_numpy(crops).to(self.device)
        t_bboxes = torch.from_numpy(bboxes).to(self.device)
        t_hists = torch.from_numpy(hists).to(self.device)

        t_actions = torch.from_numpy(actions).unsqueeze(-1).to(self.device)
        t_rewards = torch.from_numpy(rewards).to(self.device)

        tn_crops = torch.from_numpy(n_crops).to(self.device)
        tn_bboxes = torch.from_numpy(n_bboxes).to(self.device)
        tn_hists = torch.from_numpy(n_hists).to(self.device)

        t_dones = torch.from_numpy(dones).to(self.device)

        current_q = self.policy_net(t_crops, t_bboxes, t_hists).gather(1, t_actions).squeeze(-1)

        with torch.no_grad():
            max_next_q = self.target_net(tn_crops, tn_bboxes, tn_hists).max(1)[0]
            target_q = t_rewards + self.gamma * max_next_q * (1.0 - t_dones)

        loss = F.mse_loss(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.train_step_count += 1
        if self.train_step_count % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return loss.item()

    def save_checkpoint(self, path: str, episode: int, extra_state: Dict = None):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        state = {
            "episode": episode,
            "policy_net": self.policy_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "extra_state": extra_state or {}
        }
        torch.save(state, path)

    def load_checkpoint(self, path: str) -> int:
        if not os.path.exists(path):
            return 0
        state = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(state["policy_net"])
        self.target_net.load_state_dict(state["target_net"])
        self.optimizer.load_state_dict(state["optimizer"])
        return state["episode"]
