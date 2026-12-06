import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.distributions as distributions
import numpy as np
import os
from typing import Dict, Tuple, List
from src.agents.base import BaseAgent, CNNFeatureExtractor

class PolicyBaselineNetwork(nn.Module):
    """Actor-Critic Architecture for REINFORCE with State-Value Baseline."""
    def __init__(self, action_dim: int = 7):
        super().__init__()
        self.feature_extractor = CNNFeatureExtractor(embed_dim=128)
        self.actor_head = nn.Linear(128, action_dim) # Action logits
        self.critic_head = nn.Linear(128, 1)        # State-value baseline V(s)

    def forward(self, crop: torch.Tensor, bbox: torch.Tensor, history: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        embed = self.feature_extractor(crop, bbox, history)
        logits = self.actor_head(embed)
        val = self.critic_head(embed).squeeze(-1)
        return logits, val

class ReinforceAgent(BaseAgent):
    """
    Policy Gradient REINFORCE Agent with State-Value Baseline.
    Topic: Policy Gradient Methods (22AIE401).
    """
    def __init__(self, action_dim: int = 7, lr: float = 1e-3, gamma: float = 0.95):
        super().__init__(action_dim=action_dim)
        self.gamma = gamma
        self.net = PolicyBaselineNetwork(action_dim=action_dim).to(self.device)
        self.optimizer = optim.Adam(self.net.parameters(), lr=lr)

        # Episodic trajectory storage
        self.saved_log_probs = []
        self.saved_values = []
        self.rewards = []

    def _prepare_obs(self, obs: Dict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        crop = torch.from_numpy(obs["crop"]).unsqueeze(0).to(self.device)
        bbox = torch.from_numpy(obs["bbox"]).unsqueeze(0).to(self.device)
        hist = torch.from_numpy(obs["history"]).unsqueeze(0).to(self.device)
        return crop, bbox, hist

    def select_action(self, obs: Dict, eval_mode: bool = False, epsilon: float = 0.1) -> int:
        self.net.eval()
        crop, bbox, hist = self._prepare_obs(obs)
        with torch.no_grad():
            logits, val = self.net(crop, bbox, hist)
            probs = F.softmax(logits, dim=-1)
            dist = distributions.Categorical(probs)
            if eval_mode:
                action = torch.argmax(probs, dim=-1).item()
            else:
                action = dist.sample().item()
        return action

    def select_action_and_store(self, obs: Dict) -> int:
        self.net.train()
        crop, bbox, hist = self._prepare_obs(obs)
        logits, val = self.net(crop, bbox, hist)
        probs = F.softmax(logits, dim=-1)
        dist = distributions.Categorical(probs)
        action = dist.sample()

        self.saved_log_probs.append(dist.log_prob(action))
        self.saved_values.append(val)

        return action.item()

    def store_reward(self, r: float):
        self.rewards.append(r)

    def train_step(self) -> float:
        """Computes REINFORCE policy gradient with baseline update at end of episode."""
        return self.update_policy()

    def update_policy(self) -> float:
        """
        REINFORCE Policy Update:
        G_t = sum_{k=t}^T gamma^(k-t) * R_k
        Advantage A_t = G_t - V(s_t)
        Policy Loss = - sum_t log pi(a_t | s_t) * A_t
        Baseline Loss = sum_t (G_t - V(s_t))^2
        """
        if len(self.rewards) == 0:
            return 0.0

        # Compute discounted returns G_t
        returns = []
        G = 0.0
        for r in reversed(self.rewards):
            G = r + self.gamma * G
            returns.insert(0, G)

        returns = torch.tensor(returns, dtype=torch.float32, device=self.device)
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        policy_losses = []
        value_losses = []

        for log_prob, val, G_t in zip(self.saved_log_probs, self.saved_values, returns):
            advantage = G_t - val.item()
            policy_losses.append(-log_prob * advantage)
            value_losses.append(F.mse_loss(val, G_t.unsqueeze(0)))

        self.optimizer.zero_grad()
        loss = torch.stack(policy_losses).sum() + torch.stack(value_losses).sum()
        loss.backward()
        self.optimizer.step()

        # Clear trajectory buffers
        total_loss = loss.item()
        self.saved_log_probs.clear()
        self.saved_values.clear()
        self.rewards.clear()

        return total_loss

    def save_checkpoint(self, path: str, episode: int, extra_state: Dict = None):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        state = {
            "episode": episode,
            "net": self.net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "extra_state": extra_state or {}
        }
        torch.save(state, path)

    def load_checkpoint(self, path: str) -> int:
        if not os.path.exists(path):
            return 0
        state = torch.load(path, map_location=self.device)
        self.net.load_state_dict(state["net"])
        self.optimizer.load_state_dict(state["optimizer"])
        return state["episode"]
