import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import os
from typing import Dict, Tuple, List
from src.agents.base import BaseAgent, CNNFeatureExtractor

class SarsaQNetwork(nn.Module):
    """Q-Function Approximation Q(s, a; w) for SARSA Control."""
    def __init__(self, action_dim: int = 7):
        super().__init__()
        self.feature_extractor = CNNFeatureExtractor(embed_dim=128)
        self.q_head = nn.Linear(128, action_dim)

    def forward(self, crop: torch.Tensor, bbox: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        embed = self.feature_extractor(crop, bbox, history)
        q_vals = self.q_head(embed)
        return q_vals

class SarsaAgent(BaseAgent):
    """
    On-Policy SARSA Agent with Function Approximation and Eligibility Traces SARSA(λ).
    Topics: On-policy control with approx + Eligibility Traces (22AIE401).
    """
    def __init__(self, action_dim: int = 7, lr: float = 1e-3, gamma: float = 0.95, trace_lambda: float = 0.0):
        super().__init__(action_dim=action_dim)
        self.gamma = gamma
        self.trace_lambda = trace_lambda  # lambda = 0.0 for standard SARSA, 0.7-0.9 for SARSA(lambda)
        
        self.q_net = SarsaQNetwork(action_dim=action_dim).to(self.device)
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)

        # Eligibility traces dictionary for model parameters
        self.eligibility_traces = {}
        if self.trace_lambda > 0:
            self.reset_traces()

    def reset_traces(self):
        """Resets eligibility trace vector for SARSA(lambda)."""
        self.eligibility_traces = {
            name: torch.zeros_like(param, device=self.device)
            for name, param in self.q_net.named_parameters()
        }

    def _prepare_obs(self, obs: Dict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        crop = torch.from_numpy(obs["crop"]).unsqueeze(0).to(self.device)
        bbox = torch.from_numpy(obs["bbox"]).unsqueeze(0).to(self.device)
        hist = torch.from_numpy(obs["history"]).unsqueeze(0).to(self.device)
        return crop, bbox, hist

    def select_action(self, obs: Dict, eval_mode: bool = False, epsilon: float = 0.1) -> int:
        if not eval_mode and np.random.rand() < epsilon:
            return np.random.randint(0, self.action_dim)

        self.q_net.eval()
        with torch.no_grad():
            crop, bbox, hist = self._prepare_obs(obs)
            q_vals = self.q_net(crop, bbox, hist)
            action = torch.argmax(q_vals, dim=-1).item()
        return action

    def train_step(self, obs: Dict, action: int, reward: float, next_obs: Dict, next_action: int, done: bool) -> float:
        """
        On-policy SARSA update step:
        TD Error delta = R + gamma * Q(s', a') - Q(s, a)
        Standard SARSA (lambda=0): w <- w + alpha * delta * grad Q(s, a)
        SARSA(lambda): e <- gamma * lambda * e + grad Q(s, a); w <- w + alpha * delta * e
        """
        self.q_net.train()
        crop, bbox, hist = self._prepare_obs(obs)
        n_crop, n_bbox, n_hist = self._prepare_obs(next_obs)

        q_vals = self.q_net(crop, bbox, hist)
        q_sa = q_vals[0, action]

        with torch.no_grad():
            if done:
                target_q = torch.tensor(reward, dtype=torch.float32, device=self.device)
            else:
                next_q_vals = self.q_net(n_crop, n_bbox, n_hist)
                target_q = reward + self.gamma * next_q_vals[0, next_action]

        delta = (target_q - q_sa).item()

        if self.trace_lambda > 0:
            # SARSA(lambda) trace update
            self.optimizer.zero_grad()
            q_sa.backward()
            with torch.no_grad():
                for name, param in self.q_net.named_parameters():
                    if param.grad is not None:
                        # Accumulating eligibility trace e = gamma*lambda*e + grad Q(s, a)
                        self.eligibility_traces[name] = (
                            self.gamma * self.trace_lambda * self.eligibility_traces[name] + param.grad
                        )
                        # Parameter update using trace
                        param.data += self.optimizer.param_groups[0]['lr'] * delta * self.eligibility_traces[name]
            loss_val = delta ** 2
        else:
            # Standard SARSA (lambda = 0)
            loss = F.mse_loss(q_sa, target_q)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            loss_val = loss.item()

        return loss_val

    def save_checkpoint(self, path: str, episode: int, extra_state: Dict = None):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        state = {
            "episode": episode,
            "q_net": self.q_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "extra_state": extra_state or {}
        }
        torch.save(state, path)

    def load_checkpoint(self, path: str) -> int:
        if not os.path.exists(path):
            return 0
        state = torch.load(path, map_location=self.device)
        self.q_net.load_state_dict(state["q_net"])
        self.optimizer.load_state_dict(state["optimizer"])
        return state["episode"]
