import os
import sys
import time
import random
from collections import deque
from typing import Dict, List

os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from src.preprocessing.dataset import scan_and_load_real_dataset, split_real_dataset
from src.preprocessing.multi_cohort_dataset import load_nih_chestxray14
from src.preprocessing.pipeline import MedicalImagePreprocessor
from src.models.multi_task_unet import MultiTaskUNet
from src.env.pneumo_loc_env_v2 import PneumoLocEnvV2, mask_to_tight_bbox, bbox_iou
from src.agents.base import get_device


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class LocBackboneV2(nn.Module):
    def __init__(self, embed_dim: int = 128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.vec_fc = nn.Sequential(nn.Linear(12, 32), nn.ReLU())
        self.out = nn.Sequential(nn.Linear(64 * 4 * 4 + 32, embed_dim), nn.ReLU())

    def forward(self, crop: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        c = self.conv(crop).flatten(1)
        v = self.vec_fc(vec)
        return self.out(torch.cat([c, v], dim=-1))


class DuelingDQNNet(nn.Module):
    def __init__(self, n_actions: int = 9):
        super().__init__()
        self.enc = LocBackboneV2(128)
        self.val = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        self.adv = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, n_actions))

    def forward(self, crop: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        e = self.enc(crop, vec)
        v = self.val(e)
        a = self.adv(e)
        return v + a - a.mean(dim=-1, keepdim=True)


class DoubleDQNAgentV2:
    def __init__(self, device, n_actions: int = 9, lr: float = 5e-4, gamma: float = 0.95):
        self.device = device
        self.n_actions = n_actions
        self.gamma = gamma
        self.policy_net = DuelingDQNNet(n_actions).to(device)
        self.target_net = DuelingDQNNet(n_actions).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.opt = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.buf = deque(maxlen=20000)
        self.steps = 0

    def select_action(self, obs, eval_mode: bool = False, epsilon: float = 0.1) -> int:
        if not eval_mode and np.random.rand() < epsilon:
            return int(np.random.randint(0, self.n_actions))
        self.policy_net.eval()
        with torch.no_grad():
            c = torch.from_numpy(obs["crop"]).unsqueeze(0).to(self.device)
            v = torch.from_numpy(obs["vec"]).unsqueeze(0).to(self.device)
            return int(self.policy_net(c, v).argmax(dim=-1).item())

    def store(self, obs, act, rew, next_obs, done):
        self.buf.append((obs["crop"], obs["vec"], act, rew, next_obs["crop"], next_obs["vec"], float(done)))

    def train_step(self, batch_size: int = 64):
        if len(self.buf) < batch_size:
            return
        batch = random.sample(self.buf, batch_size)
        c = torch.from_numpy(np.array([b[0] for b in batch])).to(self.device)
        v = torch.from_numpy(np.array([b[1] for b in batch])).to(self.device)
        a = torch.tensor([b[2] for b in batch], dtype=torch.long, device=self.device).unsqueeze(-1)
        r = torch.tensor([b[3] for b in batch], dtype=torch.float32, device=self.device)
        nc = torch.from_numpy(np.array([b[4] for b in batch])).to(self.device)
        nv = torch.from_numpy(np.array([b[5] for b in batch])).to(self.device)
        d = torch.tensor([b[6] for b in batch], dtype=torch.float32, device=self.device)

        self.policy_net.train()
        q_cur = self.policy_net(c, v).gather(1, a).squeeze(-1)
        with torch.no_grad():
            next_acts = self.policy_net(nc, nv).argmax(dim=-1, keepdim=True)
            q_next = self.target_net(nc, nv).gather(1, next_acts).squeeze(-1)
            q_tgt = r + self.gamma * q_next * (1.0 - d)
        loss = F.smooth_l1_loss(q_cur, q_tgt)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.steps += 1
        if self.steps % 150 == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())


class SarsaLinearApproxAgent:
    def __init__(self, n_actions: int = 9, lr: float = 0.02, gamma: float = 0.95, lam: float = 0.7):
        self.n_actions, self.lr, self.gamma, self.lam = n_actions, lr, gamma, lam
        self.w = np.zeros((n_actions, 15), dtype=np.float32)
        self.e = np.zeros((n_actions, 15), dtype=np.float32)

    def _feat(self, obs):
        c = obs["crop"]
        return np.concatenate([obs["vec"], np.array([1.0, float(np.mean(c[0])), float(np.mean(c[2]))], dtype=np.float32)])

    def reset_traces(self):
        self.e.fill(0.0)

    def select_action(self, obs, eval_mode: bool = False, epsilon: float = 0.1) -> int:
        if not eval_mode and np.random.rand() < epsilon:
            return int(np.random.randint(0, self.n_actions))
        return int(np.argmax(self.w @ self._feat(obs)))

    def update(self, obs, a, r, next_obs, next_a, done):
        f = self._feat(obs)
        q_cur = float(self.w[a] @ f)
        q_nxt = 0.0 if done else float(self.w[next_a] @ self._feat(next_obs))
        td = r + self.gamma * q_nxt - q_cur
        self.e *= self.gamma * self.lam
        self.e[a] += f
        self.w += self.lr * np.clip(td, -5.0, 5.0) * self.e


class TD0StateAgent:
    def __init__(self, n_actions: int = 9, lr: float = 0.02, gamma: float = 0.95):
        self.n_actions, self.lr, self.gamma = n_actions, lr, gamma
        self.w = np.zeros(15, dtype=np.float32)
        self.action_q = np.zeros((n_actions, 15), dtype=np.float32)

    def _feat(self, obs):
        c = obs["crop"]
        return np.concatenate([obs["vec"], np.array([1.0, float(np.mean(c[0])), float(np.mean(c[2]))], dtype=np.float32)])

    def select_action(self, obs, eval_mode: bool = False, epsilon: float = 0.1) -> int:
        if not eval_mode and np.random.rand() < epsilon:
            return int(np.random.randint(0, self.n_actions))
        return int(np.argmax(self.action_q @ self._feat(obs)))

    def update(self, obs, a, r, next_obs, done):
        f, fn = self._feat(obs), self._feat(next_obs)
        v_cur, v_nxt = float(self.w @ f), 0.0 if done else float(self.w @ fn)
        td = r + self.gamma * v_nxt - v_cur
        self.w += self.lr * np.clip(td, -5.0, 5.0) * f
        self.action_q[a] += self.lr * np.clip((r + self.gamma * v_nxt) - float(self.action_q[a] @ f), -5.0, 5.0) * f


class ReinforceAgentV2:
    def __init__(self, device, n_actions: int = 9, lr: float = 4e-4, gamma: float = 0.95):
        self.device = device
        self.gamma = gamma
        self.enc = LocBackboneV2(128).to(device)
        self.pi = nn.Linear(128, n_actions).to(device)
        self.opt = optim.Adam(list(self.enc.parameters()) + list(self.pi.parameters()), lr=lr)
        self.log_probs, self.rewards = [], []

    def select_action(self, obs, eval_mode: bool = False) -> int:
        c = torch.from_numpy(obs["crop"]).unsqueeze(0).to(self.device)
        v = torch.from_numpy(obs["vec"]).unsqueeze(0).to(self.device)
        if eval_mode:
            self.enc.eval(); self.pi.eval()
            with torch.no_grad():
                return int(self.pi(self.enc(c, v)).argmax(dim=-1).item())
        self.enc.train(); self.pi.train()
        dist = torch.distributions.Categorical(logits=self.pi(self.enc(c, v)))
        act = dist.sample()
        self.log_probs.append(dist.log_prob(act))
        return int(act.item())

    def update_episode(self):
        if not self.rewards:
            return
        R, rets = 0.0, []
        for r in reversed(self.rewards):
            R = r + self.gamma * R
            rets.insert(0, R)
        rets_t = torch.tensor(rets, dtype=torch.float32, device=self.device)
        if len(rets_t) > 1:
            rets_t = (rets_t - rets_t.mean()) / (rets_t.std() + 1e-6)
        loss = -torch.stack(self.log_probs) * rets_t
        self.opt.zero_grad()
        loss.sum().backward()
        self.opt.step()
        self.log_probs.clear()
        self.rewards.clear()


def prepare_rl_samples(df_rows: pd.DataFrame, unet: MultiTaskUNet, device, is_nih_bbox: bool = False) -> List[Dict]:
    prep = MedicalImagePreprocessor(clahe_clip_limit=2.5)
    unet.eval()
    samples = []
    for _, row in df_rows.iterrows():
        img_path = row["ImagePath"]
        raw = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if raw is None:
            continue
        img_256 = prep.step2_contrast_enhancement(cv2.resize(raw, (256, 256)))
        lung_256, _ = prep.step3_lung_segmentation(img_256)

        if is_nih_bbox:
            gt_bbox = [float(row["norm_x"]), float(row["norm_y"]), float(row["norm_w"]), float(row["norm_h"])]
        else:
            mp = row.get("MaskPath", "")
            if not mp or not os.path.exists(mp):
                continue
            m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
            if m is None or np.sum(m > 127) < 10:
                continue
            gt_bbox = mask_to_tight_bbox(cv2.resize(m, (256, 256)))

        img_384 = prep.step2_contrast_enhancement(cv2.resize(raw, (384, 384)))
        img_n = (img_384.astype(np.float32) / 255.0 - 0.5) / 0.5
        t_in = torch.from_numpy(np.repeat(img_n[None, None, :, :], 3, axis=1)).to(device)
        with torch.no_grad():
            seg_p = torch.sigmoid(unet(t_in)["seg_logit"])[0, 0].cpu().numpy()
        heat_256 = cv2.resize(seg_p, (256, 256)).astype(np.float32)

        samples.append({
            "img_256": img_256,
            "lung_256": lung_256,
            "heat_256": heat_256,
            "gt_bbox": gt_bbox,
            "init_bbox": [0.10, 0.10, 0.80, 0.80],
            "ImagePath": img_path,
        })
    return samples


def evaluate_rl_agent(agent, samples: List[Dict], agent_name: str, is_random: bool = False) -> Dict[str, float]:
    env = PneumoLocEnvV2(samples, max_steps=20)
    final_ious, best_ious, steps_list, returns = [], [], [], []
    for i in range(len(samples)):
        obs = env.reset(idx=i)
        done = False
        ep_ret = 0.0
        last_info = {}
        while not done:
            act = int(np.random.randint(0, 9)) if is_random else agent.select_action(obs, eval_mode=True)
            obs, r, done, info = env.step(act)
            ep_ret += r
            last_info = info
        final_ious.append(float(last_info.get("final_iou", 0.0)))
        best_ious.append(float(last_info.get("best_iou", 0.0)))
        steps_list.append(env.steps)
        returns.append(ep_ret)

    arr = np.array(final_ious)
    return {
        "Agent": agent_name,
        "N_Boxes": len(samples),
        "Mean_Final_IoU": round(float(np.mean(arr)), 4),
        "Median_Final_IoU": round(float(np.median(arr)), 4),
        "Mean_Best_IoU": round(float(np.mean(best_ious)), 4),
        "Recall_IoU_0.25": round(float(np.mean(arr >= 0.25)), 4),
        "Recall_IoU_0.50": round(float(np.mean(arr >= 0.50)), 4),
        "Avg_Steps": round(float(np.mean(steps_list)), 2),
        "Mean_Return": round(float(np.mean(returns)), 3),
    }


def main():
    t0 = time.time()
    set_seed(42)
    device = get_device()
    print(f"=== RL BOX LOCALIZATION BENCHMARK V3 (9-ACTION + 1024-FIXED NIH BBOXES) ON {device} ===", flush=True)

    unet_ckpt = "checkpoints/expert_a_v3_384.pt" if os.path.exists("checkpoints/expert_a_v3_384.pt") else "checkpoints/expert_a_v2_384.pt"
    unet = MultiTaskUNet(in_channels=3, num_classes=1, pretrained=False).to(device)
    unet.load_state_dict(torch.load(unet_ckpt, map_location=device)["model_state_dict"])
    unet.eval()

    siim_df = scan_and_load_real_dataset()
    siim_tr, _, siim_te = split_real_dataset(siim_df)
    tr_pos = siim_tr[siim_tr["HasPneumothorax"] == 1].sample(min(600, int((siim_tr["HasPneumothorax"] == 1).sum())), random_state=42)
    te_pos = siim_te[siim_te["HasPneumothorax"] == 1].reset_index(drop=True)

    _, nih_bbox_df = load_nih_chestxray14("data/NIH-ChestXray14")
    nih_ptx_boxes = nih_bbox_df[nih_bbox_df["Finding Label"] == "Pneumothorax"].reset_index(drop=True)

    tr_samples = prepare_rl_samples(tr_pos, unet, device, is_nih_bbox=False)
    siim_te_samples = prepare_rl_samples(te_pos, unet, device, is_nih_bbox=False)
    nih_te_samples = prepare_rl_samples(nih_ptx_boxes, unet, device, is_nih_bbox=True)
    print(f"RL Samples Ready -> Train:{len(tr_samples)}, SIIM Test:{len(siim_te_samples)}, NIH External BBoxes:{len(nih_te_samples)}", flush=True)

    env = PneumoLocEnvV2(tr_samples, max_steps=20)

    # 1. Double-DQN (1,800 episodes)
    dqn = DoubleDQNAgentV2(device, n_actions=9)
    for ep in range(1, 1801):
        obs = env.reset()
        done = False
        eps = max(0.05, 0.70 - ep * (0.65 / 1800))
        while not done:
            act = dqn.select_action(obs, eval_mode=False, epsilon=eps)
            nobs, r, done, _ = env.step(act)
            dqn.store(obs, act, r, nobs, done)
            dqn.train_step(64)
            obs = nobs
    torch.save({"policy_net": dqn.policy_net.state_dict(), "n_actions": 9}, "checkpoints/dqn_loc_v3.pt")
    print("Trained Double-DQN v3 (9-action) -> checkpoints/dqn_loc_v3.pt", flush=True)

    # 2. SARSA(lambda) (1,200 episodes)
    sarsa = SarsaLinearApproxAgent(n_actions=9)
    for ep in range(1, 1201):
        obs = env.reset()
        sarsa.reset_traces()
        eps = max(0.05, 0.50 - ep * (0.45 / 1200))
        act = sarsa.select_action(obs, epsilon=eps)
        done = False
        while not done:
            nobs, r, done, _ = env.step(act)
            nact = sarsa.select_action(nobs, epsilon=eps)
            sarsa.update(obs, act, r, nobs, nact, done)
            obs, act = nobs, nact

    # 3. TD(0) (1,200 episodes)
    td0 = TD0StateAgent(n_actions=9)
    for ep in range(1, 1201):
        obs = env.reset()
        eps = max(0.05, 0.50 - ep * (0.45 / 1200))
        done = False
        while not done:
            act = td0.select_action(obs, epsilon=eps)
            nobs, r, done, _ = env.step(act)
            td0.update(obs, act, r, nobs, done)
            obs = nobs

    # 4. REINFORCE (1,200 episodes)
    reinforce = ReinforceAgentV2(device, n_actions=9)
    for ep in range(1, 1201):
        obs = env.reset()
        done = False
        while not done:
            act = reinforce.select_action(obs, eval_mode=False)
            nobs, r, done, _ = env.step(act)
            reinforce.rewards.append(r)
            obs = nobs
        reinforce.update_episode()

    rows_all = []
    for ds_label, ds_samples in [("SIIM-ACR Test Masks", siim_te_samples), ("NIH ChestX-ray14 External BBoxes", nih_te_samples)]:
        for name, agent, is_rnd in [
            ("Random Policy Baseline", None, True),
            ("TD(0) State Lookahead", td0, False),
            ("SARSA(lambda) Traces", sarsa, False),
            ("REINFORCE Policy Gradient", reinforce, False),
            ("Double-DQN (Dueling 9-Action V3)", dqn, False),
        ]:
            m = evaluate_rl_agent(agent, ds_samples, name, is_random=is_rnd)
            m["Dataset"] = ds_label
            rows_all.append(m)

        unet_ious = []
        for s in ds_samples:
            hm = (s["heat_256"] > 0.35).astype(np.uint8)
            ubox = mask_to_tight_bbox(hm) if np.sum(hm) > 15 else [0.15, 0.15, 0.70, 0.70]
            unet_ious.append(bbox_iou(ubox, s["gt_bbox"]))
        u_arr = np.array(unet_ious)
        rows_all.append({
            "Dataset": ds_label,
            "Agent": "U-Net Mask Tight BBox (Non-RL Reference)",
            "N_Boxes": len(ds_samples),
            "Mean_Final_IoU": round(float(np.mean(u_arr)), 4),
            "Median_Final_IoU": round(float(np.median(u_arr)), 4),
            "Mean_Best_IoU": round(float(np.mean(u_arr)), 4),
            "Recall_IoU_0.25": round(float(np.mean(u_arr >= 0.25)), 4),
            "Recall_IoU_0.50": round(float(np.mean(u_arr >= 0.50)), 4),
            "Avg_Steps": 1.0,
            "Mean_Return": 0.0,
        })

    df_rl = pd.DataFrame(rows_all)
    df_rl.to_csv("results/rl_localization_benchmark_v3.csv", index=False)
    print("\n=== RL BOX LOCALIZATION BENCHMARK RESULTS (SIIM + NIH EXTERNAL BBOXES) ===")
    print(df_rl[["Dataset", "Agent", "N_Boxes", "Mean_Final_IoU", "Recall_IoU_0.25", "Recall_IoU_0.50", "Avg_Steps"]].to_string(index=False))

    # Gallery
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    env_vis_siim = PneumoLocEnvV2(siim_te_samples, max_steps=20)
    env_vis_nih = PneumoLocEnvV2(nih_te_samples, max_steps=20)
    for col in range(4):
        for r_idx, (env_v, smp_list, title_pref) in enumerate([
            (env_vis_siim, siim_te_samples, "SIIM Test"),
            (env_vis_nih, nih_te_samples, "NIH Ext BBox"),
        ]):
            idx = col * max(1, len(smp_list) // 5)
            obs = env_v.reset(idx=idx)
            done = False
            while not done:
                act = dqn.select_action(obs, eval_mode=True)
                obs, _, done, info = env_v.step(act)
            ax = axes[r_idx, col]
            vis = cv2.cvtColor(smp_list[idx]["img_256"], cv2.COLOR_GRAY2RGB)
            gx, gy, gw, gh = [int(v * 256) for v in smp_list[idx]["gt_bbox"]]
            px, py, pw, ph = [int(v * 256) for v in info["bbox"]]
            cv2.rectangle(vis, (gx, gy), (gx + gw, gy + gh), (16, 185, 129), 2)
            cv2.rectangle(vis, (px, py), (px + pw, py + ph), (34, 211, 238), 2)
            ax.imshow(vis)
            ax.set_title(f"{title_pref} | IoU={info['final_iou']:.2f} ({env_v.steps} steps)", fontsize=9.5, fontweight="bold")
            ax.axis("off")

    plt.suptitle("9-Action RL Double-DQN Localization vs. Radiologist Ground-Truth (Green=GT, Cyan=Double-DQN)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("results/rl_localization_gallery_v3.png", dpi=250)
    plt.close()
    print(f"Completed RL Benchmark in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
