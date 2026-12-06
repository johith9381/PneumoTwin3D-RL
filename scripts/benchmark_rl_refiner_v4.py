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
from scipy import stats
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
from src.env.pneumo_loc_env_v3 import (
    PneumoLocEnvV3,
    mask_to_tight_bbox,
    unet_dominant_component_bbox,
    bbox_iou,
)
from src.agents.base import get_device


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class LocBackboneV3(nn.Module):
    def __init__(self, vec_dim: int = 20, embed_dim: int = 128):
        super().__init__()
        # Low-parameter spatial encoder (avoids overfitting on 600 training scans)
        self.conv = nn.Sequential(
            nn.Conv2d(4, 8, 5, stride=4, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),  # 8 * 16 = 128 spatial features
        )
        self.vec_fc = nn.Sequential(nn.Linear(vec_dim, 64), nn.LayerNorm(64), nn.ReLU())
        self.out = nn.Sequential(nn.Linear(128 + 64, embed_dim), nn.LayerNorm(embed_dim), nn.ReLU())

    def forward(self, crop: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        c = self.conv(crop).flatten(1)
        v = self.vec_fc(vec)
        return self.out(torch.cat([c, v], dim=-1))


class DuelingDQNNetV3(nn.Module):
    def __init__(self, n_actions: int = 11, vec_dim: int = 20):
        super().__init__()
        self.enc = LocBackboneV3(vec_dim=vec_dim, embed_dim=128)
        self.val = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        self.adv = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, n_actions))

    def forward(self, crop: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        e = self.enc(crop, vec)
        v = self.val(e)
        a = self.adv(e)
        return v + a - a.mean(dim=-1, keepdim=True)


class DuelingDQfDAgentV4:
    """
    Dueling Double-DQN + Deep Q-Learning from Demonstrations (DQfD margin loss)
    for 11-action active bounding-box refinement.
    """
    def __init__(self, device, n_actions: int = 11, vec_dim: int = 20, lr: float = 6e-4, gamma: float = 0.94):
        self.device = device
        self.n_actions = n_actions
        self.gamma = gamma
        self.policy_net = DuelingDQNNetV3(n_actions, vec_dim).to(device)
        self.target_net = DuelingDQNNetV3(n_actions, vec_dim).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.opt = optim.Adam(self.policy_net.parameters(), lr=lr, weight_decay=1e-5)
        self.demo_buf = deque(maxlen=8000)
        self.agent_buf = deque(maxlen=15000)
        self.steps = 0

    def select_action(self, obs, eval_mode: bool = False, epsilon: float = 0.05) -> int:
        if not eval_mode and np.random.rand() < epsilon:
            return int(np.random.randint(0, self.n_actions))
        self.policy_net.eval()
        with torch.no_grad():
            c = torch.from_numpy(obs["crop"]).unsqueeze(0).to(self.device)
            v = torch.from_numpy(obs["vec"]).unsqueeze(0).to(self.device)
            return int(self.policy_net(c, v).argmax(dim=-1).item())

    def store(self, obs, act, rew, next_obs, done, is_demo: bool = False):
        item = (obs["crop"], obs["vec"], act, rew, next_obs["crop"], next_obs["vec"], float(done), float(is_demo))
        if is_demo:
            self.demo_buf.append(item)
        else:
            self.agent_buf.append(item)

    def train_step(self, batch_size: int = 64):
        total_avail = len(self.demo_buf) + len(self.agent_buf)
        if total_avail < batch_size:
            return
        n_demo = min(len(self.demo_buf), batch_size // 2 if len(self.agent_buf) >= batch_size else batch_size)
        n_ag = batch_size - n_demo
        batch = []
        if n_demo > 0:
            batch.extend(random.sample(self.demo_buf, n_demo))
        if n_ag > 0:
            batch.extend(random.sample(self.agent_buf, n_ag))

        c, v, a, r, nc, nv, d, demo_flag = zip(*batch)
        c_t = torch.from_numpy(np.stack(c)).to(self.device)
        v_t = torch.from_numpy(np.stack(v)).to(self.device)
        nc_t = torch.from_numpy(np.stack(nc)).to(self.device)
        nv_t = torch.from_numpy(np.stack(nv)).to(self.device)
        a_t = torch.tensor(a, dtype=torch.long, device=self.device).unsqueeze(1)
        r_t = torch.tensor(r, dtype=torch.float32, device=self.device).unsqueeze(1)
        d_t = torch.tensor(d, dtype=torch.float32, device=self.device).unsqueeze(1)
        is_demo_t = torch.tensor(demo_flag, dtype=torch.float32, device=self.device)

        self.policy_net.train()
        q_all = self.policy_net(c_t, v_t)
        q_val = q_all.gather(1, a_t)
        with torch.no_grad():
            next_acts = self.policy_net(nc_t, nv_t).argmax(dim=1, keepdim=True)
            target_q = r_t + self.gamma * self.target_net(nc_t, nv_t).gather(1, next_acts) * (1.0 - d_t)

        td_loss = F.smooth_l1_loss(q_val, target_q)

        # Conservative Q-Learning (CQL) penalty + DQfD margin to prevent bad OOD box moves
        cql_penalty = (torch.logsumexp(q_all, dim=1, keepdim=True) - q_val).mean()
        if is_demo_t.sum() > 0:
            margin = torch.full_like(q_all, 0.25)
            margin.scatter_(1, a_t, 0.0)
            max_margin_q = (q_all + margin).max(dim=1, keepdim=True)[0]
            margin_loss = ((max_margin_q - q_val).squeeze(1) * is_demo_t).sum() / (is_demo_t.sum() + 1e-6)
        else:
            margin_loss = torch.tensor(0.0, device=self.device)

        loss = td_loss + 0.5 * cql_penalty + 1.2 * margin_loss
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 2.0)
        self.opt.step()

        self.steps += 1
        if self.steps % 120 == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())


class SarsaLinearApproxV3:
    def __init__(self, n_actions: int = 11, vec_dim: int = 20, lr: float = 0.025, gamma: float = 0.94, lam: float = 0.7):
        self.n_actions = n_actions
        self.lr = lr
        self.gamma = gamma
        self.lam = lam
        self.w = np.zeros((n_actions, vec_dim + 1), dtype=np.float32)
        self.e = np.zeros_like(self.w)

    def _feat(self, obs) -> np.ndarray:
        return np.concatenate([obs["vec"], [1.0]]).astype(np.float32)

    def select_action(self, obs, eval_mode: bool = False, epsilon: float = 0.08) -> int:
        if not eval_mode and np.random.rand() < epsilon:
            return int(np.random.randint(0, self.n_actions))
        phi = self._feat(obs)
        return int(np.argmax(self.w @ phi))

    def reset_traces(self):
        self.e.fill(0.0)

    def update(self, obs, act, rew, next_obs, next_act, done):
        phi = self._feat(obs)
        q_cur = float(self.w[act] @ phi)
        q_nxt = 0.0 if done else float(self.w[next_act] @ self._feat(next_obs))
        delta = rew + self.gamma * q_nxt - q_cur
        self.e *= self.gamma * self.lam
        self.e[act] += phi
        self.w += self.lr * delta * self.e
        self.w = np.clip(self.w, -10.0, 10.0)


class TD0StateAgentV3:
    def __init__(self, n_actions: int = 11, vec_dim: int = 20, lr: float = 0.03, gamma: float = 0.94):
        self.n_actions = n_actions
        self.lr = lr
        self.gamma = gamma
        self.w = np.zeros((n_actions, vec_dim + 1), dtype=np.float32)

    def _feat(self, obs) -> np.ndarray:
        return np.concatenate([obs["vec"], [1.0]]).astype(np.float32)

    def select_action(self, obs, eval_mode: bool = False, epsilon: float = 0.08) -> int:
        if not eval_mode and np.random.rand() < epsilon:
            return int(np.random.randint(0, self.n_actions))
        phi = self._feat(obs)
        return int(np.argmax(self.w @ phi))

    def update(self, obs, act, rew, next_obs, done):
        phi = self._feat(obs)
        q_cur = float(self.w[act] @ phi)
        q_nxt = 0.0 if done else float(np.max(self.w @ self._feat(next_obs)))
        self.w[act] += self.lr * (rew + self.gamma * q_nxt - q_cur) * phi
        self.w = np.clip(self.w, -10.0, 10.0)


class ReinforceAgentV3:
    def __init__(self, device, n_actions: int = 11, vec_dim: int = 20, lr: float = 4e-4, gamma: float = 0.94):
        self.device = device
        self.gamma = gamma
        self.net = nn.Sequential(
            nn.Linear(vec_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, n_actions),
        ).to(device)
        self.opt = optim.Adam(self.net.parameters(), lr=lr)
        self.log_probs, self.rewards = [], []

    def select_action(self, obs, eval_mode: bool = False) -> int:
        v = torch.from_numpy(obs["vec"]).unsqueeze(0).to(self.device)
        logits = self.net(v)
        if eval_mode:
            return int(logits.argmax(dim=-1).item())
        dist = torch.distributions.Categorical(logits=logits)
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


def prepare_samples(df_rows: pd.DataFrame, unet: MultiTaskUNet, device, is_nih_bbox: bool = False) -> List[Dict]:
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
            seg_f = torch.sigmoid(unet(torch.flip(t_in, dims=[3]))["seg_logit"])[0, 0].cpu().numpy()
        seg_avg = 0.5 * (seg_p + seg_f[:, ::-1])
        heat_256 = cv2.resize(seg_avg, (256, 256)).astype(np.float32)
        prior_bbox = unet_dominant_component_bbox(heat_256, thresh=0.32)

        samples.append({
            "img_256": img_256,
            "lung_256": lung_256,
            "heat_256": heat_256,
            "gt_bbox": gt_bbox,
            "prior_bbox": prior_bbox,
            "ImagePath": img_path,
        })
    return samples


def eval_agent(agent, samples: List[Dict], agent_name: str, is_random: bool = False):
    env = PneumoLocEnvV3(samples, max_steps=8)
    final_ious, best_ious, steps_list, returns, final_boxes = [], [], [], [], []
    for i in range(len(samples)):
        obs = env.reset(idx=i)
        done = False
        ep_ret = 0.0
        last_info = {}
        while not done:
            act = int(np.random.randint(0, 11)) if is_random else agent.select_action(obs, eval_mode=True)
            obs, r, done, info = env.step(act)
            ep_ret += r
            last_info = info
        final_ious.append(float(last_info.get("final_iou", 0.0)))
        best_ious.append(float(last_info.get("best_iou", 0.0)))
        steps_list.append(env.steps)
        returns.append(ep_ret)
        final_boxes.append(list(last_info.get("bbox", env.bbox)))

    arr = np.array(final_ious)
    metrics = {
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
    return metrics, arr, final_boxes


def main():
    t0 = time.time()
    set_seed(42)
    device = get_device()
    print(f"=== V4 U-NET-PRIOR 11-ACTION RL REFINER BENCHMARK ON {device} ===", flush=True)

    unet_ckpt = "checkpoints/expert_a_v3_384.pt"
    unet = MultiTaskUNet(in_channels=3, num_classes=1, pretrained=False).to(device)
    unet.load_state_dict(torch.load(unet_ckpt, map_location=device)["model_state_dict"])
    unet.eval()

    siim_df = scan_and_load_real_dataset()
    siim_tr, siim_va, siim_te = split_real_dataset(siim_df)
    tr_pos = siim_tr[siim_tr["HasPneumothorax"] == 1].sample(min(600, int((siim_tr["HasPneumothorax"] == 1).sum())), random_state=42)
    va_pos = siim_va[siim_va["HasPneumothorax"] == 1].sample(min(120, int((siim_va["HasPneumothorax"] == 1).sum())), random_state=42)
    te_pos = siim_te[siim_te["HasPneumothorax"] == 1].reset_index(drop=True)

    _, nih_bbox_df = load_nih_chestxray14("data/NIH-ChestXray14")
    nih_ptx_boxes = nih_bbox_df[nih_bbox_df["Finding Label"] == "Pneumothorax"].reset_index(drop=True)

    tr_samples = prepare_samples(tr_pos, unet, device, is_nih_bbox=False)
    va_samples = prepare_samples(va_pos, unet, device, is_nih_bbox=False)
    siim_te_samples = prepare_samples(te_pos, unet, device, is_nih_bbox=False)
    nih_te_samples = prepare_samples(nih_ptx_boxes, unet, device, is_nih_bbox=True)
    print(f"Prepared Samples -> Train:{len(tr_samples)}, Val:{len(va_samples)}, SIIM Test:{len(siim_te_samples)}, NIH External:{len(nih_te_samples)}", flush=True)

    env = PneumoLocEnvV3(tr_samples, max_steps=8)
    dqfd = DuelingDQfDAgentV4(device, n_actions=11, vec_dim=20, lr=4e-4)

    # Phase 1: Collect 600 oracle demonstration trajectories + risk-free Commit anchors
    for ep in range(len(tr_samples)):
        obs = env.reset(idx=ep)
        # Also store an explicit Commit anchor from initial state (reward = 0)
        dqfd.store(obs, PneumoLocEnvV3.ACTION_COMMIT_ROI, 0.0, obs, True, is_demo=False)
        done = False
        while not done:
            act = env.oracle_action()
            nobs, r, done, _ = env.step(act)
            dqfd.store(obs, act, r, nobs, done, is_demo=True)
            obs = nobs
    for _ in range(1500):
        dqfd.train_step(64)

    val_m0, _, _ = eval_agent(dqfd, va_samples, "ValCheck")
    best_val_iou = val_m0["Mean_Final_IoU"]
    torch.save({"policy_net": dqfd.policy_net.state_dict(), "n_actions": 11, "vec_dim": 20}, "checkpoints/dqn_loc_v4.pt")
    print(f"  [CQL-DQfD Pretrain] SIIM Val Mean IoU = {best_val_iou:.4f} (avg steps {val_m0['Avg_Steps']})", flush=True)

    # Phase 2: 600 conservative online Double-DQN episodes (low eps)
    for ep in range(1, 601):
        obs = env.reset()
        done = False
        eps = max(0.02, 0.08 - ep * (0.06 / 600))
        step_i = 0
        while not done:
            act = dqfd.select_action(obs, eval_mode=False, epsilon=eps)
            nobs, r, done, _ = env.step(act)
            dqfd.store(obs, act, r, nobs, done, is_demo=False)
            if step_i % 2 == 0:
                dqfd.train_step(64)
            obs = nobs
            step_i += 1
        if ep % 150 == 0:
            vm, _, _ = eval_agent(dqfd, va_samples, "ValCheck")
            print(f"  [CQL-DQfD Online Ep {ep}/600] SIIM Val IoU={vm['Mean_Final_IoU']:.4f} (steps={vm['Avg_Steps']})", flush=True)
            if vm["Mean_Final_IoU"] >= best_val_iou:
                best_val_iou = vm["Mean_Final_IoU"]
                torch.save({"policy_net": dqfd.policy_net.state_dict(), "n_actions": 11, "vec_dim": 20}, "checkpoints/dqn_loc_v4.pt")

    dqfd.policy_net.load_state_dict(torch.load("checkpoints/dqn_loc_v4.pt", map_location=device)["policy_net"])
    print(f"Loaded best Val checkpoint (Val IoU={best_val_iou:.4f}) -> checkpoints/dqn_loc_v4.pt", flush=True)

    # Baselines in identical PneumoLocEnvV3 environment
    sarsa = SarsaLinearApproxV3(n_actions=11, vec_dim=20)
    for ep in range(1, 1001):
        obs = env.reset()
        sarsa.reset_traces()
        eps = max(0.04, 0.35 - ep * (0.31 / 1000))
        act = sarsa.select_action(obs, epsilon=eps)
        done = False
        while not done:
            nobs, r, done, _ = env.step(act)
            nact = sarsa.select_action(nobs, epsilon=eps)
            sarsa.update(obs, act, r, nobs, nact, done)
            obs, act = nobs, nact

    td0 = TD0StateAgentV3(n_actions=11, vec_dim=20)
    for ep in range(1, 1001):
        obs = env.reset()
        eps = max(0.04, 0.35 - ep * (0.31 / 1000))
        done = False
        while not done:
            act = td0.select_action(obs, epsilon=eps)
            nobs, r, done, _ = env.step(act)
            td0.update(obs, act, r, nobs, done)
            obs = nobs

    reinforce = ReinforceAgentV3(device, n_actions=11, vec_dim=20)
    for ep in range(1, 1001):
        obs = env.reset()
        done = False
        while not done:
            act = reinforce.select_action(obs, eval_mode=False)
            nobs, r, done, _ = env.step(act)
            reinforce.rewards.append(r)
            obs = nobs
        reinforce.update_episode()

    rows_all = []
    siim_dqn_boxes = None
    nih_dqn_boxes = None

    for ds_label, ds_samples in [("SIIM-ACR Test Masks", siim_te_samples), ("NIH ChestX-ray14 External BBoxes", nih_te_samples)]:
        raw_unet_ious = []
        prior_ious = []
        for s in ds_samples:
            hm = (s["heat_256"] > 0.35).astype(np.uint8)
            ubox = mask_to_tight_bbox(hm) if np.sum(hm) > 15 else [0.20, 0.15, 0.60, 0.60]
            raw_unet_ious.append(bbox_iou(ubox, s["gt_bbox"]))
            prior_ious.append(bbox_iou(s["prior_bbox"], s["gt_bbox"]))

        raw_arr = np.array(raw_unet_ious)
        pri_arr = np.array(prior_ious)

        rows_all.append({
            "Dataset": ds_label,
            "Agent": "Raw U-Net Tight BBox (mask > 0.35)",
            "N_Boxes": len(ds_samples),
            "Mean_Final_IoU": round(float(np.mean(raw_arr)), 4),
            "Median_Final_IoU": round(float(np.median(raw_arr)), 4),
            "Mean_Best_IoU": round(float(np.mean(raw_arr)), 4),
            "Recall_IoU_0.25": round(float(np.mean(raw_arr >= 0.25)), 4),
            "Recall_IoU_0.50": round(float(np.mean(raw_arr >= 0.50)), 4),
            "Avg_Steps": 1.0,
            "Mean_Return": 0.0,
            "Wilcoxon_p_vs_RawUNet": 1.0,
        })
        rows_all.append({
            "Dataset": ds_label,
            "Agent": "U-Net Dominant Component Prior (Step 0)",
            "N_Boxes": len(ds_samples),
            "Mean_Final_IoU": round(float(np.mean(pri_arr)), 4),
            "Median_Final_IoU": round(float(np.median(pri_arr)), 4),
            "Mean_Best_IoU": round(float(np.mean(pri_arr)), 4),
            "Recall_IoU_0.25": round(float(np.mean(pri_arr >= 0.25)), 4),
            "Recall_IoU_0.50": round(float(np.mean(pri_arr >= 0.50)), 4),
            "Avg_Steps": 0.0,
            "Mean_Return": 0.0,
            "Wilcoxon_p_vs_RawUNet": round(float(stats.wilcoxon(pri_arr, raw_arr).pvalue), 5) if np.any(pri_arr != raw_arr) else 1.0,
        })

        for name, agent, is_rnd in [
            ("Random Refiner Policy", None, True),
            ("TD(0) Refiner", td0, False),
            ("SARSA(lambda) Refiner", sarsa, False),
            ("REINFORCE Refiner", reinforce, False),
            ("Guided Dueling Double-DQN Refiner (V4)", dqfd, False),
        ]:
            m, arr_iou, boxes = eval_agent(agent, ds_samples, name, is_random=is_rnd)
            m["Dataset"] = ds_label
            try:
                m["Wilcoxon_p_vs_RawUNet"] = round(float(stats.wilcoxon(arr_iou, raw_arr).pvalue), 6) if np.any(arr_iou != raw_arr) else 1.0
            except Exception:
                m["Wilcoxon_p_vs_RawUNet"] = 1.0
            rows_all.append(m)
            if "Double-DQN" in name:
                if ds_label.startswith("SIIM"):
                    siim_dqn_boxes = boxes
                else:
                    nih_dqn_boxes = boxes

    df_res = pd.DataFrame(rows_all)
    df_res.to_csv("results/rl_localization_benchmark_v4.csv", index=False)
    print("\n=== V4 ACTIVE RL REFINER BENCHMARK RESULTS ===")
    print(df_res[["Dataset", "Agent", "Mean_Final_IoU", "Median_Final_IoU", "Recall_IoU_0.25", "Recall_IoU_0.50", "Avg_Steps", "Wilcoxon_p_vs_RawUNet"]].to_string(index=False))

    # Gallery visualization
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for row_i, (title_p, samples_set, dqn_b) in enumerate([
        ("SIIM", siim_te_samples, siim_dqn_boxes),
        ("NIH-Ext", nih_te_samples, nih_dqn_boxes),
    ]):
        for col_i in range(4):
            idx = col_i * max(1, len(samples_set) // 5)
            s = samples_set[idx]
            ax = axes[row_i, col_i]
            ax.imshow(s["img_256"], cmap="gray")
            gx, gy, gw, gh = [v * 256 for v in s["gt_bbox"]]
            ux, uy, uw, uh = [v * 256 for v in mask_to_tight_bbox((s["heat_256"] > 0.35).astype(np.uint8))]
            dx, dy, dw, dh = [v * 256 for v in dqn_b[idx]]
            ax.add_patch(plt.Rectangle((gx, gy), gw, gh, fill=False, edgecolor="lime", lw=2, label="GT"))
            ax.add_patch(plt.Rectangle((ux, uy), uw, uh, fill=False, edgecolor="orange", lw=1.5, ls="--", label="U-Net"))
            ax.add_patch(plt.Rectangle((dx, dy), dw, dh, fill=False, edgecolor="cyan", lw=2.2, label="RL-V4"))
            iou_u = bbox_iou(mask_to_tight_bbox((s["heat_256"] > 0.35).astype(np.uint8)), s["gt_bbox"])
            iou_d = bbox_iou(dqn_b[idx], s["gt_bbox"])
            ax.set_title(f"{title_p} #{idx}\nU-Net:{iou_u:.2f} | RL-V4:{iou_d:.2f}", fontsize=9)
            ax.axis("off")
            if row_i == 0 and col_i == 0:
                ax.legend(loc="lower right", fontsize=7)
    plt.suptitle("V4 Active RL Refiner (Cyan) vs Raw U-Net Tight BBox (Orange) vs Ground Truth (Green)", fontweight="bold")
    plt.tight_layout()
    plt.savefig("results/rl_localization_gallery_v4.png", dpi=260)
    plt.close()
    print(f"Completed V4 RL Refiner Benchmark in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
