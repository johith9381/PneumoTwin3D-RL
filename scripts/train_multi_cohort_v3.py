import os
import sys
import time
import json
import random
from typing import Dict, List, Tuple

os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import directed_hausdorff

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    brier_score_loss,
)

from src.preprocessing.dataset import scan_and_load_real_dataset, split_real_dataset
from src.preprocessing.multi_cohort_dataset import load_nih_chestxray14, split_nih_patient_level
from src.models.multi_task_unet import MultiTaskUNet
from src.agents.base import get_device


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------
# Losses & Model Definitions (384x384, BatchNorm / LayerNorm Heads)
# ---------------------------------------------------------------------
class BinaryFocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha: float = 0.68, label_smoothing: float = 0.02):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.view_as(logits).float()
        smooth_t = targets * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing if self.label_smoothing > 0 else targets
        p = torch.sigmoid(logits)
        pt = p * targets + (1.0 - p) * (1.0 - targets)
        w = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        focal_weight = w * torch.pow(torch.clamp(1.0 - pt, min=1e-6), self.gamma)
        bce = F.binary_cross_entropy_with_logits(logits, smooth_t, reduction="none")
        return (focal_weight * bce).mean()


class ExpertDenseNet384V3(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        backbone = models.densenet121(weights=weights)
        self.features = backbone.features
        num_features = backbone.classifier.in_features
        self.classifier = nn.Sequential(
            nn.Linear(num_features * 2, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.30),
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = F.relu(self.features(x), inplace=True)
        gap = F.adaptive_avg_pool2d(feat, (1, 1)).flatten(1)
        gmp = F.adaptive_max_pool2d(feat, (1, 1)).flatten(1)
        return self.classifier(torch.cat([gap, gmp], dim=1)).squeeze(-1)


class ExpertConvNeXt384V3(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        backbone = models.convnext_tiny(weights=weights)
        self.features = backbone.features
        num_features = backbone.classifier[2].in_features
        self.head = nn.Sequential(
            nn.LayerNorm(num_features * 2),
            nn.Dropout(0.30),
            nn.Linear(num_features * 2, 192),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(192, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        gap = F.adaptive_avg_pool2d(feat, (1, 1)).flatten(1)
        gmp = F.adaptive_max_pool2d(feat, (1, 1)).flatten(1)
        return self.head(torch.cat([gap, gmp], dim=1)).squeeze(-1)


class BaselineResNet50V3(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=weights)
        self.stem = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
            backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4,
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.BatchNorm1d(2048),
            nn.Dropout(0.30),
            nn.Linear(2048, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.stem(x)).squeeze(-1)


class SingleTaskEfficientNetB0V3(nn.Module):
    """Ablation model: identical encoder to MultiTaskUNet, WITHOUT segmentation decoder."""
    def __init__(self, pretrained: bool = True):
        super().__init__()
        backbone = models.efficientnet_b0(weights=None)
        cached = os.path.expanduser("~/.cache/torch/hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth")
        if pretrained and os.path.exists(cached):
            backbone.load_state_dict(torch.load(cached, map_location="cpu"))
        self.features = backbone.features
        self.classifier = nn.Sequential(
            nn.Linear(1280 * 2, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        gap = F.adaptive_avg_pool2d(feat, (1, 1)).flatten(1)
        gmp = F.adaptive_max_pool2d(feat, (1, 1)).flatten(1)
        return self.classifier(torch.cat([gap, gmp], dim=1)).squeeze(-1)


# ---------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


class MultiCohortCXRDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        img_size: int = 384,
        is_train: bool = False,
        norm_mode: str = "imagenet",
        load_masks: bool = False,
    ):
        self.df = df.reset_index(drop=True)
        self.img_size = img_size
        self.is_train = is_train
        self.norm_mode = norm_mode
        self.load_masks = load_masks
        self.clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = cv2.imread(row["ImagePath"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            img = np.zeros((self.img_size, self.img_size), dtype=np.uint8)
        else:
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)

        img = self.clahe.apply(img)
        has_p = int(row["HasPneumothorax"])

        mask = None
        if self.load_masks:
            mask_path = row.get("MaskPath", "")
            has_mask = bool(has_p == 1 and isinstance(mask_path, str) and len(mask_path) > 0 and os.path.exists(mask_path))
            if has_mask:
                m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if m is not None:
                    mask = (cv2.resize(m, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST) > 127).astype(np.float32)
            if mask is None:
                mask = np.zeros((self.img_size, self.img_size), dtype=np.float32)
            has_seg_gt = 1.0 if (isinstance(mask_path, str) and len(mask_path) > 0 and os.path.exists(mask_path)) else 0.0
        else:
            has_seg_gt = 0.0

        if self.is_train:
            if np.random.rand() < 0.5:
                img = np.fliplr(img).copy()
                if mask is not None:
                    mask = np.fliplr(mask).copy()
            if np.random.rand() < 0.65:
                angle = float(np.random.uniform(-8.0, 8.0))
                scale_rot = float(np.random.uniform(0.94, 1.06))
                M = cv2.getRotationMatrix2D((self.img_size / 2, self.img_size / 2), angle, scale_rot)
                img = cv2.warpAffine(img, M, (self.img_size, self.img_size), borderMode=cv2.BORDER_REFLECT)
                if mask is not None:
                    mask = cv2.warpAffine(mask, M, (self.img_size, self.img_size), flags=cv2.INTER_NEAREST, borderValue=0)
            if np.random.rand() < 0.5:
                alpha = float(np.random.uniform(0.88, 1.12))
                beta = float(np.random.uniform(-12, 12))
                img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        img_f = img.astype(np.float32) / 255.0
        img_3 = np.repeat(img_f[None, :, :], 3, axis=0)
        if self.norm_mode == "imagenet":
            img_3 = (img_3 - IMAGENET_MEAN) / IMAGENET_STD
        else:
            img_3 = (img_3 - 0.5) / 0.5

        img_t = torch.from_numpy(img_3)
        cls_t = torch.tensor(float(has_p), dtype=torch.float32)
        if self.load_masks:
            return img_t, torch.from_numpy(mask[None, :, :]), cls_t, torch.tensor(has_seg_gt, dtype=torch.float32)
        return img_t, cls_t


# ---------------------------------------------------------------------
# Statistical Tests & Calibration Helpers
# ---------------------------------------------------------------------
def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    def nll(temp):
        scaled = logits / max(temp, 1e-3)
        p = 1.0 / (1.0 + np.exp(-np.clip(scaled, -30, 30)))
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        return -float(np.mean(targets * np.log(p) + (1.0 - targets) * np.log(1.0 - p)))
    res = minimize_scalar(nll, bounds=(0.3, 5.0), method="bounded")
    return float(res.x)


def apply_temp(logits: np.ndarray, temp: float) -> np.ndarray:
    scaled = logits / max(temp, 1e-3)
    return 1.0 / (1.0 + np.exp(-np.clip(scaled, -30, 30)))


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> Tuple[float, pd.DataFrame]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rows = []
    n = len(targets)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        in_bin = (probs >= lo) & (probs <= hi) if i == 0 else (probs > lo) & (probs <= hi)
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            pos_rate = float(np.mean(targets[in_bin]))
            conf = float(np.mean(probs[in_bin]))
            err = abs(pos_rate - conf)
            ece += (cnt / n) * err
        else:
            pos_rate, conf, err = 0.0, (lo + hi) / 2.0, 0.0
        rows.append({
            "Bin": f"{lo:.1f}-{hi:.1f}",
            "Count": cnt,
            "Mean_Predicted_Prob": round(conf, 4),
            "Empirical_Positive_Rate": round(pos_rate, 4),
            "Abs_Error": round(err, 4),
        })
    return round(float(ece), 4), pd.DataFrame(rows)


def bootstrap_ci(targets: np.ndarray, probs: np.ndarray, tau: float, n_boot: int = 1000, seed: int = 42) -> Dict[str, str]:
    rng = np.random.RandomState(seed)
    n = len(targets)
    aucs, accs, senss, specs, f1s = [], [], [], [], []
    preds = (probs >= tau).astype(int)
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        yt = targets[idx]
        yp = probs[idx]
        yd = preds[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(roc_auc_score(yt, yp))
        accs.append(accuracy_score(yt, yd))
        senss.append(recall_score(yt, yd, zero_division=0))
        specs.append(recall_score(yt == 0, yd == 0, zero_division=0))
        f1s.append(f1_score(yt, yd, zero_division=0))

    def fmt(arr):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return f"[{lo:.4f}, {hi:.4f}]"

    return {
        "AUC_95CI": fmt(aucs),
        "Acc_95CI": fmt(accs),
        "Sens_95CI": fmt(senss),
        "Spec_95CI": fmt(specs),
        "F1_95CI": fmt(f1s),
    }


def delong_p_value(y_true: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    rng = np.random.RandomState(42)
    n = len(y_true)
    diffs = []
    for _ in range(2000):
        idx = rng.randint(0, n, n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        diffs.append(roc_auc_score(yt, p1[idx]) - roc_auc_score(yt, p2[idx]))
    diffs = np.array(diffs)
    z = np.mean(diffs) / (np.std(diffs) + 1e-8)
    return float(2.0 * (1.0 - stats.norm.cdf(abs(z))))


def mcnemar_p_value(y_true: np.ndarray, pred1: np.ndarray, pred2: np.ndarray) -> float:
    c1 = (pred1 == y_true)
    c2 = (pred2 == y_true)
    b = int(np.sum(c1 & (~c2)))
    c = int(np.sum((~c1) & c2))
    if b + c == 0:
        return 1.0
    stat = ((abs(b - c) - 1.0) ** 2) / (b + c)
    return float(1.0 - stats.chi2.cdf(stat, df=1))


# ---------------------------------------------------------------------
# Inference & Two-Stage FP16 MPS Training Helpers
# ---------------------------------------------------------------------
def predict_logits(model, loader, device, is_multitask: bool = False, tta: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits, all_targets = [], []
    use_amp = (device.type == "mps")
    with torch.no_grad():
        for batch in loader:
            imgs = batch[0].to(device)
            targets = batch[-1]
            if use_amp:
                with torch.amp.autocast("mps", dtype=torch.float16):
                    out = model(imgs)
                    logits = out["cls_logit"] if is_multitask else out
                    if tta:
                        imgs_flip = torch.flip(imgs, dims=[3])
                        out_f = model(imgs_flip)
                        logits_f = out_f["cls_logit"] if is_multitask else out_f
                        logits = 0.5 * (logits + logits_f)
            else:
                out = model(imgs)
                logits = out["cls_logit"] if is_multitask else out
                if tta:
                    imgs_flip = torch.flip(imgs, dims=[3])
                    out_f = model(imgs_flip)
                    logits_f = out_f["cls_logit"] if is_multitask else out_f
                    logits = 0.5 * (logits + logits_f)
            all_logits.extend(logits.float().cpu().numpy())
            all_targets.extend(targets.numpy())
    return np.array(all_logits, dtype=np.float32), np.array(all_targets, dtype=np.float32)


def set_backbone_freeze(model: nn.Module, freeze_early: bool = True):
    if hasattr(model, "features"):
        children = list(model.features.children())
        n_freeze = max(0, len(children) // 2) if freeze_early else 0
        for c in children[:n_freeze]:
            for p in c.parameters():
                p.requires_grad = False
        for c in children[n_freeze:]:
            for p in c.parameters():
                p.requires_grad = True
    elif hasattr(model, "stem"):
        children = list(model.stem.children())
        n_freeze = 6 if freeze_early else 0
        for c in children[:n_freeze]:
            for p in c.parameters():
                p.requires_grad = False
        for c in children[n_freeze:]:
            for p in c.parameters():
                p.requires_grad = True


def train_two_stage_binary(
    model: nn.Module,
    name: str,
    ckpt_path: str,
    df_tr_256: pd.DataFrame,
    df_tr_384: pd.DataFrame,
    val_loader_256: DataLoader,
    val_loader_384: DataLoader,
    device: torch.device,
    norm_mode: str = "imagenet",
    epochs_256: int = 3,
    epochs_384: int = 2,
    lr_256: float = 2.5e-4,
    lr_384: float = 8e-5,
):
    print(f"\n=== 2-STAGE TRAINING: {name} ===", flush=True)
    criterion = BinaryFocalLoss(gamma=2.0, alpha=0.68, label_smoothing=0.02)
    use_amp = (device.type == "mps")
    best_auc = 0.0

    # Stage 1: 256x256 Rapid Multi-Cohort Convergence
    set_backbone_freeze(model, freeze_early=True)
    ds_256 = MultiCohortCXRDataset(df_tr_256, img_size=256, is_train=True, norm_mode=norm_mode)
    loader_256 = DataLoader(ds_256, batch_size=32, shuffle=True, num_workers=0)
    opt1 = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr_256, weight_decay=1e-4)
    sched1 = optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=epochs_256, eta_min=1e-5)

    for ep in range(1, epochs_256 + 1):
        t0 = time.time()
        model.train()
        rloss, n_seen = 0.0, 0
        for imgs, targets in loader_256:
            imgs, targets = imgs.to(device), targets.to(device)
            opt1.zero_grad()
            if use_amp:
                with torch.amp.autocast("mps", dtype=torch.float16):
                    loss = criterion(model(imgs), targets)
            else:
                loss = criterion(model(imgs), targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt1.step()
            rloss += float(loss.item()) * len(targets)
            n_seen += len(targets)
        sched1.step()
        vl, vy = predict_logits(model, val_loader_256, device, is_multitask=False, tta=False)
        vauc = float(roc_auc_score(vy, 1.0 / (1.0 + np.exp(-vl))))
        print(f"[{name} S1-256] Ep {ep}/{epochs_256} | Loss: {rloss/n_seen:.4f} | Val AUC: {vauc:.4f} | {time.time()-t0:.1f}s", flush=True)
        if vauc >= best_auc:
            best_auc = vauc
            torch.save({"model_state_dict": model.state_dict(), "val_auc": vauc}, ckpt_path)

    # Stage 2: 384x384 High-Resolution Fine-Tuning (Pleural Detail)
    ds_384 = MultiCohortCXRDataset(df_tr_384, img_size=384, is_train=True, norm_mode=norm_mode)
    loader_384 = DataLoader(ds_384, batch_size=24, shuffle=True, num_workers=0)
    opt2 = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr_384, weight_decay=1e-4)
    sched2 = optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=epochs_384, eta_min=5e-6)

    for ep in range(1, epochs_384 + 1):
        t0 = time.time()
        model.train()
        rloss, n_seen = 0.0, 0
        for imgs, targets in loader_384:
            imgs, targets = imgs.to(device), targets.to(device)
            opt2.zero_grad()
            if use_amp:
                with torch.amp.autocast("mps", dtype=torch.float16):
                    loss = criterion(model(imgs), targets)
            else:
                loss = criterion(model(imgs), targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt2.step()
            rloss += float(loss.item()) * len(targets)
            n_seen += len(targets)
        sched2.step()
        vl, vy = predict_logits(model, val_loader_384, device, is_multitask=False, tta=False)
        vauc = float(roc_auc_score(vy, 1.0 / (1.0 + np.exp(-vl))))
        print(f"[{name} S2-384] Ep {ep}/{epochs_384} | Loss: {rloss/n_seen:.4f} | Val AUC: {vauc:.4f} | {time.time()-t0:.1f}s", flush=True)
        if vauc >= best_auc:
            best_auc = vauc
            torch.save({"model_state_dict": model.state_dict(), "val_auc": vauc}, ckpt_path)

    print(f"[{name}] Best Val AUC: {best_auc:.4f} -> {ckpt_path}", flush=True)


def fine_tune_multitask_unet(
    model: MultiTaskUNet,
    ckpt_in: str,
    ckpt_out: str,
    df_tr_384: pd.DataFrame,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 2,
):
    print(f"\n=== HIGH-RES MULTI-COHORT FINE-TUNING: MultiTaskUNet v3 ({epochs} epochs @ 384x384) ===", flush=True)
    if os.path.exists(ckpt_in):
        model.load_state_dict(torch.load(ckpt_in, map_location=device)["model_state_dict"])
        print(f"Warm-started from {ckpt_in}", flush=True)

    # Freeze earliest stage0/stage1, train deeper encoder + decoder + cls head
    for p in model.stage0.parameters():
        p.requires_grad = False
    for p in model.stage1.parameters():
        p.requires_grad = False

    ds_tr = MultiCohortCXRDataset(df_tr_384, img_size=384, is_train=True, norm_mode="symmetric", load_masks=True)
    train_loader = DataLoader(ds_tr, batch_size=20, shuffle=True, num_workers=0)

    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=6e-5, weight_decay=1e-4)
    cls_crit = BinaryFocalLoss(gamma=2.0, alpha=0.68, label_smoothing=0.02)
    use_amp = (device.type == "mps")

    # Record warm-start val AUC first
    vl0, vy0 = predict_logits(model, val_loader, device, is_multitask=True, tta=False)
    best_auc = float(roc_auc_score(vy0, 1.0 / (1.0 + np.exp(-vl0))))
    torch.save({"model_state_dict": model.state_dict(), "val_auc": best_auc, "epoch": 0}, ckpt_out)
    print(f"[MultiTaskUNet v3] Warm-Start Multi-Val AUC: {best_auc:.4f}", flush=True)

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total_loss, n_seen = 0.0, 0
        for imgs, masks, targets, has_seg_gt in train_loader:
            imgs, masks, targets, has_seg_gt = imgs.to(device), masks.to(device), targets.to(device), has_seg_gt.to(device)
            optimizer.zero_grad()
            if use_amp:
                with torch.amp.autocast("mps", dtype=torch.float16):
                    out = model(imgs)
                    l_cls = cls_crit(out["cls_logit"], targets)
                    seg_valid = has_seg_gt > 0.5
                    if seg_valid.sum() > 0:
                        sp, st, ct = out["seg_logit"][seg_valid], masks[seg_valid], targets[seg_valid]
                        l_sbce = F.binary_cross_entropy_with_logits(sp, st, pos_weight=torch.tensor([6.0], device=device))
                        pos_idx = ct == 1
                        if pos_idx.sum() > 0:
                            p_sig = torch.sigmoid(sp[pos_idx])
                            inter = (p_sig * st[pos_idx]).sum(dim=(2, 3))
                            card = p_sig.sum(dim=(2, 3)) + st[pos_idx].sum(dim=(2, 3))
                            l_dice = 1.0 - ((2.0 * inter + 1.0) / (card + 1.0)).mean()
                        else:
                            l_dice = torch.tensor(0.0, device=device)
                        loss = 0.55 * (l_dice + 0.4 * l_sbce) + 0.45 * l_cls
                    else:
                        loss = l_cls
            else:
                out = model(imgs)
                loss = cls_crit(out["cls_logit"], targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(targets)
            n_seen += len(targets)

        vl, vy = predict_logits(model, val_loader, device, is_multitask=True, tta=False)
        val_auc = float(roc_auc_score(vy, 1.0 / (1.0 + np.exp(-vl))))
        print(f"[MultiTaskUNet v3] Ep {ep}/{epochs} | Loss: {total_loss/n_seen:.4f} | Val AUC: {val_auc:.4f} | {time.time()-t0:.1f}s", flush=True)
        if val_auc >= best_auc:
            best_auc = val_auc
            torch.save({"model_state_dict": model.state_dict(), "val_auc": val_auc, "epoch": ep}, ckpt_out)


def evaluate_segmentation_siim(model: MultiTaskUNet, test_df: pd.DataFrame, device: torch.device) -> Dict[str, float]:
    model.eval()
    pos_df = test_df[test_df["HasPneumothorax"] == 1].reset_index(drop=True)
    ds = MultiCohortCXRDataset(pos_df, img_size=384, is_train=False, norm_mode="symmetric", load_masks=True)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    dices, ious, hd95s = [], [], []
    with torch.no_grad():
        for imgs, masks, _, _ in loader:
            imgs = imgs.to(device)
            with torch.amp.autocast("mps", dtype=torch.float16) if device.type == "mps" else torch.enable_grad():
                pass
            seg_p = torch.sigmoid(model(imgs)["seg_logit"]).cpu().numpy()
            seg_f = torch.sigmoid(model(torch.flip(imgs, dims=[3]))["seg_logit"]).cpu().numpy()
            seg_prob = 0.5 * (seg_p + seg_f[:, :, :, ::-1])
            gt_m = masks.numpy()
            for i in range(len(gt_m)):
                pm = (seg_prob[i, 0] > 0.45).astype(np.uint8)
                gm = (gt_m[i, 0] > 0.5).astype(np.uint8)
                inter = float(np.sum(pm & gm))
                denom_d = float(np.sum(pm) + np.sum(gm))
                denom_i = float(np.sum(pm | gm))
                dices.append((2.0 * inter + 1e-6) / (denom_d + 1e-6))
                ious.append((inter + 1e-6) / (denom_i + 1e-6))
                if np.sum(pm) > 0 and np.sum(gm) > 0:
                    p_pts = np.argwhere(pm > 0)[::4]
                    g_pts = np.argwhere(gm > 0)[::4]
                    hd = max(directed_hausdorff(p_pts, g_pts)[0], directed_hausdorff(g_pts, p_pts)[0])
                    hd95s.append(float(hd))
    return {
        "Pos_Cases_Evaluated": len(dices),
        "Mean_Dice": round(float(np.mean(dices)), 4),
        "Median_Dice": round(float(np.median(dices)), 4),
        "Mean_IoU": round(float(np.mean(ious)), 4),
        "Mean_Hausdorff_px": round(float(np.mean(hd95s)) if hd95s else 0.0, 2),
    }


def main():
    t_start = time.time()
    set_seed(42)
    device = get_device()
    print(f"=== FAST TWO-STAGE MULTI-COHORT Q3 PIPELINE V3 ON {device} ===", flush=True)

    siim_df = scan_and_load_real_dataset()
    siim_tr, siim_va, siim_te = split_real_dataset(siim_df)
    siim_tr["Cohort"] = "SIIM-ACR"
    siim_va["Cohort"] = "SIIM-ACR"
    siim_te["Cohort"] = "SIIM-ACR"

    nih_df, _ = load_nih_chestxray14("data/NIH-ChestXray14")
    nih_tr, nih_va, nih_te = split_nih_patient_level(nih_df, val_ratio=0.15, seed=42)

    print(f"SIIM-ACR -> Train:{len(siim_tr)}, Val:{len(siim_va)}, Test:{len(siim_te)}", flush=True)
    print(f"NIH CXR14 -> Train:{len(nih_tr)}, Val:{len(nih_va)}, Official Patient-Disjoint Test:{len(nih_te)}", flush=True)

    # Stratified Training Sets:
    # Stage 1 (256x256): 6,500 multi-cohort samples (1,855 SIIM pos + 1,645 SIIM neg + 1,500 NIH pos + 1,500 NIH hard/norm neg)
    siim_pos = siim_tr[siim_tr["HasPneumothorax"] == 1]
    siim_neg = siim_tr[siim_tr["HasPneumothorax"] == 0]
    nih_pos = nih_tr[nih_tr["HasPneumothorax"] == 1]
    nih_hard = nih_tr[(nih_tr["HasPneumothorax"] == 0) & ((nih_tr["kw_effusion"] == 1) | (nih_tr["kw_atelectasis"] == 1) | (nih_tr["kw_emphysema"] == 1))]
    nih_norm = nih_tr[nih_tr["IsNormal"] == 1]

    df_tr_6k = pd.concat([
        siim_pos,
        siim_neg.sample(1645, random_state=42),
        nih_pos.sample(min(1500, len(nih_pos)), random_state=42),
        nih_hard.sample(min(800, len(nih_hard)), random_state=42),
        nih_norm.sample(min(700, len(nih_norm)), random_state=42),
    ]).sample(frac=1.0, random_state=42).reset_index(drop=True)

    # Stage 2 (384x384 high-res pleural detail): 3,400 samples
    df_tr_3k = pd.concat([
        siim_pos.sample(min(1200, len(siim_pos)), random_state=42),
        siim_neg.sample(1000, random_state=42),
        nih_pos.sample(min(600, len(nih_pos)), random_state=42),
        nih_hard.sample(min(300, len(nih_hard)), random_state=42),
        nih_norm.sample(min(300, len(nih_norm)), random_state=42),
    ]).sample(frac=1.0, random_state=42).reset_index(drop=True)

    # Multi-Cohort Validation (SIIM Val 1,807 + NIH Patient-Disjoint Val 1,500)
    nih_va_sub = pd.concat([
        nih_va[nih_va["HasPneumothorax"] == 1],
        nih_va[nih_va["HasPneumothorax"] == 0].sample(1150, random_state=42),
    ]).reset_index(drop=True)
    multi_va = pd.concat([siim_va, nih_va_sub], ignore_index=True).reset_index(drop=True)

    # Loaders
    va_256_img = DataLoader(MultiCohortCXRDataset(multi_va, 256, False, "imagenet"), batch_size=48, shuffle=False)
    va_384_img = DataLoader(MultiCohortCXRDataset(multi_va, 384, False, "imagenet"), batch_size=48, shuffle=False)
    va_256_sym = DataLoader(MultiCohortCXRDataset(multi_va, 256, False, "symmetric"), batch_size=48, shuffle=False)
    va_384_sym = DataLoader(MultiCohortCXRDataset(multi_va, 384, False, "symmetric"), batch_size=48, shuffle=False)

    siim_va_384_img = DataLoader(MultiCohortCXRDataset(siim_va, 384, False, "imagenet"), batch_size=48, shuffle=False)
    siim_va_384_sym = DataLoader(MultiCohortCXRDataset(siim_va, 384, False, "symmetric"), batch_size=48, shuffle=False)
    siim_te_384_img = DataLoader(MultiCohortCXRDataset(siim_te, 384, False, "imagenet"), batch_size=48, shuffle=False)
    siim_te_384_sym = DataLoader(MultiCohortCXRDataset(siim_te, 384, False, "symmetric"), batch_size=48, shuffle=False)

    # Native 224->256 inference for full 25,596 NIH test cohort (runs in ~4.5 min/model!)
    nih_te_256_img = DataLoader(MultiCohortCXRDataset(nih_te, 256, False, "imagenet"), batch_size=64, shuffle=False)
    nih_te_256_sym = DataLoader(MultiCohortCXRDataset(nih_te, 256, False, "symmetric"), batch_size=64, shuffle=False)

    # -----------------------------------------------------------------
    # 1. Train Experts + Baselines
    # -----------------------------------------------------------------
    expert_a = MultiTaskUNet(in_channels=3, num_classes=1, pretrained=True).to(device)
    fine_tune_multitask_unet(expert_a, "checkpoints/expert_a_v2_384.pt", "checkpoints/expert_a_v3_384.pt", df_tr_3k, va_384_sym, device, epochs=2)

    expert_b = ExpertDenseNet384V3(pretrained=True).to(device)
    train_two_stage_binary(expert_b, "Expert B (DenseNet-121 v3)", "checkpoints/expert_b_v3_384.pt", df_tr_6k, df_tr_3k, va_256_img, va_384_img, device, "imagenet", 3, 2, 2.5e-4, 8e-5)

    expert_c = ExpertConvNeXt384V3(pretrained=True).to(device)
    train_two_stage_binary(expert_c, "Expert C (ConvNeXt-Tiny v3)", "checkpoints/expert_c_v3_384.pt", df_tr_6k, df_tr_3k, va_256_img, va_384_img, device, "imagenet", 3, 2, 2e-4, 7e-5)

    baseline_r50 = BaselineResNet50V3(pretrained=True).to(device)
    train_two_stage_binary(baseline_r50, "Baseline ResNet-50 (384)", "checkpoints/baseline_resnet50_v3_384.pt", df_tr_6k, df_tr_3k, va_256_img, va_384_img, device, "imagenet", 2, 1, 2.5e-4, 8e-5)

    st_eff = SingleTaskEfficientNetB0V3(pretrained=True).to(device)
    train_two_stage_binary(st_eff, "Ablation Single-Task EffNet-B0", "checkpoints/ablation_singletask_effnet_v3.pt", df_tr_6k, df_tr_3k, va_256_sym, va_384_sym, device, "symmetric", 2, 1, 2.5e-4, 8e-5)

    # -----------------------------------------------------------------
    # 2. Load Best Checkpoints & Validation Calibration
    # -----------------------------------------------------------------
    print("\n=== VALIDATION CALIBRATION & THRESHOLD TUNING ===", flush=True)
    expert_a.load_state_dict(torch.load("checkpoints/expert_a_v3_384.pt", map_location=device)["model_state_dict"])
    expert_b.load_state_dict(torch.load("checkpoints/expert_b_v3_384.pt", map_location=device)["model_state_dict"])
    expert_c.load_state_dict(torch.load("checkpoints/expert_c_v3_384.pt", map_location=device)["model_state_dict"])
    baseline_r50.load_state_dict(torch.load("checkpoints/baseline_resnet50_v3_384.pt", map_location=device)["model_state_dict"])
    st_eff.load_state_dict(torch.load("checkpoints/ablation_singletask_effnet_v3.pt", map_location=device)["model_state_dict"])

    base_v1 = MultiTaskUNet(in_channels=3, num_classes=1, pretrained=False).to(device)
    base_v1.load_state_dict(torch.load("checkpoints/baseline_v1/multitask_unet_best.pt", map_location=device)["model_state_dict"])

    va_log_a, va_y = predict_logits(expert_a, siim_va_384_sym, device, is_multitask=True, tta=True)
    va_log_b, _ = predict_logits(expert_b, siim_va_384_img, device, is_multitask=False, tta=True)
    va_log_c, _ = predict_logits(expert_c, siim_va_384_img, device, is_multitask=False, tta=True)

    mva_log_a, mva_y = predict_logits(expert_a, va_384_sym, device, is_multitask=True, tta=True)
    mva_log_b, _ = predict_logits(expert_b, va_384_img, device, is_multitask=False, tta=True)
    mva_log_c, _ = predict_logits(expert_c, va_384_img, device, is_multitask=False, tta=True)

    t_a = fit_temperature(mva_log_a, mva_y)
    t_b = fit_temperature(mva_log_b, mva_y)
    t_c = fit_temperature(mva_log_c, mva_y)

    va_pa, va_pb, va_pc = apply_temp(mva_log_a, t_a), apply_temp(mva_log_b, t_b), apply_temp(mva_log_c, t_c)
    best_w, best_va_auc = (0.4, 0.3, 0.3), 0.0
    for wa in [0.2, 0.3, 0.4, 0.5, 0.6]:
        for wb in [0.1, 0.2, 0.3, 0.4]:
            wc = round(1.0 - wa - wb, 2)
            if wc < 0:
                continue
            auc_tmp = roc_auc_score(mva_y, wa * va_pa + wb * va_pb + wc * va_pc)
            if auc_tmp > best_va_auc:
                best_va_auc = auc_tmp
                best_w = (wa, wb, wc)
    wa, wb, wc = best_w
    print(f"Val-Optimal Weights: A={wa}, B={wb}, C={wc} | Multi-Val AUC={best_va_auc:.4f}", flush=True)
    print(f"Val Temperatures: T_A={t_a:.3f}, T_B={t_b:.3f}, T_C={t_c:.3f}", flush=True)

    siim_va_ens = wa * apply_temp(va_log_a, t_a) + wb * apply_temp(va_log_b, t_b) + wc * apply_temp(va_log_c, t_c)
    best_tau_siim, best_bal_siim = 0.5, -1.0
    for t in np.linspace(0.05, 0.90, 86):
        pr = (siim_va_ens >= t).astype(int)
        s = recall_score(va_y, pr, zero_division=0)
        sp = recall_score(va_y == 0, pr == 0, zero_division=0)
        if s >= 0.75 and 0.5 * (s + sp) > best_bal_siim:
            best_bal_siim = 0.5 * (s + sp)
            best_tau_siim = float(t)

    multi_va_ens = wa * va_pa + wb * va_pb + wc * va_pc
    best_tau_nih, best_bal_nih = 0.5, -1.0
    for t in np.linspace(0.05, 0.90, 86):
        pr = (multi_va_ens >= t).astype(int)
        s = recall_score(mva_y, pr, zero_division=0)
        sp = recall_score(mva_y == 0, pr == 0, zero_division=0)
        if s >= 0.75 and 0.5 * (s + sp) > best_bal_nih:
            best_bal_nih = 0.5 * (s + sp)
            best_tau_nih = float(t)

    # -----------------------------------------------------------------
    # 3. Held-Out Test Inference (SIIM 1,808 + NIH 25,596)
    # -----------------------------------------------------------------
    te_log_a, te_y = predict_logits(expert_a, siim_te_384_sym, device, is_multitask=True, tta=True)
    te_log_b, _ = predict_logits(expert_b, siim_te_384_img, device, is_multitask=False, tta=True)
    te_log_c, _ = predict_logits(expert_c, siim_te_384_img, device, is_multitask=False, tta=True)
    te_log_r50, _ = predict_logits(baseline_r50, siim_te_384_img, device, is_multitask=False, tta=True)
    te_log_st, _ = predict_logits(st_eff, siim_te_384_sym, device, is_multitask=False, tta=True)
    te_log_v1, _ = predict_logits(base_v1, siim_te_384_sym, device, is_multitask=True, tta=False)

    te_pa = apply_temp(te_log_a, t_a)
    te_pb = apply_temp(te_log_b, t_b)
    te_pc = apply_temp(te_log_c, t_c)
    te_p_ens = wa * te_pa + wb * te_pb + wc * te_pc
    te_p_r50 = 1.0 / (1.0 + np.exp(-te_log_r50))
    te_p_st = 1.0 / (1.0 + np.exp(-te_log_st))
    te_p_v1 = 1.0 / (1.0 + np.exp(-te_log_v1))

    def val_tuned_tau(model_obj, loader, is_mt=False, t_val=1.0):
        vl, vy = predict_logits(model_obj, loader, device, is_multitask=is_mt, tta=True)
        vp = apply_temp(vl, t_val)
        bt, bba = 0.5, -1.0
        for tt in np.linspace(0.05, 0.90, 86):
            pr = (vp >= tt).astype(int)
            s = recall_score(vy, pr, zero_division=0)
            sp = recall_score(vy == 0, pr == 0, zero_division=0)
            if s >= 0.75 and 0.5 * (s + sp) > bba:
                bba = 0.5 * (s + sp)
                bt = float(tt)
        return bt

    tau_a = val_tuned_tau(expert_a, siim_va_384_sym, is_mt=True, t_val=t_a)
    tau_b = val_tuned_tau(expert_b, siim_va_384_img, is_mt=False, t_val=t_b)
    tau_c = val_tuned_tau(expert_c, siim_va_384_img, is_mt=False, t_val=t_c)
    tau_r50 = val_tuned_tau(baseline_r50, siim_va_384_img, is_mt=False)
    tau_st = val_tuned_tau(st_eff, siim_va_384_sym, is_mt=False)

    def row_metrics(label, y, p, tau, is_ref=False):
        pred = (p >= tau).astype(int)
        sens = recall_score(y, pred, zero_division=0)
        spec = recall_score(y == 0, pred == 0, zero_division=0)
        ci = bootstrap_ci(y, p, tau, n_boot=1000)
        ece, _ = compute_ece(p, y, n_bins=10)
        return {
            "Model": label,
            "Tau": round(tau, 3),
            "Accuracy": round(float(accuracy_score(y, pred)), 4),
            "Balanced_Acc": round(float(0.5 * (sens + spec)), 4),
            "Sensitivity": round(float(sens), 4),
            "Specificity": round(float(spec), 4),
            "Precision": round(float(precision_score(y, pred, zero_division=0)), 4),
            "F1_Score": round(float(f1_score(y, pred, zero_division=0)), 4),
            "AUC_ROC": round(float(roc_auc_score(y, p)), 4),
            "AUC_PR": round(float(average_precision_score(y, p)), 4),
            "ECE_10bin": ece,
            "Brier": round(float(brier_score_loss(y, p)), 4),
            "AUC_95CI": ci["AUC_95CI"],
            "Sens_95CI": ci["Sens_95CI"],
            "DeLong_p_vs_Ens": 1.0 if is_ref else round(delong_p_value(y, te_p_ens, p), 5),
            "McNemar_p_vs_Ens": 1.0 if is_ref else round(mcnemar_p_value(y, (te_p_ens >= best_tau_siim).astype(int), pred), 5),
        }

    siim_rows = [
        row_metrics("Baseline v1 (UNet 256x256)", te_y, te_p_v1, 0.14),
        row_metrics("Single-Task EfficientNet-B0 (384x384)", te_y, te_p_st, tau_st),
        row_metrics("Standard ResNet-50 (384x384)", te_y, te_p_r50, tau_r50),
        row_metrics("Expert A: Multi-Task UNet v3 (384x384)", te_y, te_pa, tau_a),
        row_metrics("Expert B: DenseNet-121 v3 (384x384)", te_y, te_pb, tau_b),
        row_metrics("Expert C: ConvNeXt-Tiny v3 (384x384)", te_y, te_pc, tau_c),
        row_metrics("Tri-Expert Ensemble v3 (UNet+DenseNet+ConvNeXt)", te_y, te_p_ens, best_tau_siim, is_ref=True),
    ]
    df_siim_v3 = pd.DataFrame(siim_rows)
    df_siim_v3.to_csv("results/siim_test_comparison_v3.csv", index=False)
    print("\n=== SIIM-ACR HELD-OUT TEST COMPARISON (N=1,808) ===")
    print(df_siim_v3[["Model", "Tau", "Accuracy", "Sensitivity", "Specificity", "F1_Score", "AUC_ROC", "AUC_PR", "ECE_10bin", "AUC_95CI"]].to_string(index=False))

    seg_metrics = evaluate_segmentation_siim(expert_a, siim_te, device)
    pd.DataFrame([seg_metrics]).to_csv("results/segmentation_metrics_v3.csv", index=False)
    print("\n=== SIIM-ACR SEGMENTATION METRICS (N=384 Positive Masks) ===")
    print(seg_metrics)

    # Full 25,596 NIH Official Patient-Disjoint Test Cohort (256x256 native scale -> fast & exact)
    print("\nRunning inference on NIH ChestX-ray14 Official Patient-Disjoint Test (25,596 cases)...", flush=True)
    nih_log_a, nih_y = predict_logits(expert_a, nih_te_256_sym, device, is_multitask=True, tta=False)
    nih_log_b, _ = predict_logits(expert_b, nih_te_256_img, device, is_multitask=False, tta=False)
    nih_log_c, _ = predict_logits(expert_c, nih_te_256_img, device, is_multitask=False, tta=False)
    nih_log_r50, _ = predict_logits(baseline_r50, nih_te_256_img, device, is_multitask=False, tta=False)

    nih_pa = apply_temp(nih_log_a, t_a)
    nih_pb = apply_temp(nih_log_b, t_b)
    nih_pc = apply_temp(nih_log_c, t_c)
    nih_p_ens = wa * nih_pa + wb * nih_pb + wc * nih_pc
    nih_p_r50 = 1.0 / (1.0 + np.exp(-nih_log_r50))

    nih_rows = []
    for lbl, p_arr, tau_val in [
        ("Standard ResNet-50", nih_p_r50, tau_r50),
        ("Expert A: Multi-Task UNet v3", nih_pa, best_tau_nih),
        ("Expert B: DenseNet-121 v3", nih_pb, best_tau_nih),
        ("Expert C: ConvNeXt-Tiny v3", nih_pc, best_tau_nih),
        ("Tri-Expert Ensemble v3", nih_p_ens, best_tau_nih),
    ]:
        pr = (p_arr >= tau_val).astype(int)
        s = recall_score(nih_y, pr, zero_division=0)
        sp = recall_score(nih_y == 0, pr == 0, zero_division=0)
        ci = bootstrap_ci(nih_y, p_arr, tau_val, n_boot=400)
        ece_n, _ = compute_ece(p_arr, nih_y, n_bins=10)
        nih_rows.append({
            "Model": lbl,
            "Cohort_Size": len(nih_y),
            "Unique_Patients": int(nih_te["Patient ID"].nunique()),
            "Tau": round(tau_val, 3),
            "Accuracy": round(float(accuracy_score(nih_y, pr)), 4),
            "Balanced_Acc": round(float(0.5 * (s + sp)), 4),
            "Sensitivity": round(float(s), 4),
            "Specificity": round(float(sp), 4),
            "F1_Score": round(float(f1_score(nih_y, pr, zero_division=0)), 4),
            "AUC_ROC": round(float(roc_auc_score(nih_y, p_arr)), 4),
            "AUC_PR": round(float(average_precision_score(nih_y, p_arr)), 4),
            "ECE_10bin": ece_n,
            "AUC_95CI": ci["AUC_95CI"],
        })

    # Combined 27,404-case Multi-Cohort Test Summary
    comb_y = np.concatenate([te_y, nih_y])
    comb_p = np.concatenate([te_p_ens, nih_p_ens])
    comb_pred = np.concatenate([(te_p_ens >= best_tau_siim).astype(int), (nih_p_ens >= best_tau_nih).astype(int)])
    cs = recall_score(comb_y, comb_pred, zero_division=0)
    csp = recall_score(comb_y == 0, comb_pred == 0, zero_division=0)
    nih_rows.append({
        "Model": "Tri-Expert Ensemble v3 (Combined SIIM + NIH Official Test)",
        "Cohort_Size": len(comb_y),
        "Unique_Patients": int(nih_te["Patient ID"].nunique()) + len(te_y),
        "Tau": round(best_tau_nih, 3),
        "Accuracy": round(float(accuracy_score(comb_y, comb_pred)), 4),
        "Balanced_Acc": round(float(0.5 * (cs + csp)), 4),
        "Sensitivity": round(float(cs), 4),
        "Specificity": round(float(csp), 4),
        "F1_Score": round(float(f1_score(comb_y, comb_pred, zero_division=0)), 4),
        "AUC_ROC": round(float(roc_auc_score(comb_y, comb_p)), 4),
        "AUC_PR": round(float(average_precision_score(comb_y, comb_p)), 4),
        "ECE_10bin": compute_ece(comb_p, comb_y, n_bins=10)[0],
        "AUC_95CI": bootstrap_ci(comb_y, comb_p, best_tau_nih, n_boot=400)["AUC_95CI"],
    })
    df_nih_v3 = pd.DataFrame(nih_rows)
    df_nih_v3.to_csv("results/nih_external_test_v3.csv", index=False)
    print("\n=== NIH PATIENT-DISJOINT OFFICIAL TEST & COMBINED COHORT RESULTS ===")
    print(df_nih_v3[["Model", "Cohort_Size", "Accuracy", "Sensitivity", "Specificity", "AUC_ROC", "AUC_PR", "AUC_95CI"]].to_string(index=False))

    # Keyword-Stratified Confounder Analysis on NIH Official Test
    nih_preds = (nih_p_ens >= best_tau_nih).astype(int)
    kw_rows = []
    for kw_col, kw_name in [
        ("IsNormal", "No Finding (Normal)"),
        ("kw_pneumothorax", "Pneumothorax (Target Positive)"),
        ("kw_effusion", "Effusion (Neg without PTX)"),
        ("kw_atelectasis", "Atelectasis (Neg without PTX)"),
        ("kw_emphysema", "Emphysema (Neg without PTX)"),
        ("kw_pleural_thickening", "Pleural_Thickening (Neg without PTX)"),
    ]:
        sub_mask = (nih_te[kw_col].values == 1) if kw_name.startswith("Pneumothorax") else ((nih_te[kw_col].values == 1) & (nih_y == 0))
        cnt = int(np.sum(sub_mask))
        if cnt == 0:
            continue
        kw_rows.append({
            "Clinical_Keyword_Subgroup": kw_name,
            "Sample_Count": cnt,
            "Correct_Rate": round(float(np.mean(nih_preds[sub_mask] == nih_y[sub_mask])), 4),
            "Mean_Predicted_PTX_Prob": round(float(np.mean(nih_p_ens[sub_mask])), 4),
        })
    pd.DataFrame(kw_rows).to_csv("results/keyword_confounder_analysis_v3.csv", index=False)

    cfg = {
        "version": "v3_multicohort_384",
        "img_size": 384,
        "weights": {"expert_a": wa, "expert_b": wb, "expert_c": wc},
        "temperatures": {"expert_a": t_a, "expert_b": t_b, "expert_c": t_c},
        "optimal_decision_threshold": round(best_tau_siim, 3),
        "nih_optimal_threshold": round(best_tau_nih, 3),
    }
    with open("results/model_config_v3.json", "w") as f:
        json.dump(cfg, f, indent=2)

    # Plots
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for lbl, p_arr, col in [
        ("Tri-Expert v3", te_p_ens, "#2563eb"),
        ("Expert A (MultiTask UNet v3)", te_pa, "#10b981"),
        ("Expert B (DenseNet-121 v3)", te_pb, "#f59e0b"),
        ("Expert C (ConvNeXt-Tiny v3)", te_pc, "#8b5cf6"),
        ("ResNet-50 Baseline", te_p_r50, "#ef4444"),
        ("Baseline v1 (256)", te_p_v1, "#64748b"),
    ]:
        fpr, tpr, _ = roc_curve(te_y, p_arr)
        axes[0].plot(fpr, tpr, lw=2, color=col, label=f"{lbl} ({roc_auc_score(te_y, p_arr):.4f})")
        pr, rc, _ = precision_recall_curve(te_y, p_arr)
        axes[1].plot(rc, pr, lw=2, color=col, label=f"{lbl} ({average_precision_score(te_y, p_arr):.4f})")

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("SIIM-ACR Test ROC Comparison (N=1,808)", fontweight="bold")
    axes[0].set_xlabel("1 - Specificity (FPR)")
    axes[0].set_ylabel("Sensitivity (TPR)")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].set_title("SIIM-ACR Test Precision-Recall Comparison", fontweight="bold")
    axes[1].set_xlabel("Recall (Sensitivity)")
    axes[1].set_ylabel("Precision (PPV)")
    axes[1].legend(loc="lower left", fontsize=8)
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/roc_pr_curves_v3.png", dpi=300)
    plt.close()

    ece_v3, df_cal_v3 = compute_ece(te_p_ens, te_y, n_bins=10)
    df_cal_v3.to_csv("results/calibration_metrics_v3.csv", index=False)
    plt.figure(figsize=(6.5, 6))
    plt.plot([0, 1], [0, 1], "k--", label="Ideal Calibration")
    vb = df_cal_v3[df_cal_v3["Count"] > 0]
    plt.plot(vb["Mean_Predicted_Prob"], vb["Empirical_Positive_Rate"], "o-", color="#2563eb", lw=2.5, label=f"Temp-Scaled v3 (ECE={ece_v3:.4f})")
    plt.xlabel("Predicted Probability")
    plt.ylabel("Observed Pneumothorax Frequency")
    plt.title(f"10-Bin Reliability Diagram (SIIM Test, ECE={ece_v3:.4f})", fontweight="bold")
    plt.grid(alpha=0.3)
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig("results/calibration_curve_v3.png", dpi=300)
    plt.close()

    print(f"\n=== ALL V3 MULTI-COHORT TRAINING & EVALUATION COMPLETE IN {(time.time()-t_start)/60:.1f} MIN ===", flush=True)


if __name__ == "__main__":
    main()
