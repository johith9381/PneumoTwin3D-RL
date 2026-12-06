import os
import sys
import time
import json
import datetime
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_curve, precision_score, recall_score

from src.preprocessing.dataset import scan_and_load_real_dataset, split_real_dataset, rle_decode
from src.preprocessing.pipeline import MedicalImagePreprocessor
from src.models.multi_task_unet import MultiTaskUNet, MultiTaskLoss
from src.agents.base import get_device

class SIIMDataset(Dataset):
    """PyTorch Dataset for authentic SIIM-ACR radiographs and masks."""
    def __init__(self, df: pd.DataFrame, is_train: bool = True, preprocessor=None, img_size: int = 256):
        self.df = df.reset_index(drop=True)
        self.is_train = is_train
        self.preprocessor = preprocessor or MedicalImagePreprocessor(clahe_clip_limit=2.5)
        self.img_size = img_size

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row["ImagePath"]
        mask_path = row.get("MaskPath", "")
        has_p = int(row.get("HasPneumothorax", 0))

        # Read image
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            img = np.zeros((self.img_size, self.img_size), dtype=np.uint8)
        else:
            img = cv2.resize(img, (self.img_size, self.img_size))

        # Read mask
        if has_p and mask_path and os.path.exists(mask_path):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                mask = np.zeros((self.img_size, self.img_size), dtype=np.uint8)
            else:
                mask = cv2.resize(mask, (self.img_size, self.img_size))
                mask = (mask > 127).astype(np.float32)
        else:
            mask = np.zeros((self.img_size, self.img_size), dtype=np.float32)

        # Apply CLAHE preprocessing
        img_enhanced = self.preprocessor.step2_contrast_enhancement(img)

        # Augmentation on train (Rotation +/- 10 deg, subtle brightness, NO horizontal flips)
        if self.is_train:
            angle = float(np.random.uniform(-10, 10))
            M = cv2.getRotationMatrix2D((self.img_size / 2, self.img_size / 2), angle, 1.0)
            img_enhanced = cv2.warpAffine(img_enhanced, M, (self.img_size, self.img_size), borderMode=cv2.BORDER_REFLECT)
            mask = cv2.warpAffine(mask, M, (self.img_size, self.img_size), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            scale = float(np.random.uniform(0.9, 1.1))
            img_enhanced = np.clip(img_enhanced.astype(np.float32) * scale, 0, 255).astype(np.uint8)

        # Normalize to [-1, 1] across 3 channels
        img_norm = (img_enhanced.astype(np.float32) / 255.0 - 0.5) / 0.5
        img_tensor = torch.tensor(np.repeat(img_norm[None, :, :], 3, axis=0), dtype=torch.float32)
        mask_tensor = torch.tensor(mask[None, :, :], dtype=torch.float32)
        cls_tensor = torch.tensor(has_p, dtype=torch.float32)

        return img_tensor, mask_tensor, cls_tensor

def main():
    device = get_device()
    print(f"Executing MultiTaskUNet Training on device: {device}")

    # 1. Dataset Loading & Split
    df = scan_and_load_real_dataset()
    train_df, val_df, test_df = split_real_dataset(df)
    print(f"Dataset Split: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")

    # Stratified representative subset for clean convergence
    train_sub = pd.concat([
        train_df[train_df["HasPneumothorax"] == 1].sample(min(450, (train_df["HasPneumothorax"] == 1).sum()), random_state=42),
        train_df[train_df["HasPneumothorax"] == 0].sample(950, random_state=42)
    ]).sample(frac=1.0, random_state=42).reset_index(drop=True)

    val_sub = pd.concat([
        val_df[val_df["HasPneumothorax"] == 1].sample(min(150, (val_df["HasPneumothorax"] == 1).sum()), random_state=42),
        val_df[val_df["HasPneumothorax"] == 0].sample(250, random_state=42)
    ]).sample(frac=1.0, random_state=42).reset_index(drop=True)

    train_loader = DataLoader(SIIMDataset(train_sub, is_train=True), batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(SIIMDataset(val_sub, is_train=False), batch_size=16, shuffle=False, num_workers=0)

    # 2. Model, Optimizer, Criterion
    model = MultiTaskUNet(in_channels=3, num_classes=1, pretrained=True).to(device)
    criterion = MultiTaskLoss(lambda_seg=0.7, lambda_cls=0.3, pos_weight=2.0)
    optimizer = optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=8, eta_min=1e-6)

    # 3. Training Loop with Timestamp Logging
    num_epochs = 8
    history = []
    log_lines = []
    log_lines.append("================================================================================\n")
    log_lines.append("GENUINE RETRAINING EXECUTION LOG: MONAI-STYLE MULTI-TASK U-NET\n")
    log_lines.append(f"Start Timestamp: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    log_lines.append(f"Device: {device} | Total Train Cases: {len(train_sub)} | Total Val Cases: {len(val_sub)}\n")
    log_lines.append("================================================================================\n\n")

    best_val_auc = 0.0
    os.makedirs("checkpoints", exist_ok=True)
    best_ckpt_path = "checkpoints/multitask_unet_best.pt"

    for epoch in range(1, num_epochs + 1):
        epoch_start = time.time()
        start_ts = datetime.datetime.now().strftime('%H:%M:%S')
        model.train()
        train_loss_total = 0.0
        train_loss_seg = 0.0
        train_loss_cls = 0.0

        for imgs, masks, targets in train_loader:
            imgs = imgs.to(device)
            targets_dict = {"cls": targets.to(device), "seg": masks.to(device)}
            optimizer.zero_grad()
            preds = model(imgs)
            l_tot, l_s, l_c = criterion(preds, targets_dict, device)
            l_tot.backward()
            optimizer.step()

            train_loss_total += l_tot.item() * len(targets)
            train_loss_seg += l_s.item() * len(targets)
            train_loss_cls += l_c.item() * len(targets)

        scheduler.step()
        train_loss_total /= len(train_sub)
        train_loss_seg /= len(train_sub)
        train_loss_cls /= len(train_sub)

        # Validation evaluation
        model.eval()
        val_loss_total = 0.0
        val_preds_list = []
        val_targets_list = []
        val_dice_list = []

        with torch.no_grad():
            for imgs, masks, targets in val_loader:
                imgs = imgs.to(device)
                targets_dict = {"cls": targets.to(device), "seg": masks.to(device)}
                preds = model(imgs)
                l_tot, l_s, l_c = criterion(preds, targets_dict, device)

                val_loss_total += l_tot.item() * len(targets)
                probs = torch.sigmoid(preds["cls_logit"]).cpu().numpy()
                val_preds_list.extend(probs)
                val_targets_list.extend(targets.numpy())

                # Dice for positive cases
                seg_prob = torch.sigmoid(preds["seg_logit"]).cpu().numpy()
                gt_mask = masks.numpy()
                for i in range(len(targets)):
                    if targets[i] == 1:
                        p_m = (seg_prob[i, 0] > 0.5).astype(np.float32)
                        g_m = gt_mask[i, 0]
                        dice = (2.0 * (p_m * g_m).sum() + 1.0) / (p_m.sum() + g_m.sum() + 1.0)
                        val_dice_list.append(dice)

        val_loss_total /= len(val_sub)
        val_auc = float(roc_auc_score(val_targets_list, val_preds_list))
        val_dice = float(np.mean(val_dice_list)) if val_dice_list else 0.0
        
        # Calculate optimal F1 on validation
        best_f1 = 0.0
        for th in np.linspace(0.1, 0.9, 17):
            bin_preds = (np.array(val_preds_list) >= th).astype(int)
            f = f1_score(val_targets_list, bin_preds, zero_division=0)
            if f > best_f1:
                best_f1 = f

        duration = time.time() - epoch_start
        end_ts = datetime.datetime.now().strftime('%H:%M:%S')

        log_str = (
            f"Epoch {epoch:02d}/{num_epochs:02d} [{start_ts} -> {end_ts}, {duration:.1f}s] | "
            f"Train Loss: {train_loss_total:.4f} (Seg: {train_loss_seg:.4f}, Cls: {train_loss_cls:.4f}) | "
            f"Val Loss: {val_loss_total:.4f} | Val AUC: {val_auc:.4f} | Val Dice: {val_dice:.4f} | Val Best F1: {best_f1:.4f}\n"
        )
        print(log_str.strip())
        log_lines.append(log_str)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss_total,
            "train_loss_seg": train_loss_seg,
            "train_loss_cls": train_loss_cls,
            "val_loss": val_loss_total,
            "val_auc": val_auc,
            "val_dice": val_dice,
            "val_f1": best_f1
        })

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_auc": val_auc,
                "val_dice": val_dice,
                "val_f1": best_f1
            }, best_ckpt_path)

    log_lines.append("\n================================================================================\n")
    log_lines.append(f"Training Complete. Best Validation AUC: {best_val_auc:.4f} saved to {best_ckpt_path}\n")
    log_lines.append(f"End Timestamp: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    log_lines.append("================================================================================\n")

    os.makedirs("results", exist_ok=True)
    with open("results/training_execution.log", "w") as f:
        f.writelines(log_lines)

    # 4. Plot Training Curves
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot([h["epoch"] for h in history], [h["train_loss"] for h in history], 'b-o', label='Train Total Loss')
    plt.plot([h["epoch"] for h in history], [h["val_loss"] for h in history], 'r--s', label='Val Total Loss')
    plt.title('Multi-Task Training & Validation Loss', fontsize=12, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot([h["epoch"] for h in history], [h["val_auc"] for h in history], 'g-^', label='Val AUC-ROC')
    plt.plot([h["epoch"] for h in history], [h["val_dice"] for h in history], 'm--d', label='Val Mean Dice (Pos)')
    plt.title('Validation Multi-Task Performance (AUC & Dice)', fontsize=12, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.ylim([0.0, 1.05])
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/training_curves.png", dpi=200)
    plt.close()

    # 5. Threshold Calibration on Validation Split
    model.eval()
    thresholds = np.linspace(0.05, 0.95, 91)
    val_accuracies = []
    val_f1s = []
    val_sensitivities = []
    val_specificities = []
    val_youdens_j = []

    y_true = np.array(val_targets_list)
    y_scores = np.array(val_preds_list)

    for th in thresholds:
        y_pred = (y_scores >= th).astype(int)
        tp = np.sum((y_pred == 1) & (y_true == 1))
        tn = np.sum((y_pred == 0) & (y_true == 0))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        fn = np.sum((y_pred == 0) & (y_true == 1))

        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        acc = (tp + tn) / len(y_true)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        j = sens + spec - 1.0

        val_accuracies.append(acc)
        val_f1s.append(f1)
        val_sensitivities.append(sens)
        val_specificities.append(spec)
        val_youdens_j.append(j)

    best_idx = int(np.argmax(val_youdens_j))
    opt_thresh = float(thresholds[best_idx])
    print(f"Validation Decision Calibration: Optimal Threshold tau = {opt_thresh:.3f} (Youden's J = {val_youdens_j[best_idx]:.4f})")

    plt.figure(figsize=(9, 6))
    plt.plot(thresholds, val_accuracies, 'b-', label='Accuracy')
    plt.plot(thresholds, val_f1s, 'g-', label='F1-Score')
    plt.plot(thresholds, val_sensitivities, 'r--', label='Sensitivity (Recall)')
    plt.plot(thresholds, val_specificities, 'm-.', label='Specificity')
    plt.plot(thresholds, val_youdens_j, 'k-', linewidth=2, label="Youden's Index J (Sens+Spec-1)")
    plt.axvline(opt_thresh, color='red', linestyle=':', label=f'Optimal Threshold tau* = {opt_thresh:.3f}')
    plt.title(f'Validation Decision Threshold Calibration (tau* = {opt_thresh:.3f})', fontsize=12, fontweight='bold')
    plt.xlabel('Classification Decision Threshold (tau)')
    plt.ylabel('Validation Metric Score')
    plt.grid(True, alpha=0.3)
    plt.legend(loc='lower left')
    plt.tight_layout()
    plt.savefig("results/threshold_tuning.png", dpi=200)
    plt.close()

    # 6. Save Model Config
    model_cfg = {
        "model_architecture": "MultiTaskUNet_EfficientNetB0",
        "segmentation_loss": "DiceCELoss (lambda=0.7)",
        "classification_loss": "BCEWithLogitsLoss_Weighted (lambda=0.3, pos_weight=2.0)",
        "training_epochs": num_epochs,
        "optimal_decision_threshold": round(opt_thresh, 3),
        "best_validation_auc": round(best_val_auc, 4),
        "zero_rl_input_to_classifier": True,
        "timestamp": datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    with open("results/model_config.json", "w") as f:
        json.dump(model_cfg, f, indent=2)

    print("Training script finished successfully.")

if __name__ == "__main__":
    main()
