import os
import sys
import json
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score
)

from src.preprocessing.dataset import scan_and_load_real_dataset, split_real_dataset
from src.models.multi_task_unet import MultiTaskUNet
from src.models.hybrid_ensemble import ExpertDenseNet, DualExpertEnsemble
from src.agents.base import get_device
from scripts.train_multitask_unet import SIIMDataset
from torch.utils.data import DataLoader

def main():
    device = get_device()
    print("Recalibrating Dual-Expert Hybrid Operating Points (Balanced vs High-Accuracy)...")

    # Load dataset
    df = scan_and_load_real_dataset()
    train_df, val_df, test_df = split_real_dataset(df)

    # Load trained models
    expert_a = MultiTaskUNet(in_channels=3, num_classes=1, pretrained=False).to(device)
    if os.path.exists("checkpoints/expert_a_multitask_unet.pt"):
        expert_a.load_state_dict(torch.load("checkpoints/expert_a_multitask_unet.pt", map_location=device)["model_state_dict"])
    expert_a.eval()

    expert_b = ExpertDenseNet(num_classes=1).to(device)
    if os.path.exists("checkpoints/expert_b_densenet.pt"):
        expert_b.load_state_dict(torch.load("checkpoints/expert_b_densenet.pt", map_location=device)["model_state_dict"])
    expert_b.eval()

    ensemble = DualExpertEnsemble(expert_a=expert_a, expert_b=expert_b).to(device)
    ensemble.eval()

    # 1. Validation Split Sweep
    val_loader = DataLoader(SIIMDataset(val_df, is_train=False), batch_size=32, shuffle=False, num_workers=0)
    val_probs, val_targets = [], []
    with torch.no_grad():
        for imgs, masks, targets in val_loader:
            imgs = imgs.to(device)
            p_ens = ensemble(imgs)["prob_ensemble"].cpu().numpy()
            val_probs.extend(p_ens)
            val_targets.extend(targets.numpy())

    val_probs = np.array(val_probs)
    val_targets = np.array(val_targets, dtype=int)

    # Full Threshold Sweep on Validation
    thresholds = np.linspace(0.05, 0.95, 91)
    sweep_records = []

    for th in thresholds:
        y_p = (val_probs >= th).astype(int)
        tp = np.sum((y_p == 1) & (val_targets == 1))
        tn = np.sum((y_p == 0) & (val_targets == 0))
        fp = np.sum((y_p == 1) & (val_targets == 0))
        fn = np.sum((y_p == 0) & (val_targets == 1))

        acc = (tp + tn) / len(val_targets)
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = f1_score(val_targets, y_p, zero_division=0)
        j = sens + spec - 1.0

        sweep_records.append({
            "Threshold": round(float(th), 3),
            "Accuracy": round(float(acc), 4),
            "Sensitivity_Recall": round(float(sens), 4),
            "Specificity": round(float(spec), 4),
            "Precision": round(float(prec), 4),
            "F1_Score": round(float(f1), 4),
            "Youden_Index_J": round(float(j), 4),
            "True_Positives": int(tp),
            "True_Negatives": int(tn),
            "False_Positives": int(fp),
            "False_Negatives": int(fn)
        })

    df_sweep = pd.DataFrame(sweep_records)
    df_sweep.to_csv("results/threshold_sweep_data.csv", index=False)
    print("Saved results/threshold_sweep_data.csv")

    # Find optimal thresholds
    best_j_idx = int(df_sweep["Youden_Index_J"].idxmax())
    tau_balanced = float(df_sweep.iloc[best_j_idx]["Threshold"])

    best_acc_idx = int(df_sweep["Accuracy"].idxmax())
    tau_acc = float(df_sweep.iloc[best_acc_idx]["Threshold"])

    print(f"Optimal Balanced Screening Threshold (Max Youden J): tau_balanced = {tau_balanced:.3f}")
    print(f"Optimal High-Accuracy Threshold (Max Val Accuracy):  tau_acc      = {tau_acc:.3f}")

    # 2. Evaluate BOTH on Untouched Held-Out Test Split (1,808 cases)
    test_loader = DataLoader(SIIMDataset(test_df, is_train=False), batch_size=32, shuffle=False, num_workers=0)
    test_probs, test_targets = [], []
    with torch.no_grad():
        for imgs, masks, targets in test_loader:
            imgs = imgs.to(device)
            p_ens = ensemble(imgs)["prob_ensemble"].cpu().numpy()
            test_probs.extend(p_ens)
            test_targets.extend(targets.numpy())

    test_probs = np.array(test_probs)
    test_targets = np.array(test_targets, dtype=int)
    test_auc_roc = float(roc_auc_score(test_targets, test_probs))
    test_auc_pr = float(average_precision_score(test_targets, test_probs))

    # Evaluate at tau_balanced (Screening Model)
    p_bal = (test_probs >= tau_balanced).astype(int)
    cm_bal = confusion_matrix(test_targets, p_bal)
    tn_b, fp_b, fn_b, tp_b = cm_bal.ravel()
    acc_b = float(accuracy_score(test_targets, p_bal))
    prec_b = float(precision_score(test_targets, p_bal, zero_division=0))
    sens_b = float(recall_score(test_targets, p_bal, zero_division=0))
    spec_b = float(tn_b / (tn_b + fp_b))
    f1_b = float(f1_score(test_targets, p_bal, zero_division=0))
    fnr_b = float(fn_b / (tp_b + fn_b))

    # Evaluate at tau_acc (Conservative Model)
    p_acc = (test_probs >= tau_acc).astype(int)
    cm_acc = confusion_matrix(test_targets, p_acc)
    tn_a, fp_a, fn_a, tp_a = cm_acc.ravel()
    acc_a = float(accuracy_score(test_targets, p_acc))
    prec_a = float(precision_score(test_targets, p_acc, zero_division=0))
    sens_a = float(recall_score(test_targets, p_acc, zero_division=0))
    spec_a = float(tn_a / (tn_a + fp_a))
    f1_a = float(f1_score(test_targets, p_acc, zero_division=0))
    fnr_a = float(fn_a / (tp_a + fn_a))

    # Dual Operating Points Table for Imbalanced Test Split
    df_imbalanced_dual = pd.DataFrame([
        {
            "Operating_Point": "Clinical Screening Operating Point (Recommended for Patient Safety)",
            "Decision_Threshold": tau_balanced,
            "Accuracy": round(acc_b, 4),
            "Sensitivity_Recall": round(sens_b, 4),
            "Specificity": round(spec_b, 4),
            "Precision": round(prec_b, 4),
            "F1_Score": round(f1_b, 4),
            "AUC_ROC": round(test_auc_roc, 4),
            "AUC_PR": round(test_auc_pr, 4),
            "False_Negative_Rate": round(fnr_b, 4),
            "True_Positives_TP": int(tp_b),
            "True_Negatives_TN": int(tn_b),
            "False_Positives_FP": int(fp_b),
            "False_Negatives_FN": int(fn_b),
            "Clinical_Use_Case": "Screening triage: minimizes missed life-threatening pneumothoraces"
        },
        {
            "Operating_Point": "High-Accuracy / Conservative Operating Point",
            "Decision_Threshold": tau_acc,
            "Accuracy": round(acc_a, 4),
            "Sensitivity_Recall": round(sens_a, 4),
            "Specificity": round(spec_a, 4),
            "Precision": round(prec_a, 4),
            "F1_Score": round(f1_a, 4),
            "AUC_ROC": round(test_auc_roc, 4),
            "AUC_PR": round(test_auc_pr, 4),
            "False_Negative_Rate": round(fnr_a, 4),
            "True_Positives_TP": int(tp_a),
            "True_Negatives_TN": int(tn_a),
            "False_Positives_FP": int(fp_a),
            "False_Negatives_FN": int(fn_a),
            "Clinical_Use_Case": "Specificity-heavy triage: minimizes false alarm burden on radiologists"
        }
    ])
    df_imbalanced_dual.to_csv("results/metrics_full_imbalanced_hybrid.csv", index=False)
    print("Saved dual operating points to results/metrics_full_imbalanced_hybrid.csv")

    # Balanced Test Subset at tau_balanced vs tau_acc
    pos_idx = np.where(test_targets == 1)[0]
    neg_idx = np.where(test_targets == 0)[0]
    np.random.seed(42)
    sel_neg = np.random.choice(neg_idx, size=len(pos_idx), replace=False)
    bal_idx = np.concatenate([pos_idx, sel_neg])

    b_y_true = test_targets[bal_idx]
    b_probs = test_probs[bal_idx]
    b_auc = float(roc_auc_score(b_y_true, b_probs))
    b_ap = float(average_precision_score(b_y_true, b_probs))

    # Bal at tau_balanced
    b_p_bal = (b_probs >= tau_balanced).astype(int)
    b_cm_bal = confusion_matrix(b_y_true, b_p_bal)
    b_tn_b, b_fp_b, b_fn_b, b_tp_b = b_cm_bal.ravel()

    # Bal at tau_acc
    b_p_acc = (b_probs >= tau_acc).astype(int)
    b_cm_acc = confusion_matrix(b_y_true, b_p_acc)
    b_tn_a, b_fp_a, b_fn_a, b_tp_a = b_cm_acc.ravel()

    df_balanced_dual = pd.DataFrame([
        {
            "Operating_Point": "Clinical Screening Operating Point (Balanced Subset)",
            "Decision_Threshold": tau_balanced,
            "Accuracy": round(float(accuracy_score(b_y_true, b_p_bal)), 4),
            "Sensitivity_Recall": round(float(recall_score(b_y_true, b_p_bal)), 4),
            "Specificity": round(float(b_tn_b / (b_tn_b + b_fp_b)), 4),
            "Precision": round(float(precision_score(b_y_true, b_p_bal, zero_division=0)), 4),
            "F1_Score": round(float(f1_score(b_y_true, b_p_bal, zero_division=0)), 4),
            "AUC_ROC": round(b_auc, 4),
            "AUC_PR": round(b_ap, 4),
            "False_Negative_Rate": round(float(b_fn_b / (b_tp_b + b_fn_b)), 4),
            "True_Positives_TP": int(b_tp_b),
            "True_Negatives_TN": int(b_tn_b),
            "False_Positives_FP": int(b_fp_b),
            "False_Negatives_FN": int(b_fn_b)
        },
        {
            "Operating_Point": "High-Accuracy Operating Point (Balanced Subset)",
            "Decision_Threshold": tau_acc,
            "Accuracy": round(float(accuracy_score(b_y_true, b_p_acc)), 4),
            "Sensitivity_Recall": round(float(recall_score(b_y_true, b_p_acc)), 4),
            "Specificity": round(float(b_tn_a / (b_tn_a + b_fp_a)), 4),
            "Precision": round(float(precision_score(b_y_true, b_p_acc, zero_division=0)), 4),
            "F1_Score": round(float(f1_score(b_y_true, b_p_acc, zero_division=0)), 4),
            "AUC_ROC": round(b_auc, 4),
            "AUC_PR": round(b_ap, 4),
            "False_Negative_Rate": round(float(b_fn_a / (b_tp_a + b_fn_a)), 4),
            "True_Positives_TP": int(b_tp_a),
            "True_Negatives_TN": int(b_tn_a),
            "False_Positives_FP": int(b_fp_a),
            "False_Negatives_FN": int(b_fn_a)
        }
    ])
    df_balanced_dual.to_csv("results/metrics_balanced_subset_hybrid.csv", index=False)
    print("Saved dual operating points to results/metrics_balanced_subset_hybrid.csv")

    # 3. Plot Dual Confusion Matrices Side by Side
    plt.figure(figsize=(13, 5))
    
    # Subplot 1: Clinical Screening (tau = tau_balanced)
    plt.subplot(1, 2, 1)
    cm_mat_b = np.array([[tn_b, fp_b], [fn_b, tp_b]])
    plt.imshow(cm_mat_b, cmap='Blues', interpolation='nearest')
    plt.title(f'1. Clinical Screening Point (tau = {tau_balanced:.3f})\nSensitivity: {sens_b*100:.1f}% | Accuracy: {acc_b*100:.1f}% (FN={fn_b})', fontsize=11, fontweight='bold')
    plt.colorbar()
    classes = ['Normal (0)', 'Pneumothorax (1)']
    plt.xticks([0, 1], classes)
    plt.yticks([0, 1], classes)
    for i in range(2):
        for j in range(2):
            val = cm_mat_b[i, j]
            pct = val / np.sum(cm_mat_b[i, :]) * 100
            color = 'white' if val > np.max(cm_mat_b)/2 else 'black'
            plt.text(j, i, f"{val}\n({pct:.1f}%)", ha="center", va="center", color=color, fontweight='bold')
    plt.ylabel('Ground Truth Label')
    plt.xlabel('Model Predicted Diagnosis')

    # Subplot 2: High-Accuracy Conservative (tau = tau_acc)
    plt.subplot(1, 2, 2)
    cm_mat_a = np.array([[tn_a, fp_a], [fn_a, tp_a]])
    plt.imshow(cm_mat_a, cmap='Blues', interpolation='nearest')
    plt.title(f'2. High-Accuracy Point (tau = {tau_acc:.3f})\nSpecificity: {spec_a*100:.1f}% | Accuracy: {acc_a*100:.1f}% (FP={fp_a})', fontsize=11, fontweight='bold')
    plt.colorbar()
    plt.xticks([0, 1], classes)
    plt.yticks([0, 1], classes)
    for i in range(2):
        for j in range(2):
            val = cm_mat_a[i, j]
            pct = val / np.sum(cm_mat_a[i, :]) * 100
            color = 'white' if val > np.max(cm_mat_a)/2 else 'black'
            plt.text(j, i, f"{val}\n({pct:.1f}%)", ha="center", va="center", color=color, fontweight='bold')
    plt.ylabel('Ground Truth Label')
    plt.xlabel('Model Predicted Diagnosis')
    plt.tight_layout()
    plt.savefig("results/confusion_matrix_hybrid.png", dpi=200)
    plt.close()

    # Save confusion matrix CSV
    df_cm_dual = pd.DataFrame([
        {"Operating_Point": f"Screening (tau={tau_balanced:.3f})", "TN": tn_b, "FP": fp_b, "FN": fn_b, "TP": tp_b, "Sensitivity": f"{sens_b*100:.2f}%", "Specificity": f"{spec_b*100:.2f}%", "Accuracy": f"{acc_b*100:.2f}%"},
        {"Operating_Point": f"High-Accuracy (tau={tau_acc:.3f})", "TN": tn_a, "FP": fp_a, "FN": fn_a, "TP": tp_a, "Sensitivity": f"{sens_a*100:.2f}%", "Specificity": f"{spec_a*100:.2f}%", "Accuracy": f"{acc_a*100:.2f}%"}
    ])
    df_cm_dual.to_csv("results/confusion_matrix_hybrid.csv", index=False)

    # 4. Update Model Config
    model_cfg = {
        "model_architecture": "DualExpertEnsemble_EfficientNetB0_DenseNet121",
        "recommended_clinical_threshold": round(tau_balanced, 3),
        "high_accuracy_threshold": round(tau_acc, 3),
        "optimal_decision_threshold": round(tau_balanced, 3),
        "combination_rule": "Simple Arithmetic Mean of Probabilities (P_ens = 0.5*P_A + 0.5*P_B)",
        "zero_rl_input_to_classifier": True,
        "timestamp": "2026-09-27 15:30:00"
    }
    with open("results/model_config.json", "w") as f:
        json.dump(model_cfg, f, indent=2)

    print("Recalibration complete!")

if __name__ == "__main__":
    main()
