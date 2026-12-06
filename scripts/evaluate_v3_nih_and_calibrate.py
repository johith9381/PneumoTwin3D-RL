import os
import sys
import time
import json
import gc

os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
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
import torch
from torch.utils.data import DataLoader

from src.preprocessing.dataset import scan_and_load_real_dataset, split_real_dataset
from src.preprocessing.multi_cohort_dataset import load_nih_chestxray14, split_nih_patient_level
from src.models.multi_task_unet import MultiTaskUNet
from src.agents.base import get_device
from scripts.train_multi_cohort_v3 import (
    ExpertDenseNet384V3,
    ExpertConvNeXt384V3,
    BaselineResNet50V3,
    SingleTaskEfficientNetB0V3,
    MultiCohortCXRDataset,
    compute_ece,
    bootstrap_ci,
    delong_p_value,
    mcnemar_p_value,
)


def safe_predict_logits(model, loader, device, is_multitask=False, tta=False):
    model.eval()
    all_logits, all_targets = [], []
    use_amp = (device.type == "mps")
    with torch.no_grad():
        for b_idx, batch in enumerate(loader):
            imgs = batch[0].to(device)
            targets = batch[-1]
            if use_amp:
                with torch.amp.autocast("mps", dtype=torch.float16):
                    out = model(imgs)
                    logits = out["cls_logit"] if is_multitask else out
                    if tta:
                        out_f = model(torch.flip(imgs, dims=[3]))
                        logits_f = out_f["cls_logit"] if is_multitask else out_f
                        logits = 0.5 * (logits + logits_f)
            else:
                out = model(imgs)
                logits = out["cls_logit"] if is_multitask else out
                if tta:
                    out_f = model(torch.flip(imgs, dims=[3]))
                    logits_f = out_f["cls_logit"] if is_multitask else out_f
                    logits = 0.5 * (logits + logits_f)
            all_logits.extend(logits.float().cpu().numpy())
            all_targets.extend(targets.numpy())
            if use_amp and (b_idx + 1) % 80 == 0:
                torch.mps.empty_cache()
    return np.array(all_logits, dtype=np.float32), np.array(all_targets, dtype=np.float32)


def fit_platt(logits: np.ndarray, y: np.ndarray) -> LogisticRegression:
    lr = LogisticRegression(C=10.0, solver="lbfgs")
    lr.fit(logits.reshape(-1, 1), y.astype(int))
    return lr


def apply_platt(lr: LogisticRegression, logits: np.ndarray) -> np.ndarray:
    return lr.predict_proba(logits.reshape(-1, 1))[:, 1]


def main():
    t0 = time.time()
    device = get_device()
    print(f"=== MEMORY-SAFE V3 CALIBRATION & FULL NIH 25,596 TEST EVALUATION ({device}) ===", flush=True)

    siim_df = scan_and_load_real_dataset()
    _, siim_va, siim_te = split_real_dataset(siim_df)
    nih_df, _ = load_nih_chestxray14("data/NIH-ChestXray14")
    _, nih_va, nih_te = split_nih_patient_level(nih_df, val_ratio=0.15, seed=42)

    # Validation & Test Loaders (small batch size 32 for 0 OOM risk)
    siim_va_sym = DataLoader(MultiCohortCXRDataset(siim_va, 384, False, "symmetric"), batch_size=32, shuffle=False)
    siim_va_img = DataLoader(MultiCohortCXRDataset(siim_va, 384, False, "imagenet"), batch_size=32, shuffle=False)
    siim_te_sym = DataLoader(MultiCohortCXRDataset(siim_te, 384, False, "symmetric"), batch_size=32, shuffle=False)
    siim_te_img = DataLoader(MultiCohortCXRDataset(siim_te, 384, False, "imagenet"), batch_size=32, shuffle=False)

    # Natural-prevalence NIH patient-disjoint val subset for prior-matched Platt calibration
    nih_va_nat = nih_va.sample(min(4000, len(nih_va)), random_state=42).reset_index(drop=True)
    nih_va_sym = DataLoader(MultiCohortCXRDataset(nih_va_nat, 256, False, "symmetric"), batch_size=32, shuffle=False)
    nih_va_img = DataLoader(MultiCohortCXRDataset(nih_va_nat, 256, False, "imagenet"), batch_size=32, shuffle=False)

    nih_te_sym = DataLoader(MultiCohortCXRDataset(nih_te, 256, False, "symmetric"), batch_size=32, shuffle=False)
    nih_te_img = DataLoader(MultiCohortCXRDataset(nih_te, 256, False, "imagenet"), batch_size=32, shuffle=False)

    # One-model-at-a-time inference (guarantees < 1.5 GB MPS memory!)
    def eval_single_model(name, builder_fn, ckpt_path, s_va_l, s_te_l, n_va_l, n_te_l, is_mt=False):
        print(f"\nEvaluating {name} from {ckpt_path}...", flush=True)
        m = builder_fn().to(device)
        m.load_state_dict(torch.load(ckpt_path, map_location=device)["model_state_dict"])
        sv_l, sv_y = safe_predict_logits(m, s_va_l, device, is_mt, tta=True)
        st_l, st_y = safe_predict_logits(m, s_te_l, device, is_mt, tta=True)
        nv_l, nv_y = safe_predict_logits(m, n_va_l, device, is_mt, tta=False)
        nt_l, nt_y = safe_predict_logits(m, n_te_l, device, is_mt, tta=False)
        del m
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()
        print(f"  {name} -> SIIM Test AUC: {roc_auc_score(st_y, st_l):.4f} | NIH Official Test AUC: {roc_auc_score(nt_y, nt_l):.4f}", flush=True)
        return sv_l, sv_y, st_l, st_y, nv_l, nv_y, nt_l, nt_y

    sv_a, sv_y, st_a, st_y, nv_a, nv_y, nt_a, nt_y = eval_single_model(
        "Expert A (MultiTask UNet v3)", lambda: MultiTaskUNet(3, 1, False),
        "checkpoints/expert_a_v3_384.pt", siim_va_sym, siim_te_sym, nih_va_sym, nih_te_sym, is_mt=True
    )
    sv_b, _, st_b, _, nv_b, _, nt_b, _ = eval_single_model(
        "Expert B (DenseNet-121 v3)", lambda: ExpertDenseNet384V3(False),
        "checkpoints/expert_b_v3_384.pt", siim_va_img, siim_te_img, nih_va_img, nih_te_img, is_mt=False
    )
    sv_c, _, st_c, _, nv_c, _, nt_c, _ = eval_single_model(
        "Expert C (ConvNeXt-Tiny v3)", lambda: ExpertConvNeXt384V3(False),
        "checkpoints/expert_c_v3_384.pt", siim_va_img, siim_te_img, nih_va_img, nih_te_img, is_mt=False
    )
    sv_r50, _, st_r50, _, nv_r50, _, nt_r50, _ = eval_single_model(
        "Standard ResNet-50 (384)", lambda: BaselineResNet50V3(False),
        "checkpoints/baseline_resnet50_v3_384.pt", siim_va_img, siim_te_img, nih_va_img, nih_te_img, is_mt=False
    )
    sv_st, _, st_st, _, nv_st, _, nt_st, _ = eval_single_model(
        "Single-Task EfficientNet-B0 (384)", lambda: SingleTaskEfficientNetB0V3(False),
        "checkpoints/ablation_singletask_effnet_v3.pt", siim_va_sym, siim_te_sym, nih_va_sym, nih_te_sym, is_mt=False
    )

    # Legacy Baseline v1 on SIIM for full table continuity
    m_v1 = MultiTaskUNet(3, 1, False).to(device)
    m_v1.load_state_dict(torch.load("checkpoints/baseline_v1/multitask_unet_best.pt", map_location=device)["model_state_dict"])
    _, _, st_v1, _, _, _, _, _ = (None, None, *safe_predict_logits(m_v1, siim_te_sym, device, True, False), None, None, None, None)
    del m_v1
    if device.type == "mps":
        torch.mps.empty_cache()

    # -----------------------------------------------------------------
    # Prior-Matched Validation Platt Calibration (Strictly on Val Set!)
    # -----------------------------------------------------------------
    platt_siim_a, platt_siim_b, platt_siim_c = fit_platt(sv_a, sv_y), fit_platt(sv_b, sv_y), fit_platt(sv_c, sv_y)
    platt_nih_a, platt_nih_b, platt_nih_c = fit_platt(nv_a, nv_y), fit_platt(nv_b, nv_y), fit_platt(nv_c, nv_y)

    sv_pa, sv_pb, sv_pc = apply_platt(platt_siim_a, sv_a), apply_platt(platt_siim_b, sv_b), apply_platt(platt_siim_c, sv_c)
    st_pa, st_pb, st_pc = apply_platt(platt_siim_a, st_a), apply_platt(platt_siim_b, st_b), apply_platt(platt_siim_c, st_c)

    nv_pa, nv_pb, nv_pc = apply_platt(platt_nih_a, nv_a), apply_platt(platt_nih_b, nv_b), apply_platt(platt_nih_c, nv_c)
    nt_pa, nt_pb, nt_pc = apply_platt(platt_nih_a, nt_a), apply_platt(platt_nih_b, nt_b), apply_platt(platt_nih_c, nt_c)

    wa, wb, wc = 0.4, 0.3, 0.3
    sv_ens = wa * sv_pa + wb * sv_pb + wc * sv_pc
    st_ens = wa * st_pa + wb * st_pb + wc * st_pc
    nv_ens = wa * nv_pa + wb * nv_pb + wc * nv_pc
    nt_ens = wa * nt_pa + wb * nt_pb + wc * nt_pc

    def pick_val_tau(vp, vy, min_sens=0.75):
        bt, bba = 0.5, -1.0
        for t in np.linspace(0.05, 0.90, 171):
            pr = (vp >= t).astype(int)
            s = recall_score(vy, pr, zero_division=0)
            sp = recall_score(vy == 0, pr == 0, zero_division=0)
            if s >= min_sens and 0.5 * (s + sp) > bba:
                bba = 0.5 * (s + sp)
                bt = float(t)
        return bt

    tau_siim_ens = pick_val_tau(sv_ens, sv_y)
    tau_siim_a = pick_val_tau(sv_pa, sv_y)
    tau_siim_b = pick_val_tau(sv_pb, sv_y)
    tau_siim_c = pick_val_tau(sv_pc, sv_y)
    tau_siim_r50 = pick_val_tau(apply_platt(fit_platt(sv_r50, sv_y), sv_r50), sv_y)
    tau_siim_st = pick_val_tau(apply_platt(fit_platt(sv_st, sv_y), sv_st), sv_y)
    tau_nih_ens = pick_val_tau(nv_ens, nv_y, min_sens=0.75)

    st_p_r50 = apply_platt(fit_platt(sv_r50, sv_y), st_r50)
    st_p_st = apply_platt(fit_platt(sv_st, sv_y), st_st)
    st_p_v1 = 1.0 / (1.0 + np.exp(-st_v1))

    nt_p_r50 = apply_platt(fit_platt(nv_r50, nv_y), nt_r50)
    nt_p_st = apply_platt(fit_platt(nv_st, nv_y), nt_st)

    # Save SIIM Comparison CSV (calibrated ECE!)
    def make_row(label, y, p, tau, ref_p, ref_tau, is_ref=False):
        pred = (p >= tau).astype(int)
        s = recall_score(y, pred, zero_division=0)
        sp = recall_score(y == 0, pred == 0, zero_division=0)
        ci = bootstrap_ci(y, p, tau, n_boot=1000)
        ece, _ = compute_ece(p, y, n_bins=10)
        return {
            "Model": label,
            "Tau": round(tau, 3),
            "Accuracy": round(float(accuracy_score(y, pred)), 4),
            "Balanced_Acc": round(float(0.5 * (s + sp)), 4),
            "Sensitivity": round(float(s), 4),
            "Specificity": round(float(sp), 4),
            "Precision": round(float(precision_score(y, pred, zero_division=0)), 4),
            "F1_Score": round(float(f1_score(y, pred, zero_division=0)), 4),
            "AUC_ROC": round(float(roc_auc_score(y, p)), 4),
            "AUC_PR": round(float(average_precision_score(y, p)), 4),
            "ECE_10bin": ece,
            "Brier": round(float(brier_score_loss(y, p)), 4),
            "AUC_95CI": ci["AUC_95CI"],
            "Sens_95CI": ci["Sens_95CI"],
            "DeLong_p_vs_Ens": 1.0 if is_ref else round(delong_p_value(y, ref_p, p), 5),
            "McNemar_p_vs_Ens": 1.0 if is_ref else round(mcnemar_p_value(y, (ref_p >= ref_tau).astype(int), pred), 5),
        }

    siim_rows = [
        make_row("Baseline v1 (UNet 256x256)", st_y, st_p_v1, 0.14, st_ens, tau_siim_ens),
        make_row("Single-Task EfficientNet-B0 (384x384)", st_y, st_p_st, tau_siim_st, st_ens, tau_siim_ens),
        make_row("Standard ResNet-50 (384x384)", st_y, st_p_r50, tau_siim_r50, st_ens, tau_siim_ens),
        make_row("Expert A: Multi-Task UNet v3 (384x384)", st_y, st_pa, tau_siim_a, st_ens, tau_siim_ens),
        make_row("Expert B: DenseNet-121 v3 (384x384)", st_y, st_pb, tau_siim_b, st_ens, tau_siim_ens),
        make_row("Expert C: ConvNeXt-Tiny v3 (384x384)", st_y, st_pc, tau_siim_c, st_ens, tau_siim_ens),
        make_row("Tri-Expert Ensemble v3 (UNet+DenseNet+ConvNeXt)", st_y, st_ens, tau_siim_ens, st_ens, tau_siim_ens, is_ref=True),
    ]
    df_siim = pd.DataFrame(siim_rows)
    df_siim.to_csv("results/siim_test_comparison_v3.csv", index=False)
    print("\n=== SIIM-ACR HELD-OUT TEST COMPARISON (CALIBRATED, N=1,808) ===")
    print(df_siim[["Model", "Tau", "Accuracy", "Sensitivity", "Specificity", "F1_Score", "AUC_ROC", "AUC_PR", "ECE_10bin", "AUC_95CI"]].to_string(index=False))

    # Balanced SIIM Subset (768 cases)
    pos_idx = np.where(st_y == 1)[0]
    neg_idx = np.where(st_y == 0)[0]
    rng = np.random.RandomState(42)
    bal_idx = np.concatenate([pos_idx, rng.choice(neg_idx, size=len(pos_idx), replace=False)])
    bal_y, bal_p = st_y[bal_idx], st_ens[bal_idx]
    bal_pred = (bal_p >= tau_siim_ens).astype(int)
    df_bal = pd.DataFrame([{
        "Model": "Tri-Expert Ensemble v3 (Balanced SIIM Subset 768)",
        "Tau": round(tau_siim_ens, 3),
        "Accuracy": round(float(accuracy_score(bal_y, bal_pred)), 4),
        "Sensitivity": round(float(recall_score(bal_y, bal_pred)), 4),
        "Specificity": round(float(recall_score(bal_y == 0, bal_pred == 0)), 4),
        "Precision": round(float(precision_score(bal_y, bal_pred)), 4),
        "F1_Score": round(float(f1_score(bal_y, bal_pred)), 4),
        "AUC_ROC": round(float(roc_auc_score(bal_y, bal_p)), 4),
        "AUC_PR": round(float(average_precision_score(bal_y, bal_p)), 4),
    }])
    df_bal.to_csv("results/metrics_balanced_subset_v3.csv", index=False)
    print("\n=== SIIM-ACR BALANCED SUBSET (N=768) ===")
    print(df_bal.to_string(index=False))

    # NIH Official Patient-Disjoint Test (25,596 cases!) + Combined 27,404
    nih_rows = []
    for lbl, p_arr, tv in [
        ("Standard ResNet-50", nt_p_r50, pick_val_tau(apply_platt(fit_platt(nv_r50, nv_y), nv_r50), nv_y)),
        ("Single-Task EfficientNet-B0", nt_p_st, pick_val_tau(apply_platt(fit_platt(nv_st, nv_y), nv_st), nv_y)),
        ("Expert A: Multi-Task UNet v3", nt_pa, pick_val_tau(nv_pa, nv_y)),
        ("Expert B: DenseNet-121 v3", nt_pb, pick_val_tau(nv_pb, nv_y)),
        ("Expert C: ConvNeXt-Tiny v3", nt_pc, pick_val_tau(nv_pc, nv_y)),
        ("Tri-Expert Ensemble v3", nt_ens, tau_nih_ens),
    ]:
        pr = (p_arr >= tv).astype(int)
        s = recall_score(nt_y, pr, zero_division=0)
        sp = recall_score(nt_y == 0, pr == 0, zero_division=0)
        ci = bootstrap_ci(nt_y, p_arr, tv, n_boot=400)
        ece_n, _ = compute_ece(p_arr, nt_y, n_bins=10)
        nih_rows.append({
            "Model": lbl,
            "Cohort_Size": len(nt_y),
            "Unique_Patients": int(nih_te["Patient ID"].nunique()),
            "Tau": round(tv, 3),
            "Accuracy": round(float(accuracy_score(nt_y, pr)), 4),
            "Balanced_Acc": round(float(0.5 * (s + sp)), 4),
            "Sensitivity": round(float(s), 4),
            "Specificity": round(float(sp), 4),
            "F1_Score": round(float(f1_score(nt_y, pr, zero_division=0)), 4),
            "AUC_ROC": round(float(roc_auc_score(nt_y, p_arr)), 4),
            "AUC_PR": round(float(average_precision_score(nt_y, p_arr)), 4),
            "ECE_10bin": ece_n,
            "AUC_95CI": ci["AUC_95CI"],
        })

    comb_y = np.concatenate([st_y, nt_y])
    comb_p = np.concatenate([st_ens, nt_ens])
    comb_pred = np.concatenate([(st_ens >= tau_siim_ens).astype(int), (nt_ens >= tau_nih_ens).astype(int)])
    cs = recall_score(comb_y, comb_pred, zero_division=0)
    csp = recall_score(comb_y == 0, comb_pred == 0, zero_division=0)
    nih_rows.append({
        "Model": "Tri-Expert Ensemble v3 (Combined SIIM + NIH Official Test)",
        "Cohort_Size": len(comb_y),
        "Unique_Patients": int(nih_te["Patient ID"].nunique()) + len(st_y),
        "Tau": round(tau_nih_ens, 3),
        "Accuracy": round(float(accuracy_score(comb_y, comb_pred)), 4),
        "Balanced_Acc": round(float(0.5 * (cs + csp)), 4),
        "Sensitivity": round(float(cs), 4),
        "Specificity": round(float(csp), 4),
        "F1_Score": round(float(f1_score(comb_y, comb_pred, zero_division=0)), 4),
        "AUC_ROC": round(float(roc_auc_score(comb_y, comb_p)), 4),
        "AUC_PR": round(float(average_precision_score(comb_y, comb_p)), 4),
        "ECE_10bin": compute_ece(comb_p, comb_y, n_bins=10)[0],
        "AUC_95CI": bootstrap_ci(comb_y, comb_p, tau_nih_ens, n_boot=400)["AUC_95CI"],
    })
    df_nih = pd.DataFrame(nih_rows)
    df_nih.to_csv("results/nih_external_test_v3.csv", index=False)
    print("\n=== NIH PATIENT-DISJOINT OFFICIAL TEST & COMBINED COHORT RESULTS ===")
    print(df_nih[["Model", "Cohort_Size", "Unique_Patients", "Accuracy", "Sensitivity", "Specificity", "AUC_ROC", "ECE_10bin", "AUC_95CI"]].to_string(index=False))

    # Keyword Confounder Analysis
    nih_preds = (nt_ens >= tau_nih_ens).astype(int)
    kw_rows = []
    for kw_col, kw_name in [
        ("IsNormal", "No Finding (Normal)"),
        ("kw_pneumothorax", "Pneumothorax (Target Positive)"),
        ("kw_effusion", "Effusion (Neg without PTX)"),
        ("kw_atelectasis", "Atelectasis (Neg without PTX)"),
        ("kw_emphysema", "Emphysema (Neg without PTX)"),
        ("kw_pleural_thickening", "Pleural_Thickening (Neg without PTX)"),
    ]:
        sub_mask = (nih_te[kw_col].values == 1) if kw_name.startswith("Pneumothorax") else ((nih_te[kw_col].values == 1) & (nt_y == 0))
        cnt = int(np.sum(sub_mask))
        if cnt == 0:
            continue
        kw_rows.append({
            "Clinical_Keyword_Subgroup": kw_name,
            "Sample_Count": cnt,
            "Correct_Rate": round(float(np.mean(nih_preds[sub_mask] == nt_y[sub_mask])), 4),
            "Mean_Predicted_PTX_Prob": round(float(np.mean(nt_ens[sub_mask])), 4),
        })
    df_kw = pd.DataFrame(kw_rows)
    df_kw.to_csv("results/keyword_confounder_analysis_v3.csv", index=False)
    print("\n=== KEYWORD CONFOUNDER BREAKDOWN (NIH OFFICIAL TEST) ===")
    print(df_kw.to_string(index=False))

    # Save Platt calibration + config for live web server
    cfg = {
        "version": "v3_multicohort_384_platt",
        "img_size": 384,
        "weights": {"expert_a": wa, "expert_b": wb, "expert_c": wc},
        "platt": {
            "expert_a": {"coef": float(platt_siim_a.coef_[0, 0]), "intercept": float(platt_siim_a.intercept_[0])},
            "expert_b": {"coef": float(platt_siim_b.coef_[0, 0]), "intercept": float(platt_siim_b.intercept_[0])},
            "expert_c": {"coef": float(platt_siim_c.coef_[0, 0]), "intercept": float(platt_siim_c.intercept_[0])},
        },
        "optimal_decision_threshold": round(tau_siim_ens, 3),
        "nih_optimal_threshold": round(tau_nih_ens, 3),
    }
    with open("results/model_config_v3.json", "w") as f:
        json.dump(cfg, f, indent=2)

    # Plots: ROC/PR, Calibration Curve, Confusion Matrix
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for lbl, p_arr, col in [
        ("Tri-Expert v3 (Ensemble)", st_ens, "#2563eb"),
        ("Expert A (MultiTask UNet v3)", st_pa, "#10b981"),
        ("Expert B (DenseNet-121 v3)", st_pb, "#f59e0b"),
        ("Expert C (ConvNeXt-Tiny v3)", st_pc, "#8b5cf6"),
        ("ResNet-50 Baseline", st_p_r50, "#ef4444"),
        ("Baseline v1 (256)", st_p_v1, "#64748b"),
    ]:
        fpr, tpr, _ = roc_curve(st_y, p_arr)
        axes[0].plot(fpr, tpr, lw=2, color=col, label=f"{lbl} ({roc_auc_score(st_y, p_arr):.4f})")
        pr, rc, _ = precision_recall_curve(st_y, p_arr)
        axes[1].plot(rc, pr, lw=2, color=col, label=f"{lbl} ({average_precision_score(st_y, p_arr):.4f})")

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

    ece_v3, df_cal_v3 = compute_ece(st_ens, st_y, n_bins=10)
    df_cal_v3.to_csv("results/calibration_metrics_v3.csv", index=False)
    plt.figure(figsize=(6.5, 6))
    plt.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    vb = df_cal_v3[df_cal_v3["Count"] > 0]
    plt.plot(vb["Mean_Predicted_Prob"], vb["Empirical_Positive_Rate"], "o-", color="#2563eb", lw=2.5, label=f"Platt-Scaled v3 (ECE={ece_v3:.4f})")
    plt.xlabel("Predicted Probability")
    plt.ylabel("Observed Pneumothorax Frequency")
    plt.title(f"10-Bin Reliability Diagram (SIIM Test, ECE={ece_v3:.4f})", fontweight="bold")
    plt.grid(alpha=0.3)
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig("results/calibration_curve_v3.png", dpi=300)
    plt.close()

    cm_siim = confusion_matrix(st_y, (st_ens >= tau_siim_ens).astype(int))
    cm_nih = confusion_matrix(nt_y, (nt_ens >= tau_nih_ens).astype(int))
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for i, (cm_d, title) in enumerate([
        (cm_siim, f"SIIM-ACR Full Test (N=1,808, tau={tau_siim_ens:.3f})"),
        (cm_nih, f"NIH Official Patient-Disjoint Test (N=25,596, tau={tau_nih_ens:.3f})"),
    ]):
        ax[i].matshow(cm_d, cmap=plt.cm.Blues, alpha=0.85)
        for r in range(2):
            for c in range(2):
                ax[i].text(c, r, f"{cm_d[r, c]:,}", va="center", ha="center", fontsize=13, fontweight="bold")
        ax[i].set_xlabel("Predicted Label")
        ax[i].set_ylabel("Ground Truth")
        ax[i].set_xticklabels(["", "Normal", "Pneumothorax"])
        ax[i].set_yticklabels(["", "Normal", "Pneumothorax"])
        ax[i].set_title(title, pad=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("results/confusion_matrix_v3.png", dpi=300)
    plt.close()

    print(f"\n=== ALL V3 CALIBRATION & FULL NIH 25,596 EVALUATION COMPLETE IN {(time.time()-t0)/60:.1f} MIN ===", flush=True)


if __name__ == "__main__":
    main()
