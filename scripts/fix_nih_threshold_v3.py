import os
import sys
import time
import json
import gc

os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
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
)
from scripts.evaluate_v3_nih_and_calibrate import safe_predict_logits, fit_platt, apply_platt


def pick_val_tau_fine(vp: np.ndarray, vy: np.ndarray, min_sens: float = 0.75) -> float:
    """Sweeps validation thresholds over [0.005, 0.80] so low-prevalence calibrated cohorts never miss sensitivity."""
    bt, bba = None, -1.0
    for t in np.linspace(0.005, 0.80, 319):
        pr = (vp >= t).astype(int)
        s = recall_score(vy, pr, zero_division=0)
        sp = recall_score(vy == 0, pr == 0, zero_division=0)
        ba = 0.5 * (s + sp)
        if s >= min_sens and ba > bba:
            bba = ba
            bt = float(t)
    if bt is None:
        # Fallback: maximize Youden J without constraint
        for t in np.linspace(0.005, 0.80, 319):
            pr = (vp >= t).astype(int)
            s = recall_score(vy, pr, zero_division=0)
            sp = recall_score(vy == 0, pr == 0, zero_division=0)
            ba = 0.5 * (s + sp)
            if ba > bba:
                bba = ba
                bt = float(t)
    return float(bt)


def main():
    t0 = time.time()
    device = get_device()
    print(f"=== RE-EVALUATING NIH 25,596 TEST THRESHOLDS (FINE RANGE [0.005, 0.80]) ON {device} ===", flush=True)

    siim_df = scan_and_load_real_dataset()
    _, siim_va, siim_te = split_real_dataset(siim_df)
    nih_df, _ = load_nih_chestxray14("data/NIH-ChestXray14")
    _, nih_va, nih_te = split_nih_patient_level(nih_df, val_ratio=0.15, seed=42)

    siim_va_sym = DataLoader(MultiCohortCXRDataset(siim_va, 384, False, "symmetric"), batch_size=32, shuffle=False)
    siim_va_img = DataLoader(MultiCohortCXRDataset(siim_va, 384, False, "imagenet"), batch_size=32, shuffle=False)
    siim_te_sym = DataLoader(MultiCohortCXRDataset(siim_te, 384, False, "symmetric"), batch_size=32, shuffle=False)
    siim_te_img = DataLoader(MultiCohortCXRDataset(siim_te, 384, False, "imagenet"), batch_size=32, shuffle=False)

    nih_va_nat = nih_va.sample(min(4000, len(nih_va)), random_state=42).reset_index(drop=True)
    nih_va_sym = DataLoader(MultiCohortCXRDataset(nih_va_nat, 256, False, "symmetric"), batch_size=48, shuffle=False)
    nih_va_img = DataLoader(MultiCohortCXRDataset(nih_va_nat, 256, False, "imagenet"), batch_size=48, shuffle=False)
    nih_te_sym = DataLoader(MultiCohortCXRDataset(nih_te, 256, False, "symmetric"), batch_size=48, shuffle=False)
    nih_te_img = DataLoader(MultiCohortCXRDataset(nih_te, 256, False, "imagenet"), batch_size=48, shuffle=False)

    def run_m(name, fn, ckpt, sv_l, st_l, nv_l, nt_l, is_mt=False):
        print(f"Evaluating {name}...", flush=True)
        m = fn().to(device)
        m.load_state_dict(torch.load(ckpt, map_location=device)["model_state_dict"])
        sv, sv_y = safe_predict_logits(m, sv_l, device, is_mt, tta=True)
        st, st_y = safe_predict_logits(m, st_l, device, is_mt, tta=True)
        nv, nv_y = safe_predict_logits(m, nv_l, device, is_mt, tta=False)
        nt, nt_y = safe_predict_logits(m, nt_l, device, is_mt, tta=False)
        del m
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()
        return sv, sv_y, st, st_y, nv, nv_y, nt, nt_y

    sv_a, sv_y, st_a, st_y, nv_a, nv_y, nt_a, nt_y = run_m(
        "Expert A", lambda: MultiTaskUNet(3, 1, False), "checkpoints/expert_a_v3_384.pt",
        siim_va_sym, siim_te_sym, nih_va_sym, nih_te_sym, is_mt=True
    )
    sv_b, _, st_b, _, nv_b, _, nt_b, _ = run_m(
        "Expert B", lambda: ExpertDenseNet384V3(False), "checkpoints/expert_b_v3_384.pt",
        siim_va_img, siim_te_img, nih_va_img, nih_te_img
    )
    sv_c, _, st_c, _, nv_c, _, nt_c, _ = run_m(
        "Expert C", lambda: ExpertConvNeXt384V3(False), "checkpoints/expert_c_v3_384.pt",
        siim_va_img, siim_te_img, nih_va_img, nih_te_img
    )
    sv_r, _, st_r, _, nv_r, _, nt_r, _ = run_m(
        "ResNet-50", lambda: BaselineResNet50V3(False), "checkpoints/baseline_resnet50_v3_384.pt",
        siim_va_img, siim_te_img, nih_va_img, nih_te_img
    )
    sv_st, _, st_st, _, nv_st, _, nt_st, _ = run_m(
        "Single-Task EffNet-B0", lambda: SingleTaskEfficientNetB0V3(False), "checkpoints/ablation_singletask_effnet_v3.pt",
        siim_va_sym, siim_te_sym, nih_va_sym, nih_te_sym
    )

    np.savez_compressed(
        "results/v3_cached_predictions.npz",
        sv_a=sv_a, sv_b=sv_b, sv_c=sv_c, sv_r=sv_r, sv_st=sv_st, sv_y=sv_y,
        st_a=st_a, st_b=st_b, st_c=st_c, st_r=st_r, st_st=st_st, st_y=st_y,
        nv_a=nv_a, nv_b=nv_b, nv_c=nv_c, nv_r=nv_r, nv_st=nv_st, nv_y=nv_y,
        nt_a=nt_a, nt_b=nt_b, nt_c=nt_c, nt_r=nt_r, nt_st=nt_st, nt_y=nt_y,
    )

    # Platt scaling on respective validation sets
    pa_s, pb_s, pc_s = fit_platt(sv_a, sv_y), fit_platt(sv_b, sv_y), fit_platt(sv_c, sv_y)
    pa_n, pb_n, pc_n = fit_platt(nv_a, nv_y), fit_platt(nv_b, nv_y), fit_platt(nv_c, nv_y)

    st_pa, st_pb, st_pc = apply_platt(pa_s, st_a), apply_platt(pb_s, st_b), apply_platt(pc_s, st_c)
    sv_pa, sv_pb, sv_pc = apply_platt(pa_s, sv_a), apply_platt(pb_s, sv_b), apply_platt(pc_s, sv_c)

    nt_pa, nt_pb, nt_pc = apply_platt(pa_n, nt_a), apply_platt(pb_n, nt_b), apply_platt(pc_n, nt_c)
    nv_pa, nv_pb, nv_pc = apply_platt(pa_n, nv_a), apply_platt(pb_n, nv_b), apply_platt(pc_n, nv_c)

    wa, wb, wc = 0.4, 0.3, 0.3
    sv_ens = wa * sv_pa + wb * sv_pb + wc * sv_pc
    st_ens = wa * st_pa + wb * st_pb + wc * st_pc
    nv_ens = wa * nv_pa + wb * nv_pb + wc * nv_pc
    nt_ens = wa * nt_pa + wb * nt_pb + wc * nt_pc

    tau_siim = pick_val_tau_fine(sv_ens, sv_y, min_sens=0.75)
    tau_nih = pick_val_tau_fine(nv_ens, nv_y, min_sens=0.75)
    print(f"Fine Validation Thresholds -> SIIM tau={tau_siim:.4f} | NIH tau={tau_nih:.4f}", flush=True)

    # Recompute NIH Official Test table with properly swept sensitivity-preserving thresholds
    nih_rows = []
    for lbl, nv_l, nt_l in [
        ("Standard ResNet-50", nv_r, nt_r),
        ("Single-Task EfficientNet-B0", nv_st, nt_st),
    ]:
        pl = fit_platt(nv_l, nv_y)
        vp = apply_platt(pl, nv_l)
        tp = apply_platt(pl, nt_l)
        tv = pick_val_tau_fine(vp, nv_y, min_sens=0.75)
        pr = (tp >= tv).astype(int)
        s, sp = recall_score(nt_y, pr), recall_score(nt_y == 0, pr == 0)
        nih_rows.append({
            "Model": lbl, "Cohort_Size": len(nt_y), "Unique_Patients": int(nih_te["Patient ID"].nunique()),
            "Tau": round(tv, 4), "Accuracy": round(float(accuracy_score(nt_y, pr)), 4),
            "Balanced_Acc": round(float(0.5 * (s + sp)), 4), "Sensitivity": round(float(s), 4),
            "Specificity": round(float(sp), 4), "F1_Score": round(float(f1_score(nt_y, pr)), 4),
            "AUC_ROC": round(float(roc_auc_score(nt_y, tp)), 4),
            "AUC_PR": round(float(average_precision_score(nt_y, tp)), 4),
            "ECE_10bin": compute_ece(tp, nt_y, 10)[0],
            "AUC_95CI": bootstrap_ci(nt_y, tp, tv, 400)["AUC_95CI"],
        })

    for lbl, vp, tp, tv in [
        ("Expert A: Multi-Task UNet v3", nv_pa, nt_pa, pick_val_tau_fine(nv_pa, nv_y, 0.75)),
        ("Expert B: DenseNet-121 v3", nv_pb, nt_pb, pick_val_tau_fine(nv_pb, nv_y, 0.75)),
        ("Expert C: ConvNeXt-Tiny v3", nv_pc, nt_pc, pick_val_tau_fine(nv_pc, nv_y, 0.75)),
        ("Tri-Expert Ensemble v3", nv_ens, nt_ens, tau_nih),
    ]:
        pr = (tp >= tv).astype(int)
        s, sp = recall_score(nt_y, pr), recall_score(nt_y == 0, pr == 0)
        nih_rows.append({
            "Model": lbl, "Cohort_Size": len(nt_y), "Unique_Patients": int(nih_te["Patient ID"].nunique()),
            "Tau": round(tv, 4), "Accuracy": round(float(accuracy_score(nt_y, pr)), 4),
            "Balanced_Acc": round(float(0.5 * (s + sp)), 4), "Sensitivity": round(float(s), 4),
            "Specificity": round(float(sp), 4), "F1_Score": round(float(f1_score(nt_y, pr)), 4),
            "AUC_ROC": round(float(roc_auc_score(nt_y, tp)), 4),
            "AUC_PR": round(float(average_precision_score(nt_y, tp)), 4),
            "ECE_10bin": compute_ece(tp, nt_y, 10)[0],
            "AUC_95CI": bootstrap_ci(nt_y, tp, tv, 400)["AUC_95CI"],
        })

    # Combined 27,404-case summary using cohort-specific validation thresholds
    comb_y = np.concatenate([st_y, nt_y])
    comb_p = np.concatenate([st_ens, nt_ens])
    comb_pred = np.concatenate([(st_ens >= tau_siim).astype(int), (nt_ens >= tau_nih).astype(int)])
    cs, csp = recall_score(comb_y, comb_pred), recall_score(comb_y == 0, comb_pred == 0)
    nih_rows.append({
        "Model": "Tri-Expert Ensemble v3 (Combined SIIM + NIH Official Test)",
        "Cohort_Size": len(comb_y), "Unique_Patients": int(nih_te["Patient ID"].nunique()) + len(st_y),
        "Tau": round(tau_nih, 4), "Accuracy": round(float(accuracy_score(comb_y, comb_pred)), 4),
        "Balanced_Acc": round(float(0.5 * (cs + csp)), 4), "Sensitivity": round(float(cs), 4),
        "Specificity": round(float(csp), 4), "F1_Score": round(float(f1_score(comb_y, comb_pred)), 4),
        "AUC_ROC": round(float(roc_auc_score(comb_y, comb_p)), 4),
        "AUC_PR": round(float(average_precision_score(comb_y, comb_p)), 4),
        "ECE_10bin": compute_ece(comb_p, comb_y, 10)[0],
        "AUC_95CI": bootstrap_ci(comb_y, comb_p, tau_nih, 400)["AUC_95CI"],
    })
    df_nih = pd.DataFrame(nih_rows)
    df_nih.to_csv("results/nih_external_test_v3.csv", index=False)
    print("\n=== UPDATED NIH PATIENT-DISJOINT TEST RESULTS ===")
    print(df_nih[["Model", "Cohort_Size", "Tau", "Accuracy", "Balanced_Acc", "Sensitivity", "Specificity", "AUC_ROC", "ECE_10bin"]].to_string(index=False))

    # Keyword Confounder Analysis
    nih_preds = (nt_ens >= tau_nih).astype(int)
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
        if cnt > 0:
            kw_rows.append({
                "Clinical_Keyword_Subgroup": kw_name,
                "Sample_Count": cnt,
                "Correct_Rate": round(float(np.mean(nih_preds[sub_mask] == nt_y[sub_mask])), 4),
                "Mean_Predicted_PTX_Prob": round(float(np.mean(nt_ens[sub_mask])), 4),
            })
    pd.DataFrame(kw_rows).to_csv("results/keyword_confounder_analysis_v3.csv", index=False)

    # Update confusion matrix plot
    cm_siim = confusion_matrix(st_y, (st_ens >= tau_siim).astype(int))
    cm_nih = confusion_matrix(nt_y, (nt_ens >= tau_nih).astype(int))
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for i, (cm_d, title) in enumerate([
        (cm_siim, f"SIIM-ACR Held-Out Test (N=1,808, tau={tau_siim:.3f})"),
        (cm_nih, f"NIH Official Patient-Disjoint Test (N=25,596, tau={tau_nih:.3f})"),
    ]):
        ax[i].matshow(cm_d, cmap=plt.cm.Blues, alpha=0.85)
        for r in range(2):
            for c in range(2):
                ax[i].text(c, r, f"{cm_d[r, c]:,}", va="center", ha="center", fontsize=13, fontweight="bold")
        ax[i].set_xlabel("Predicted Label")
        ax[i].set_ylabel("Ground Truth")
        ax[i].set_xticks([0, 1])
        ax[i].set_yticks([0, 1])
        ax[i].set_xticklabels(["Normal", "Pneumothorax"])
        ax[i].set_yticklabels(["Normal", "Pneumothorax"])
        ax[i].set_title(title, pad=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("results/confusion_matrix_v3.png", dpi=300)
    plt.close()

    with open("results/model_config_v3.json", "r") as f:
        cfg = json.load(f)
    cfg["optimal_decision_threshold"] = round(tau_siim, 4)
    cfg["nih_optimal_threshold"] = round(tau_nih, 4)
    with open("results/model_config_v3.json", "w") as f:
        json.dump(cfg, f, indent=2)

    print(f"Done in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
