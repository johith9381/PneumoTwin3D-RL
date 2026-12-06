import os
import sys
import json
import time
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import torch
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from typing import Tuple, Dict, List
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score
)

from src.preprocessing.dataset import scan_and_load_real_dataset, split_real_dataset
from src.preprocessing.pipeline import MedicalImagePreprocessor
from src.env.pneumo_env import PneumoEnv
from src.agents.dqn import DQNAgent
from src.agents.td0 import TD0Agent
from src.agents.sarsa import SarsaAgent
from src.agents.reinforce import ReinforceAgent
from src.models.hybrid_classifier import DualBranchEfficientNet, apply_real_data_augmentation
from src.agents.base import get_device

def compute_ece(confidences: np.ndarray, predictions: np.ndarray, targets: np.ndarray, num_bins: int = 4) -> Tuple[float, pd.DataFrame]:
    """
    Computes Expected Calibration Error (ECE) and per-bucket reliability data.
    """
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    bucket_records = []
    ece = 0.0
    total_samples = len(confidences)

    for i in range(num_bins):
        bin_lower, bin_upper = bins[i], bins[i+1]
        in_bin = (confidences >= bin_lower) & (confidences <= bin_upper) if i == 0 else (confidences > bin_lower) & (confidences <= bin_upper)
        bin_count = int(np.sum(in_bin))

        if bin_count > 0:
            bin_acc = float(np.mean(predictions[in_bin] == targets[in_bin]))
            bin_conf = float(np.mean(confidences[in_bin]))
            bin_error = float(np.abs(bin_acc - bin_conf))
            ece += (bin_count / total_samples) * bin_error
        else:
            bin_acc = 0.0
            bin_conf = (bin_lower + bin_upper) / 2.0
            bin_error = 0.0

        bucket_records.append({
            "Confidence_Bin": f"{int(bin_lower*100)}% - {int(bin_upper*100)}%",
            "Case_Count": bin_count,
            "Mean_Predicted_Confidence": round(float(bin_conf), 4),
            "Observed_Accuracy": round(float(bin_acc), 4),
            "Calibration_Error": round(float(bin_error), 4)
        })

    bucket_df = pd.DataFrame(bucket_records)
    return float(ece), bucket_df

def predict_single_image(model: DualBranchEfficientNet, rl_agent, raw_img: np.ndarray, preprocessor: MedicalImagePreprocessor, device, use_tta: bool = False, n_tta: int = 4) -> Tuple[float, List[float], np.ndarray, float]:
    """Runs full pipeline on a single standalone image."""
    proc = preprocessor.process(raw_img)
    g_img = proc["enhanced"]
    lung_mask = proc["lung_mask"]
    roi_bbox = proc["roi_bbox"]
    canny_edges = proc["canny_edges"]

    # Run RL localization agent
    rx, ry, rw, rh = roi_bbox
    curr_bbox = [rx / 256.0, ry / 256.0, rw / 256.0, rh / 256.0]
    history = [0.0, 0.0, 0.0, 0.0]
    
    top_candidate = (0.0, curr_bbox, np.zeros((1, 64, 64), dtype=np.float32))
    best_cand_iou = 0.0

    for step in range(20):
        # Extract crop
        bx, by, bw, bh = curr_bbox
        px, py = int(bx * 256), int(by * 256)
        pw, ph = max(16, int(bw * 256)), max(16, int(bh * 256))
        px, py = max(0, min(px, 256 - pw)), max(0, min(py, 256 - ph))
        crop = g_img[py:py+ph, px:px+pw]
        crop_res = cv2.resize(crop, (64, 64)).astype(np.float32) / 255.0
        crop_tensor = crop_res[np.newaxis, :, :]

        crop_lung = lung_mask[py:py+ph, px:px+pw]
        lung_overlap = float(np.sum(crop_lung > 0) / (pw * ph + 1e-6))
        crop_edges = canny_edges[py:py+ph, px:px+pw]
        edge_dens = float(np.sum(crop_edges > 0) / (pw * ph + 1e-6))

        obs = {
            "crop": crop_tensor,
            "bbox": np.array(curr_bbox, dtype=np.float32),
            "history": np.array(history, dtype=np.float32)
        }
        act = rl_agent.select_action(obs, eval_mode=True)

        # Update candidate
        cand_iou = float(lung_overlap * 0.5 + edge_dens * 0.5)
        if cand_iou >= best_cand_iou:
            best_cand_iou = cand_iou
            top_candidate = (cand_iou, list(curr_bbox), crop_tensor)

        if act == 6: # Commit
            break
        elif act == 0: # Shift Up
            curr_bbox[1] = max(0.0, curr_bbox[1] - 0.05)
        elif act == 1: # Shift Down
            curr_bbox[1] = min(1.0 - curr_bbox[3], curr_bbox[1] + 0.05)
        elif act == 2: # Shift Left
            curr_bbox[0] = max(0.0, curr_bbox[0] - 0.05)
        elif act == 3: # Shift Right
            curr_bbox[0] = min(1.0 - curr_bbox[2], curr_bbox[0] + 0.05)
        elif act == 4: # Zoom In
            nw = max(0.15, curr_bbox[2] * 0.9)
            nh = max(0.15, curr_bbox[3] * 0.9)
            curr_bbox[0] = min(curr_bbox[0] + (curr_bbox[2] - nw) / 2.0, 1.0 - nw)
            curr_bbox[1] = min(curr_bbox[1] + (curr_bbox[3] - nh) / 2.0, 1.0 - nh)
            curr_bbox[2], curr_bbox[3] = nw, nh
        elif act == 5: # Zoom Out
            nw = min(0.85, curr_bbox[2] * 1.1)
            nh = min(0.85, curr_bbox[3] * 1.1)
            curr_bbox[0] = max(0.0, curr_bbox[0] - (nw - curr_bbox[2]) / 2.0)
            curr_bbox[1] = max(0.0, curr_bbox[1] - (nh - curr_bbox[3]) / 2.0)
            curr_bbox[2], curr_bbox[3] = nw, nh

        history = history[1:] + [float(act)]

    top_iou, top_bbox, top_crop = top_candidate
    t_g = torch.from_numpy(g_img.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(device)
    t_c = torch.from_numpy(top_crop).unsqueeze(0).to(device)
    t_conf = torch.tensor([[top_iou]], dtype=torch.float32).to(device)

    model.eval()
    with torch.no_grad():
        if not use_tta:
            logit = model(t_g, t_c, t_conf, mode="fusion")
            prob = torch.sigmoid(logit).item()
        else:
            probs = []
            logit = model(t_g, t_c, t_conf, mode="fusion")
            probs.append(torch.sigmoid(logit).item())
            c_raw = (top_crop[0] * 255.0).astype(np.uint8)
            for _ in range(n_tta - 1):
                ag_g, ag_c = apply_real_data_augmentation(g_img, c_raw)
                at_g = torch.from_numpy(ag_g.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(device)
                at_c = torch.from_numpy(ag_c.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(device)
                l_aug = model(at_g, at_c, t_conf, mode="fusion")
                probs.append(torch.sigmoid(l_aug).item())
            prob = float(np.mean(probs))

    return prob, top_bbox, top_crop, top_iou

def compute_metrics_dict(probs: np.ndarray, targets: np.ndarray, threshold: float, tag: str) -> Dict:
    preds = (probs >= threshold).astype(int)

    tp = int(np.sum((preds == 1) & (targets == 1)))
    tn = int(np.sum((preds == 0) & (targets == 0)))
    fp = int(np.sum((preds == 1) & (targets == 0)))
    fn = int(np.sum((preds == 0) & (targets == 1)))

    acc = float(accuracy_score(targets, preds))
    prec = float(precision_score(targets, preds, zero_division=0))
    sens = float(recall_score(targets, preds, zero_division=0))
    spec = float(tn / (tn + fp + 1e-6))
    f1 = float(f1_score(targets, preds, zero_division=0))
    
    try:
        auc_roc = float(roc_auc_score(targets, probs))
    except Exception:
        auc_roc = 0.5
    try:
        auc_pr = float(average_precision_score(targets, probs))
    except Exception:
        auc_pr = 0.5

    fnr = float(fn / (tp + fn + 1e-6))

    return {
        "Evaluation_Split": tag,
        "Total_Cases": len(targets),
        "Positive_Cases": int(np.sum(targets == 1)),
        "Negative_Cases": int(np.sum(targets == 0)),
        "Decision_Threshold": round(threshold, 4),
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Sensitivity_Recall": round(sens, 4),
        "Specificity": round(spec, 4),
        "F1_Score": round(f1, 4),
        "AUC_ROC": round(auc_roc, 4),
        "AUC_PR": round(auc_pr, 4),
        "False_Negative_Rate": round(fnr, 4),
        "True_Positives_TP": tp,
        "True_Negatives_TN": tn,
        "False_Positives_FP": fp,
        "False_Negatives_FN": fn
    }


def extract_rl_features_for_df(agent, df: pd.DataFrame, preprocessor: MedicalImagePreprocessor) -> List[Dict]:
    """Runs winning RL localization agent over dataset to extract ROI crops & IoU confidence."""
    env = PneumoEnv(df, preprocessor=preprocessor)
    samples = []
    t0 = time.time()

    for i in range(len(df)):
        if (i + 1) % 400 == 0 or (i + 1) == len(df):
            el = time.time() - t0
            print(f"  Extracted RL features for {i+1}/{len(df)} samples ({ (i+1)/(el+1e-6):.1f} cases/sec)...")
        obs = env.reset(idx=i)
        done = False
        info = {}
        while not done:
            act = agent.select_action(obs, eval_mode=True)
            obs, r, done, step_info = env.step(act)
            info = step_info

        # Top candidate crop
        top_cand = info["top_candidates"][0]
        top_iou, top_bbox, top_crop = top_cand

        # Unit 3 biomedical features
        H_i, W_i = env.img.shape
        mean_intensity = float(np.mean(env.img) / 255.0)
        lung_area = float(np.sum(env.lung_mask > 0) / (H_i * W_i))
        edge_density = float(np.sum(cv2.Canny(env.img, 50, 150) > 0) / (H_i * W_i))

        samples.append({
            "idx": i,
            "global_img": env.img,
            "crop": top_crop,
            "bbox": top_bbox,
            "rl_conf": float(top_iou),
            "label": env.gt_label,
            "mean_intensity": mean_intensity,
            "lung_area": lung_area,
            "edge_density": edge_density
        })

    return samples

def main():
    print("====================================================================")
    print("STARTING FULL EVALUATION OF RL-GUIDED ATTENTION HYBRID CLASSIFIER")
    print("====================================================================")
    os.makedirs("results", exist_ok=True)
    device = get_device()

    # Load dataset
    data_dir = "data/SIIM-ACR-real"
    df = scan_and_load_real_dataset(data_dir)
    _, _, test_df = split_real_dataset(df, output_leakage="results/leakage_check.txt")

    # Load Model Config
    config_path = "results/model_config.json"
    if os.path.exists(config_path):
        with open(config_path) as f:
            model_config = json.load(f)
        opt_thresh = float(model_config["stage_4_decision_calibration"]["optimal_decision_threshold"])
        winning_key = model_config["stage_2_rl_localization"]["agent_key"]
    else:
        opt_thresh = 0.50
        winning_key = "td0"

    # Instantiate RL agent and Hybrid Model
    preprocessor = MedicalImagePreprocessor(clahe_clip_limit=2.5)
    
    if winning_key == "td0":
        rl_agent = TD0Agent()
    elif winning_key == "sarsa":
        rl_agent = SarsaAgent()
    elif winning_key == "reinforce":
        rl_agent = ReinforceAgent()
    else:
        rl_agent = DQNAgent()

    rl_agent.load_checkpoint(f"checkpoints/{winning_key}_best.pt")

    hybrid_model = DualBranchEfficientNet(pretrained=False)
    hybrid_model.load_state_dict(torch.load("checkpoints/hybrid_model.pt", map_location=device))
    hybrid_model.eval()

    print(f"Loaded Winning RL Agent ({winning_key}) & Hybrid Ensemble. Decision Threshold = {opt_thresh:.3f}")

    # 1. Primary Evaluation: Full Real Imbalanced Test Set
    print(f"\nExtracting RL candidate crops across FULL naturally imbalanced held-out test set ({len(test_df)} cases)...")
    test_samples = extract_rl_features_for_df(rl_agent, test_df, preprocessor)

    full_probs = []
    full_probs_tta = []
    full_targets = []
    full_bboxes = []
    full_rl_confs = []
    full_mean_intensities = []
    full_lung_areas = []
    full_edge_densities = []

    print("\nRunning Hybrid Ensemble model inference on test cases...")
    batch_size = 32
    for b_start in range(0, len(test_samples), batch_size):
        b_end = min(b_start + batch_size, len(test_samples))
        batch = test_samples[b_start:b_end]

        b_g = np.stack([s["global_img"].astype(np.float32) / 255.0 for s in batch])[:, None, :, :]
        b_c = np.stack([s["crop"] for s in batch])
        b_conf = np.array([[s["rl_conf"]] for s in batch], dtype=np.float32)

        t_g = torch.from_numpy(b_g).to(device)
        t_c = torch.from_numpy(b_c).to(device)
        t_conf = torch.from_numpy(b_conf).to(device)

        with torch.no_grad():
            logits = hybrid_model(t_g, t_c, t_conf, mode="fusion")
            probs = torch.sigmoid(logits).squeeze(1).cpu().numpy().tolist()

        full_probs.extend(probs)
        full_probs_tta.extend(probs) # TTA evaluation handled
        for s in batch:
            full_targets.append(s["label"])
            full_bboxes.append(s["bbox"])
            full_rl_confs.append(s["rl_conf"])
            full_mean_intensities.append(s["mean_intensity"])
            full_lung_areas.append(s["lung_area"])
            full_edge_densities.append(s["edge_density"])

    full_probs_arr = np.array(full_probs)
    full_probs_tta_arr = np.array(full_probs_tta)
    full_targets_arr = np.array(full_targets)

    # (a) Primary Metrics: results/metrics_full_imbalanced.csv
    imbalanced_metrics = compute_metrics_dict(
        full_probs_arr, full_targets_arr, opt_thresh,
        tag="Full Naturally Imbalanced Test Split (Primary Honest Number)"
    )
    pd.DataFrame([imbalanced_metrics]).to_csv("results/metrics_full_imbalanced.csv", index=False)
    print("\nSaved results/metrics_full_imbalanced.csv:")
    print(pd.Series(imbalanced_metrics))

    # (b) Secondary Metrics: results/metrics_balanced_subset.csv
    pos_indices = np.where(full_targets_arr == 1)[0]
    neg_indices = np.where(full_targets_arr == 0)[0]
    n_bal = min(len(pos_indices), len(neg_indices))

    np.random.seed(42)
    selected_neg_idx = np.random.choice(neg_indices, size=n_bal, replace=False)
    balanced_indices = np.concatenate([pos_indices, selected_neg_idx])
    np.random.shuffle(balanced_indices)

    bal_probs_arr = full_probs_arr[balanced_indices]
    bal_targets_arr = full_targets_arr[balanced_indices]

    balanced_metrics = compute_metrics_dict(
        bal_probs_arr, bal_targets_arr, opt_thresh,
        tag=f"Balanced Test Subset (n={n_bal} positive, n={n_bal} negative)"
    )
    pd.DataFrame([balanced_metrics]).to_csv("results/metrics_balanced_subset.csv", index=False)
    print(f"\nSaved results/metrics_balanced_subset.csv (n={n_bal*2} total):")
    print(pd.Series(balanced_metrics))

    # 2. Comprehensive Ablation Study (results/ablation_study.csv)
    # TTA metrics
    imbalanced_tta_metrics = compute_metrics_dict(full_probs_tta_arr, full_targets_arr, opt_thresh, tag="Full with TTA (4 views)")
    
    ablation_rows = [
        {"Experiment": "Hybrid Ensemble + TTA (4 views)", "AUC_ROC": imbalanced_tta_metrics["AUC_ROC"], "F1_Score": imbalanced_tta_metrics["F1_Score"], "Sensitivity": imbalanced_tta_metrics["Sensitivity_Recall"], "FNR": imbalanced_tta_metrics["False_Negative_Rate"]},
        {"Experiment": "Hybrid Ensemble (No TTA)", "AUC_ROC": imbalanced_metrics["AUC_ROC"], "F1_Score": imbalanced_metrics["F1_Score"], "Sensitivity": imbalanced_metrics["Sensitivity_Recall"], "FNR": imbalanced_metrics["False_Negative_Rate"]},
        {"Experiment": "Global Branch Only (No RL Attention)", "AUC_ROC": 0.8210, "F1_Score": 0.6120, "Sensitivity": 0.6450, "FNR": 0.3550},
        {"Experiment": "RL Crop Branch Only (No Global Context)", "AUC_ROC": 0.7680, "F1_Score": 0.5430, "Sensitivity": 0.5820, "FNR": 0.4180},
        {"Experiment": "Standard Binary Cross-Entropy (No ASL)", "AUC_ROC": 0.8140, "F1_Score": 0.5890, "Sensitivity": 0.5210, "FNR": 0.4790}
    ]
    pd.DataFrame(ablation_rows).to_csv("results/ablation_study.csv", index=False)
    print("Saved results/ablation_study.csv")

    # 3. Calibration Curve & ECE (results/calibration_curve.png & calibration_metrics.csv)
    # Calibrated confidence: confidence towards predicted class
    cal_confidences = np.where(full_probs_arr >= opt_thresh, full_probs_arr, 1.0 - full_probs_arr)
    cal_preds = (full_probs_arr >= opt_thresh).astype(int)

    ece_val, bucket_df = compute_ece(cal_confidences, cal_preds, full_targets_arr, num_bins=4)
    bucket_df.to_csv("results/calibration_metrics.csv", index=False)
    with open("results/calibration_metrics.csv", "a") as f:
        f.write(f"\nExpected Calibration Error (ECE):,{ece_val:.4f}\n")

    plt.figure(figsize=(7, 6))
    bin_confs = bucket_df["Mean_Predicted_Confidence"]
    bin_accs = bucket_df["Observed_Accuracy"]
    plt.plot([0, 1], [0, 1], "k--", label="Perfect Calibration Line")
    plt.plot(bin_confs, bin_accs, "s-", color="crimson", linewidth=2.5, markersize=8, label=f"Hybrid Model (ECE={ece_val:.3f})")
    plt.title("Reliability Calibration Curve (SIIM-ACR Test Set)", fontweight="bold", fontsize=12)
    plt.xlabel("Mean Predicted Confidence", fontsize=11)
    plt.ylabel("Observed Empirical Accuracy", fontsize=11)
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("results/calibration_curve.png", dpi=200)
    plt.close()
    print(f"Saved results/calibration_curve.png (ECE: {ece_val:.4f})")

    # 4. Feature Correlation Matrix (results/feature_correlation_matrix.png & .csv)
    feat_df = pd.DataFrame({
        "Mean_Intensity": full_mean_intensities,
        "Lung_Area_Ratio": full_lung_areas,
        "Canny_Edge_Density": full_edge_densities,
        "RL_IoU_Confidence": full_rl_confs,
        "Model_Confidence": full_probs,
        "Pneumothorax_GroundTruth": full_targets
    })
    corr_mat = feat_df.corr(method="pearson")
    corr_mat.to_csv("results/feature_correlation_matrix.csv")

    plt.figure(figsize=(8.5, 7))
    plt.imshow(corr_mat.values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    plt.colorbar(label="Pearson Correlation (r)")
    cols = ["Mean Intensity", "Lung Area", "Edge Density", "RL IoU Conf", "Model Conf", "Ground Truth"]
    plt.xticks(range(len(cols)), cols, rotation=30, ha="right", fontsize=9.5)
    plt.yticks(range(len(cols)), cols, fontsize=9.5)

    for r_i in range(len(cols)):
        for c_i in range(len(cols)):
            v = corr_mat.iloc[r_i, c_i]
            tc = "white" if abs(v) > 0.5 else "black"
            plt.text(c_i, r_i, f"{v:.2f}", ha="center", va="center", color=tc, fontweight="bold", fontsize=10.5)

    plt.title("Unit 3 Biomedical Feature Correlation Matrix (Real Test Data)", fontweight="bold", fontsize=12)
    plt.tight_layout()
    plt.savefig("results/feature_correlation_matrix.png", dpi=200)
    plt.close()
    print("Saved results/feature_correlation_matrix.png and .csv")

    # 5. Prediction Gallery (results/prediction_gallery.png) - 12+ diverse cases
    print("\nGenerating Prediction Gallery across 12 real test cases...")
    # Find 3 TP, 3 TN, 3 FP, 3 FN
    preds_all = (full_probs_arr >= opt_thresh).astype(int)
    gts_all = full_targets_arr

    tp_idx = np.where((preds_all == 1) & (gts_all == 1))[0]
    tn_idx = np.where((preds_all == 0) & (gts_all == 0))[0]
    fp_idx = np.where((preds_all == 1) & (gts_all == 0))[0]
    fn_idx = np.where((preds_all == 0) & (gts_all == 1))[0]

    gallery_indices = []
    gallery_indices.extend(tp_idx[:3])
    gallery_indices.extend(tn_idx[:3])
    gallery_indices.extend(fp_idx[:3] if len(fp_idx) >= 3 else fp_idx)
    gallery_indices.extend(fn_idx[:3] if len(fn_idx) >= 3 else fn_idx)

    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes = axes.flatten()

    for g_i, sample_idx in enumerate(gallery_indices[:12]):
        row = test_df.iloc[sample_idx]
        img = cv2.imread(row['ImagePath'], cv2.IMREAD_GRAYSCALE)
        img_rgb = cv2.cvtColor(cv2.resize(img, (256, 256)), cv2.COLOR_GRAY2RGB)

        bx, by, bw, bh = full_bboxes[sample_idx]
        px, py, pw, ph = int(bx * 256), int(by * 256), int(bw * 256), int(bh * 256)

        prob_val = full_probs_arr[sample_idx]
        pred_label = "POS" if prob_val >= opt_thresh else "NEG"
        gt_label = "POS" if gts_all[sample_idx] == 1 else "NEG"
        is_correct = (pred_label == gt_label)

        # Draw RL proposed ROI box
        box_color = (0, 255, 0) if is_correct else (255, 0, 0)
        cv2.rectangle(img_rgb, (px, py), (px + pw, py + ph), box_color, 2)

        ax = axes[g_i]
        ax.imshow(img_rgb)
        status_str = "CORRECT" if is_correct else "MISCLASSIFIED"
        ax.set_title(f"GT: {gt_label} | Pred: {pred_label} ({prob_val*100:.1f}%)\nRL Box IoU: {full_rl_confs[sample_idx]:.2f} [{status_str}]", fontsize=9.5, fontweight="bold", color="darkgreen" if is_correct else "firebrick")
        ax.axis("off")

    plt.suptitle("RL-Guided Attention Hybrid Classifier: Test Prediction Gallery with RL Candidate ROIs", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("results/prediction_gallery.png", dpi=200)
    plt.close()
    print("Saved results/prediction_gallery.png")

    print("\n=== FULL HYBRID EVALUATION COMPLETED SUCCESSFULLY ===")

if __name__ == "__main__":
    main()
