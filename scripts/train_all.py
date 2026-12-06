import os
import sys
import time
import json
import random
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import psutil
import torch
import torch.optim as optim
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_curve

from src.preprocessing.dataset import (
    scan_and_load_real_dataset,
    inspect_dataset_structure,
    verify_real_dataset_samples,
    split_real_dataset,
    export_sample_demo_images
)
from src.preprocessing.pipeline import MedicalImagePreprocessor
from src.env.pneumo_env import PneumoEnv
from src.agents.td0 import TD0Agent
from src.agents.sarsa import SarsaAgent
from src.agents.dqn import DQNAgent
from src.agents.reinforce import ReinforceAgent
from src.models.hybrid_classifier import DualBranchEfficientNet, AsymmetricLoss, apply_real_data_augmentation
from src.domain_gate.gate import DomainGate, test_domain_gate
from src.agents.base import get_device

def train_localization_agent(agent_type: str, env: PneumoEnv, num_episodes: int = 100, extra_kwargs: Dict = None) -> Tuple[object, List[float], float, int]:
    """Trains an RL agent purely on localization / attention ROI proposal."""
    extra_kwargs = extra_kwargs or {}
    start_time = time.time()

    if agent_type == "td0":
        agent = TD0Agent(**extra_kwargs)
    elif agent_type == "sarsa":
        agent = SarsaAgent(**extra_kwargs)
    elif agent_type == "dqn":
        agent = DQNAgent(**extra_kwargs)
    elif agent_type == "reinforce":
        agent = ReinforceAgent(**extra_kwargs)
    else:
        raise ValueError(f"Unknown agent type {agent_type}")

    returns_history = []
    total_steps = 0

    for ep in range(1, num_episodes + 1):
        obs = env.reset()
        done = False
        ep_reward = 0.0

        if agent_type == "sarsa" and getattr(agent, "trace_lambda", 0.0) > 0:
            agent.reset_traces()

        if agent_type == "reinforce":
            action = agent.select_action_and_store(obs)
        else:
            action = agent.select_action(obs, eval_mode=False, epsilon=max(0.05, 0.45 - ep * (0.40 / num_episodes)))

        while not done:
            total_steps += 1
            if agent_type == "td0":
                next_obs, reward, done, info = env.step(action)
                agent.train_step(obs, reward, next_obs, done)
                next_action = agent.select_action(next_obs, eval_mode=False, epsilon=max(0.05, 0.45 - ep * (0.40 / num_episodes)))
            elif agent_type == "sarsa":
                next_obs, reward, done, info = env.step(action)
                next_action = agent.select_action(next_obs, eval_mode=False, epsilon=max(0.05, 0.45 - ep * (0.40 / num_episodes)))
                agent.train_step(obs, action, reward, next_obs, next_action, done)
            elif agent_type == "dqn":
                next_obs, reward, done, info = env.step(action)
                agent.store_transition(obs, action, reward, next_obs, done)
                agent.train_step(batch_size=16)
                next_action = agent.select_action(next_obs, eval_mode=False, epsilon=max(0.05, 0.45 - ep * (0.40 / num_episodes)))
            elif agent_type == "reinforce":
                next_obs, reward, done, info = env.step(action)
                agent.store_reward(reward)
                next_action = agent.select_action_and_store(next_obs) if not done else action

            ep_reward += reward
            obs = next_obs
            action = next_action

        if agent_type == "reinforce":
            agent.update_policy()

        returns_history.append(ep_reward)

        if ep % 25 == 0 or ep == num_episodes:
            mean_ret = np.mean(returns_history[-25:])
            print(f"    Ep {ep:03d}/{num_episodes:03d} | Total Steps: {total_steps} | Rolling Mean Return (25 eps): {mean_ret:.3f}")

    wall_sec = time.time() - start_time
    agent.save_checkpoint(f"checkpoints/{agent_type}_best.pt", episode=num_episodes)
    return agent, returns_history, wall_sec, total_steps

def evaluate_localization_agent(agent, val_env: PneumoEnv, num_samples: int = 100) -> Tuple[float, float]:
    """Evaluates localization quality: Mean IoU and Best Candidate IoU."""
    final_ious = []
    best_ious = []

    for i in range(num_samples):
        obs = val_env.reset(idx=i)
        done = False
        last_info = {}
        while not done:
            act = agent.select_action(obs, eval_mode=True)
            obs, r, done, info = val_env.step(act)
            last_info = info

        final_ious.append(last_info.get("final_iou", 0.0))
        best_ious.append(last_info.get("best_iou", 0.0))

    return float(np.mean(final_ious)), float(np.mean(best_ious))

def extract_rl_features_for_df(agent, df: pd.DataFrame, preprocessor: MedicalImagePreprocessor) -> List[Dict]:
    """Runs winning RL localization agent over dataset to extract ROI crops & IoU confidence."""
    env = PneumoEnv(df, preprocessor=preprocessor)
    samples = []

    for i in range(len(df)):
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

        samples.append({
            "idx": i,
            "global_img": env.img, # (256, 256)
            "crop": top_crop,       # (1, 64, 64)
            "bbox": top_bbox,
            "rl_conf": float(top_iou),
            "label": env.gt_label
        })

    return samples

def main():
    print("====================================================================")
    print("STARTING RL-GUIDED ATTENTION HYBRID CLASSIFIER TRAINING PIPELINE")
    print("====================================================================")
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    os.makedirs("results/preprocessing_samples", exist_ok=True)
    device = get_device()

    # 1. Dataset Scan & Split
    data_dir = "data/SIIM-ACR-real"
    df, meta = inspect_dataset_structure(data_dir, output_path="results/dataset_structure_check.txt")
    verify_real_dataset_samples(df, output_path="results/real_data_sample_check.png", n_samples=5)
    train_df, val_df, test_df = split_real_dataset(df, output_leakage="results/leakage_check.txt")
    export_sample_demo_images(test_df, sample_dir="data/sample_images")

    # 2. MIP Pipeline & Domain Gate
    preprocessor = MedicalImagePreprocessor(clahe_clip_limit=2.5)
    sample_img = cv2.imread(train_df.iloc[0]['ImagePath'], cv2.IMREAD_GRAYSCALE)
    preprocessor.save_unit2_demo_panel(sample_img, output_dir="results/preprocessing_samples")

    print("\nTraining Stage 0 Domain Gate...")
    domain_gate = DomainGate(train_df=train_df)
    test_domain_gate(output_path="results/domain_gate_test.csv")

    # 3. Stage 2: Train & Compare All 4 RL Localization Agents
    print("\n--- STAGE 2: TRAINING ALL 4 RL LOCALIZATION AGENTS ---")
    # Training subset for RL agent localization
    train_pos = train_df[train_df['HasPneumothorax'] == 1]
    train_neg = train_df[train_df['HasPneumothorax'] == 0]
    train_rl_sub = pd.concat([train_pos.sample(250, random_state=42), train_neg.sample(250, random_state=42)]).reset_index(drop=True)

    val_pos = val_df[val_df['HasPneumothorax'] == 1]
    val_neg = val_df[val_df['HasPneumothorax'] == 0]
    val_rl_sub = pd.concat([val_pos.sample(min(80, len(val_pos)), random_state=42), val_neg.sample(min(80, len(val_neg)), random_state=42)]).reset_index(drop=True)

    loc_env_train = PneumoEnv(train_rl_sub, preprocessor=preprocessor)
    loc_env_val = PneumoEnv(val_rl_sub, preprocessor=preprocessor)

    loc_agents = [
        ("td0", "TD(0) + Function Approx", {}),
        ("sarsa", "SARSA (On-Policy)", {"trace_lambda": 0.0}),
        ("dqn", "Deep Q-Network (Off-Policy)", {}),
        ("reinforce", "REINFORCE with Baseline", {})
    ]

    loc_results = []
    trained_loc_agents = {}
    resource_records = []

    for agent_key, name, kwargs in loc_agents:
        print(f"\nTraining Localization Agent: {name} (100 episodes)...")
        agent, history, duration, steps = train_localization_agent(agent_key, loc_env_train, num_episodes=100, extra_kwargs=kwargs)
        trained_loc_agents[agent_key] = agent

        mean_final_iou, mean_best_iou = evaluate_localization_agent(agent, loc_env_val, num_samples=len(val_rl_sub))
        print(f"--> {name} Eval: Mean Final IoU = {mean_final_iou:.4f}, Mean Best IoU = {mean_best_iou:.4f} (Duration: {duration:.1f}s, Total Steps: {steps})")

        loc_results.append({
            "Agent": name,
            "Agent_Key": agent_key,
            "Training_Episodes": 100,
            "Total_MDP_Steps": steps,
            "Mean_Final_IoU": round(mean_final_iou, 4),
            "Mean_Best_Candidate_IoU": round(mean_best_iou, 4),
            "Training_Wall_Clock_Seconds": round(duration, 2)
        })

        resource_records.append({
            "Component": f"RL Localization ({name})",
            "Agent_Key": agent_key,
            "Episodes": 100,
            "Total_Steps": steps,
            "Wall_Clock_Seconds": round(duration, 2),
            "Score_Metric": f"Best_IoU: {mean_best_iou:.4f}"
        })

    # Save localization agent comparison table
    loc_df = pd.DataFrame(loc_results)
    loc_df.sort_values(by="Mean_Best_Candidate_IoU", ascending=False, inplace=True)
    loc_df.to_csv("results/localization_agent_comparison.csv", index=False)
    print("\nSaved results/localization_agent_comparison.csv:")
    print(loc_df)

    winning_key = loc_df.iloc[0]["Agent_Key"]
    winning_name = loc_df.iloc[0]["Agent"]
    winning_agent = trained_loc_agents[winning_key]
    print(f"\nWINNING RL LOCALIZATION AGENT (Empirically Selected): {winning_name} ({winning_key})")

    # 4. Stage 3: Train Hybrid Dual-Branch Classifier Ensemble
    print("\n--- STAGE 3: TRAINING DUAL-BRANCH HYBRID ENSEMBLE CLASSIFIER ---")
    # Prepare balanced training data
    n_train_cls = min(400, len(train_pos))
    train_cls_df = pd.concat([train_pos.sample(n_train_cls, random_state=42), train_neg.sample(n_train_cls, random_state=42)]).reset_index(drop=True)

    n_val_cls = min(100, len(val_pos))
    val_cls_df = pd.concat([val_pos.sample(n_val_cls, random_state=42), val_neg.sample(n_val_cls, random_state=42)]).reset_index(drop=True)

    print(f"Extracting RL candidate crops across {len(train_cls_df)} train & {len(val_cls_df)} val cases using winning agent ({winning_name})...")
    train_samples = extract_rl_features_for_df(winning_agent, train_cls_df, preprocessor)
    val_samples = extract_rl_features_for_df(winning_agent, val_cls_df, preprocessor)

    # Instantiate Hybrid Model
    hybrid_model = DualBranchEfficientNet(pretrained=True, dropout_rate=0.3)
    criterion = AsymmetricLoss(gamma_neg=4.0, gamma_pos=1.0, clip=0.05)
    optimizer = optim.AdamW(hybrid_model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)

    epochs = 15
    batch_size = 16
    train_losses = []
    val_aucs = []
    best_val_auc = 0.0
    best_epoch = 0

    t0_hybrid = time.time()

    for epoch in range(1, epochs + 1):
        hybrid_model.train()
        random.shuffle(train_samples)
        epoch_loss = 0.0
        num_batches = 0

        for b_start in range(0, len(train_samples), batch_size):
            b_data = train_samples[b_start:b_start + batch_size]
            
            b_globals, b_crops, b_confs, b_labels = [], [], [], []
            for item in b_data:
                g_img = item["global_img"]
                c_img = (item["crop"][0] * 255.0).astype(np.uint8)

                # Real data augmentation
                g_aug, c_aug = apply_real_data_augmentation(g_img, c_img)
                
                t_g = torch.from_numpy(g_aug.astype(np.float32) / 255.0).unsqueeze(0) # (1, 256, 256)
                t_c = torch.from_numpy(c_aug.astype(np.float32) / 255.0).unsqueeze(0) # (1, 64, 64)

                b_globals.append(t_g)
                b_crops.append(t_c)
                b_confs.append(item["rl_conf"])
                b_labels.append(float(item["label"]))

            x_g = torch.stack(b_globals).to(device)
            x_c = torch.stack(b_crops).to(device)
            x_conf = torch.tensor(b_confs, dtype=torch.float32).unsqueeze(1).to(device)
            y_b = torch.tensor(b_labels, dtype=torch.float32).unsqueeze(1).to(device)

            optimizer.zero_grad()
            logits = hybrid_model(x_g, x_c, x_conf, mode="fusion")
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        avg_loss = epoch_loss / max(1, num_batches)
        train_losses.append(avg_loss)

        # Validation Step
        hybrid_model.eval()
        v_probs, v_targets = [], []
        with torch.no_grad():
            for item in val_samples:
                t_g = torch.from_numpy(item["global_img"].astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(device)
                t_c = torch.from_numpy(item["crop"]).unsqueeze(0).to(device)
                t_conf = torch.tensor([[item["rl_conf"]]], dtype=torch.float32).to(device)
                logit = hybrid_model(t_g, t_c, t_conf, mode="fusion")
                prob = torch.sigmoid(logit).item()
                v_probs.append(prob)
                v_targets.append(item["label"])

        val_auc = float(roc_auc_score(v_targets, v_probs))
        val_aucs.append(val_auc)
        scheduler.step(val_auc)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
            torch.save(hybrid_model.state_dict(), "checkpoints/hybrid_model.pt")

        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss (ASL): {avg_loss:.4f} | Val AUC: {val_auc:.4f} (Best: {best_val_auc:.4f} @ Ep {best_epoch})")

    hybrid_duration = time.time() - t0_hybrid
    resource_records.append({
        "Component": "Hybrid Dual-Branch Ensemble (EfficientNet-B0 + Gating)",
        "Agent_Key": "hybrid_ensemble",
        "Wall_Clock_Seconds": round(hybrid_duration, 2),
        "Score_Metric": f"Best_Val_AUC: {best_val_auc:.4f}"
    })

    # Save training curves plot
    plt.figure(figsize=(9, 4.5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, color="crimson", linewidth=2.2, label="Train Loss (ASL)")
    plt.title("Hybrid Model Training Loss", fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Asymmetric Loss")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(val_aucs, color="teal", linewidth=2.2, marker="o", label="Validation AUC")
    plt.axvline(best_epoch - 1, color="navy", linestyle=":", label=f"Best Model (Ep {best_epoch})")
    plt.title("Validation AUC Convergence", fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("AUC-ROC")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()

    plt.tight_layout()
    plt.savefig("results/training_curves.png", dpi=200)
    plt.close()
    print("Saved results/training_curves.png")

    # Load best checkpoint for downstream tuning & ablations
    hybrid_model.load_state_dict(torch.load("checkpoints/hybrid_model.pt", map_location=device))
    hybrid_model.eval()

    # 5. Three-Way Localization Ablation Study
    print("\n--- RUNNING 3-WAY LOCALIZATION ABLATION ---")
    modes = [
        ("Two-Branch Gating Fusion (Global + RL ROI)", "fusion"),
        ("Full-Image Global Only (No RL Attention)", "global_only"),
        ("RL ROI Crop Only (No Global Context)", "crop_only")
    ]
    loc_abl_records = []

    for desc, mode_str in modes:
        v_probs, v_targets = [], []
        with torch.no_grad():
            for item in val_samples:
                t_g = torch.from_numpy(item["global_img"].astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(device)
                t_c = torch.from_numpy(item["crop"]).unsqueeze(0).to(device)
                t_conf = torch.tensor([[item["rl_conf"]]], dtype=torch.float32).to(device)
                logit = hybrid_model(t_g, t_c, t_conf, mode=mode_str)
                prob = torch.sigmoid(logit).item()
                v_probs.append(prob)
                v_targets.append(item["label"])

        auc_m = float(roc_auc_score(v_targets, v_probs))
        preds_m = (np.array(v_probs) >= 0.5).astype(int)
        acc_m = float(np.mean(preds_m == np.array(v_targets)))
        f1_m = float(f1_score(v_targets, preds_m, zero_division=0))

        loc_abl_records.append({
            "Architecture_Variant": desc,
            "Mode": mode_str,
            "Validation_AUC": round(auc_m, 4),
            "Accuracy_at_0.5": round(acc_m, 4),
            "F1_Score_at_0.5": round(f1_m, 4)
        })

    loc_abl_df = pd.DataFrame(loc_abl_records)
    loc_abl_df.to_csv("results/localization_ablation.csv", index=False)
    print("Saved results/localization_ablation.csv:")
    print(loc_abl_df)

    # 6. Decision Threshold Tuning Sweep on Validation Data (Specifically on Full Two-Branch Fusion Mode)
    print("\n--- RUNNING DECISION THRESHOLD TUNING SWEEP ---")
    val_fusion_probs, val_fusion_targets = [], []
    with torch.no_grad():
        for item in val_samples:
            t_g = torch.from_numpy(item["global_img"].astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(device)
            t_c = torch.from_numpy(item["crop"]).unsqueeze(0).to(device)
            t_conf = torch.tensor([[item["rl_conf"]]], dtype=torch.float32).to(device)
            logit = hybrid_model(t_g, t_c, t_conf, mode="fusion")
            val_fusion_probs.append(torch.sigmoid(logit).item())
            val_fusion_targets.append(item["label"])

    thresholds = np.linspace(0.05, 0.95, 91)
    f1_scores = []
    youden_indices = []
    sensitivities = []
    specificities = []

    v_probs_arr = np.array(val_fusion_probs)
    v_targets_arr = np.array(val_fusion_targets)

    for th in thresholds:
        bin_p = (v_probs_arr >= th).astype(int)
        tp = np.sum((bin_p == 1) & (v_targets_arr == 1))
        tn = np.sum((bin_p == 0) & (v_targets_arr == 0))
        fp = np.sum((bin_p == 1) & (v_targets_arr == 0))
        fn = np.sum((bin_p == 0) & (v_targets_arr == 1))

        sens = tp / (tp + fn + 1e-6)
        spec = tn / (tn + fp + 1e-6)
        f1 = 2 * tp / (2 * tp + fp + fn + 1e-6)
        youden = sens + spec - 1.0

        f1_scores.append(f1)
        youden_indices.append(youden)
        sensitivities.append(sens)
        specificities.append(spec)

    best_f1_idx = int(np.argmax(f1_scores))
    best_youden_idx = int(np.argmax(youden_indices))

    opt_thresh = float(thresholds[best_youden_idx])
    opt_f1 = float(f1_scores[best_youden_idx])
    opt_youden = float(youden_indices[best_youden_idx])

    print(f"Optimal Decision Threshold (Max Youden J): tau = {opt_thresh:.3f} | Youden J = {opt_youden:.3f} | F1 = {opt_f1:.4f}")

    # Plot Threshold Tuning Curve
    plt.figure(figsize=(8, 5))
    plt.plot(thresholds, f1_scores, color="royalblue", linewidth=2.2, label="F1-Score")
    plt.plot(thresholds, youden_indices, color="darkorange", linewidth=2.2, label="Youden's J Index (Sens+Spec-1)")
    plt.plot(thresholds, sensitivities, color="forestgreen", linestyle="--", alpha=0.7, label="Sensitivity (Recall)")
    plt.plot(thresholds, specificities, color="purple", linestyle="--", alpha=0.7, label="Specificity")
    plt.axvline(opt_thresh, color="red", linestyle=":", linewidth=2, label=f"Selected Threshold ({opt_thresh:.2f})")
    
    plt.title("Validation Decision Threshold Optimization Sweep", fontweight="bold", fontsize=12)
    plt.xlabel("Classification Decision Threshold (τ)", fontsize=11)
    plt.ylabel("Validation Metric Value", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="lower center", frameon=True)
    plt.tight_layout()
    plt.savefig("results/threshold_tuning.png", dpi=200)
    plt.close()
    print("Saved results/threshold_tuning.png")

    # 7. Model Config JSON Documentation
    model_config = {
        "architecture_name": "RL-Guided Attention Hybrid Classifier",
        "stage_0_gate": "Lightweight 3-Way CNN Domain Gate",
        "stage_1_mip": "Classical Medical Image Preprocessor (CLAHE clip=2.5, Otsu Segmentation, Canny)",
        "stage_2_rl_localization": {
            "winning_agent": winning_name,
            "agent_key": winning_key,
            "mean_best_iou": float(loc_df.iloc[0]["Mean_Best_Candidate_IoU"]),
            "action_space": ["Shift_Up", "Shift_Down", "Shift_Left", "Shift_Right", "Zoom_In", "Zoom_Out", "Commit_ROI"],
            "reward_function": "Delta IoU step reward + terminal IoU payoff (pure anatomical localization, zero direct classification reward)"
        },
        "stage_3_classification_ensemble": {
            "global_branch": "EfficientNet-B0 (ImageNet-pretrained, adapted to 1-channel grayscale)",
            "attention_crop_branch": "EfficientNet-B0 (ImageNet-pretrained on RL candidate ROI crop)",
            "fusion_gating_head": "3-Layer Learned MLP (Linear(2561->512) -> BatchNorm -> ReLU -> Dropout(0.3) -> Linear(512->128) -> BatchNorm -> ReLU -> Linear(128->1))",
            "loss_function": "AsymmetricLoss (gamma_neg=4.0, gamma_pos=1.0, clip=0.05)",
            "optimizer": "AdamW (lr=5e-4, weight_decay=1e-4)",
            "data_augmentation": "Rotation (+-10 deg), intensity/contrast jitter (+-15%), ROI lung crop"
        },
        "stage_4_decision_calibration": {
            "optimal_decision_threshold": round(opt_thresh, 4),
            "tuning_objective": "Maximized Youden's J Index for balanced sensitivity & specificity",
            "validation_auc": round(best_val_auc, 4)
        }
    }

    with open("results/model_config.json", "w") as f:
        json.dump(model_config, f, indent=2)
    print("Saved results/model_config.json")

    # Save Resource Usage Log
    with open("results/resource_usage.txt", "w") as f:
        f.write("================================================================================\n")
        f.write("COMPUTATIONAL RESOURCE CONSUMPTION & TRAINING PROFILING LOG\n")
        f.write("================================================================================\n")
        f.write(f"Hardware: Apple Silicon / CPU\n")
        f.write(f"Total Authentic Images: {len(df):,}\n")
        f.write(f"Winning RL Localization Agent: {winning_name} ({winning_key})\n")
        f.write(f"Optimal Decision Threshold: {opt_thresh:.3f}\n\n")
        f.write(pd.DataFrame(resource_records).to_string(index=False))
        f.write("\n================================================================================\n")
    print("Saved results/resource_usage.txt")

    print("\n=== STAGE 2 & STAGE 3 TRAINING PIPELINE COMPLETED SUCCESSFULLY ===")

if __name__ == "__main__":
    main()
