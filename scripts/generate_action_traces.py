import os
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing.dataset import scan_and_load_real_dataset, split_real_dataset
from src.env.pneumo_env import PneumoEnv
from src.agents.td0 import TD0Agent
from src.agents.sarsa import SarsaAgent
from src.agents.dqn import DQNAgent
from src.agents.reinforce import ReinforceAgent

def main():
    print("Loading authentic SIIM-ACR dataset sample...")
    df = scan_and_load_real_dataset()
    train_df, val_df, test_df = split_real_dataset(df)

    pos_df = test_df[test_df["HasPneumothorax"] == 1].head(10).reset_index(drop=True)
    if len(pos_df) < 10:
        pos_df = test_df.head(10).reset_index(drop=True)

    agents = [
        ("TD(0) Function Approximation", TD0Agent()),
        ("SARSA (On-Policy TD)", SarsaAgent()),
        ("Deep Q-Network (DQN)", DQNAgent()),
        ("REINFORCE with Baseline", ReinforceAgent())
    ]

    ACTION_NAMES = ["Shift Up", "Shift Down", "Shift Left", "Shift Right", "Zoom In", "Zoom Out", "Commit ROI"]

    lines = []
    lines.append("================================================================================\n")
    lines.append("RL AGENT ACTION TRAJECTORY EXPLORATION AUDIT (10 SAMPLE EPISODES PER AGENT)\n")
    lines.append("================================================================================\n")
    lines.append("Verifying non-trivial multi-step spatial exploration (No immediate degenerate commit)\n\n")

    for agent_name, agent in agents:
        lines.append(f"### AGENT: {agent_name}\n")
        lines.append("-" * 80 + "\n")
        
        total_steps_list = []
        final_ious = []
        
        for ep_idx in range(len(pos_df)):
            sub_df = pos_df.iloc[[ep_idx]].reset_index(drop=True)
            img_basename = os.path.basename(sub_df.iloc[0]["ImagePath"])
            env = PneumoEnv(sub_df, max_steps=15)
            obs = env.reset(0)
            done = False
            step_count = 0
            actions_taken = []
            init_iou = env.candidate_boxes[0][0]
            ious = [init_iou]
            
            while not done and step_count < 15:
                action = agent.select_action(obs)
                next_obs, reward, done, info = env.step(action)
                act_str = ACTION_NAMES[action] if action < len(ACTION_NAMES) else f"Action_{action}"
                actions_taken.append(act_str)
                ious.append(info.get("final_iou", 0.0))
                obs = next_obs
                step_count += 1
                
            total_steps_list.append(step_count)
            final_ious.append(ious[-1])
            
            trajectory_str = " -> ".join([f"[{a}]" for a in actions_taken])
            lines.append(f"Episode {ep_idx+1:02d} (Image: {img_basename}):\n")
            lines.append(f"  Steps Taken: {step_count}\n")
            lines.append(f"  Initial IoU: {ious[0]:.4f}  -->  Final IoU: {ious[-1]:.4f} (Peak: {max(ious):.4f})\n")
            lines.append(f"  Action Sequence: {trajectory_str}\n\n")
            
        lines.append(f"Summary for {agent_name}: Mean Steps = {np.mean(total_steps_list):.2f}, Mean Final IoU = {np.mean(final_ious):.4f}\n")
        lines.append("=" * 80 + "\n\n")

    out_path = "results/agent_action_traces.txt"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.writelines(lines)

    print(f"Action traces saved successfully to {out_path}")

if __name__ == "__main__":
    main()
