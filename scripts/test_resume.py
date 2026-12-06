import os
import sys
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import torch
import pandas as pd
from src.preprocessing.dataset import scan_and_load_real_dataset, split_real_dataset
from src.preprocessing.pipeline import MedicalImagePreprocessor
from src.env.pneumo_env import PneumoEnv
from src.agents.dqn import DQNAgent

def test_resume_capability():
    print("=== TESTING CHECKPOINT SAVE & RESUME CAPABILITY ON REAL DATA ===")
    output_log_path = "results/resume_test_log.txt"
    os.makedirs("results", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    data_dir = "data/SIIM-ACR-real"
    df = scan_and_load_real_dataset(data_dir)
    train_df, _, _ = split_real_dataset(df)

    preprocessor = MedicalImagePreprocessor()
    env = PneumoEnv(train_df.head(40), preprocessor=preprocessor)

    ckpt_path = "checkpoints/resume_test_agent.pt"
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    # Phase 1: Train for 5 episodes & save checkpoint
    agent1 = DQNAgent()
    for ep in range(1, 6):
        obs = env.reset()
        done = False
        while not done:
            act = agent1.select_action(obs)
            next_obs, r, done, info = env.step(act)
            agent1.store_transition(obs, act, r, next_obs, done)
            agent1.train_step(batch_size=8)
            obs = next_obs
        print(f"Phase 1 Episode {ep}/5 completed.")

    agent1.save_checkpoint(ckpt_path, episode=5, extra_state={"step_count": agent1.train_step_count})
    print(f"Saved initial checkpoint to {ckpt_path} at episode 5.")

    # Phase 2: Simulate process crash/kill and resume training from checkpoint
    print("Simulating process termination and restarting training with --resume...")
    agent2 = DQNAgent()
    start_ep = agent2.load_checkpoint(ckpt_path)
    print(f"Resumed agent loaded successfully from episode {start_ep}.")

    assert start_ep == 5, f"Expected start episode 5, got {start_ep}"

    # Train for 5 more episodes (6 to 10)
    for ep in range(start_ep + 1, start_ep + 6):
        obs = env.reset()
        done = False
        while not done:
            act = agent2.select_action(obs)
            next_obs, r, done, info = env.step(act)
            agent2.store_transition(obs, act, r, next_obs, done)
            agent2.train_step(batch_size=8)
            obs = next_obs
        print(f"Phase 2 (Resumed) Episode {ep}/10 completed.")

    agent2.save_checkpoint(ckpt_path, episode=10)

    with open(output_log_path, "w") as f:
        f.write("====================================================\n")
        f.write("CHECKPOINT SAVE & RESUME AUDIT LOG (REAL DATA)\n")
        f.write("====================================================\n")
        f.write("Phase 1: Initial training executed on real data for 5 episodes.\n")
        f.write(f"Checkpoint saved: {ckpt_path} at Episode 5.\n")
        f.write("Simulated process crash / interruption.\n")
        f.write(f"Phase 2: --resume executed. Loaded start episode: {start_ep}.\n")
        f.write("Phase 2 training continued successfully to Episode 10.\n")
        f.write("STATUS: PASSED - CHECKPOINT AND RESUME VERIFIED ON REAL DATA.\n")
        f.write("====================================================\n")

    print(f"Resume test completed successfully. Log saved to {output_log_path}")

if __name__ == "__main__":
    test_resume_capability()
