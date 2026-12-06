import os
import sys
import random
import time
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.datasets as dsets

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.preprocessing.dataset import scan_and_load_real_dataset, split_real_dataset
from src.domain_gate.gate import DomainGate, DomainGateV2Net
from src.agents.base import get_device

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_v2(bgr_img: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    res = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    norm = (res - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(norm.transpose(2, 0, 1))


def augment_external_xray(gray: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    img = cv2.resize(gray, (256, 256))
    # Gamma / exposure variation (simulates outside PACS/mobile exports)
    gamma = rng.uniform(0.70, 1.40)
    img_f = np.power(img.astype(np.float32) / 255.0, gamma)
    img = np.clip(img_f * 255.0, 0, 255).astype(np.uint8)
    # Random letterbox padding
    if rng.rand() < 0.4:
        pad = int(rng.randint(8, 28))
        val = int(rng.choice([0, 20, 240]))
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=val)
        img = cv2.resize(img, (256, 256))
    # Random mild film tint (blue/sepia radiographic export)
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR).astype(np.int16)
    if rng.rand() < 0.35:
        bgr[:, :, 0] = np.clip(bgr[:, :, 0] + rng.randint(5, 28), 0, 255)
        bgr[:, :, 1] = np.clip(bgr[:, :, 1] + rng.randint(0, 10), 0, 255)
    bgr = bgr.astype(np.uint8)
    # JPEG compression artifacts
    if rng.rand() < 0.4:
        q = int(rng.randint(45, 92))
        _, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        bgr = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return bgr


class GateDataset(Dataset):
    def __init__(self, samples, labels):
        self.samples = samples
        self.labels = labels

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return preprocess_v2(self.samples[idx]), torch.tensor(self.labels[idx], dtype=torch.long)


def main():
    t0 = time.time()
    device = get_device()
    print(f"=== TRAINING PRODUCTION DOMAIN GATE V2 (MobileNetV3-Small) on {device} ===", flush=True)
    rng = np.random.RandomState(42)

    df = scan_and_load_real_dataset()
    train_df, val_df, test_df = split_real_dataset(df)

    # Load CIFAR-10 OOD real photographs
    cifar = dsets.CIFAR10(root="data/ood_cifar10", train=False, download=False)
    cifar_imgs = [cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR) for img, _ in cifar]

    def build_split(cxr_df, ood_start, n_cxr=1200, n_ood=1200, n_lq=600, seed_offset=0):
        local_rng = np.random.RandomState(42 + seed_offset)
        samples, labels = [], []
        # Class 0: Valid Chest X-Rays (internal + simulated external PACS exports)
        sub_df = cxr_df.sample(min(n_cxr, len(cxr_df)), random_state=42 + seed_offset)
        for _, row in sub_df.iterrows():
            g = cv2.imread(row["ImagePath"], cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            bgr = augment_external_xray(g, local_rng)
            samples.append(bgr)
            labels.append(0)

        # Class 1: Real OOD Photographs (both RGB and Grayscale!) + Synthetic Non-CXR
        for i in range(n_ood):
            img_ood = cv2.resize(cifar_imgs[(ood_start + i) % len(cifar_imgs)], (256, 256))
            if i % 3 == 0:
                # Grayscale photo (hard negative for monochrome OOD!)
                g_ood = cv2.cvtColor(img_ood, cv2.COLOR_BGR2GRAY)
                img_ood = cv2.cvtColor(g_ood, cv2.COLOR_GRAY2BGR)
            elif i % 7 == 0:
                # Synthetic CT/Chart abstraction
                ct = np.full((256, 256, 3), 18, dtype=np.uint8)
                cv2.circle(ct, (128, 128), int(local_rng.randint(60, 100)), (130, 130, 130), -1)
                cv2.ellipse(ct, (100, 120), (35, 22), 0, 0, 360, (210, 210, 210), -1)
                img_ood = ct
            samples.append(img_ood)
            labels.append(1)

        # Class 2: Corrupted / Severely Low Quality Radiographs
        lq_df = cxr_df.sample(min(n_lq, len(cxr_df)), random_state=100 + seed_offset)
        for i, (_, row) in enumerate(lq_df.iterrows()):
            g = cv2.imread(row["ImagePath"], cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            g = cv2.resize(g, (256, 256))
            mode = i % 3
            if mode == 0:
                # Extreme blur
                g_lq = cv2.GaussianBlur(g, (31, 31), 12)
            elif mode == 1:
                # Overexposed / washed-out
                g_lq = np.clip(g.astype(np.float32) * 0.2 + 210.0, 0, 255).astype(np.uint8)
            else:
                # Severe salt & pepper / flat dark
                g_lq = np.clip(g.astype(np.float32) * 0.15, 0, 255).astype(np.uint8)
            samples.append(cv2.cvtColor(g_lq, cv2.COLOR_GRAY2BGR))
            labels.append(2)

        return samples, labels

    tr_X, tr_Y = build_split(train_df, 0, n_cxr=1400, n_ood=1400, n_lq=700, seed_offset=0)
    va_X, va_Y = build_split(val_df, 3000, n_cxr=400, n_ood=400, n_lq=200, seed_offset=1)

    tr_loader = DataLoader(GateDataset(tr_X, tr_Y), batch_size=32, shuffle=True, num_workers=0)
    va_loader = DataLoader(GateDataset(va_X, va_Y), batch_size=32, shuffle=False, num_workers=0)

    model = DomainGateV2Net(pretrained=True).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    for ep in range(1, 7):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(device), yb.to(device)
                preds = model(xb).argmax(dim=-1)
                correct += int((preds == yb).sum().item())
                total += len(yb)
        acc = correct / total
        print(f"Epoch {ep}/6 | Val Accuracy: {acc*100:.2f}% ({correct}/{total})", flush=True)
        if acc >= best_acc:
            best_acc = acc
            os.makedirs("checkpoints", exist_ok=True)
            torch.save(model.state_dict(), "checkpoints/domain_gate_v2.pt")

    # Stress-test DomainGate on sample images + simulated outside scenarios
    gate = DomainGate("checkpoints/domain_gate_v2.pt")
    stress_rows = []
    # 1. Existing sample_images
    sample_cases = [
        ("data/sample_images/positive_xray.png", 0, "SIIM Pos Chest X-Ray"),
        ("data/sample_images/negative_xray.png", 0, "SIIM Neg Chest X-Ray"),
        ("data/sample_images/non_chest_photo.jpg", 1, "Synthetic Color Landscape Photo"),
        ("data/sample_images/non_chest_ct.png", 1, "Synthetic Abdomen CT"),
        ("data/sample_images/low_quality_xray.png", 2, "Overexposed Blurry X-Ray"),
    ]
    for fp, exp_id, desc in sample_cases:
        if os.path.exists(fp):
            res = gate.predict(cv2.imread(fp))
            stress_rows.append({"Case": desc, "Expected": exp_id, "Predicted": res["class_id"], "Conf": round(res["confidence"], 4), "PASS": res["class_id"] == exp_id})

    # 2. 50 Held-out Outside-Style X-rays (tinted, padded, gamma shifted)
    ext_pass = 0
    for _, row in test_df.head(50).iterrows():
        g = cv2.imread(row["ImagePath"], cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        bgr_ext = augment_external_xray(g, rng)
        res = gate.predict(bgr_ext)
        if res["class_id"] == 0:
            ext_pass += 1
    stress_rows.append({"Case": "50 External-Style Augmented CXRs (Pass Rate)", "Expected": 50, "Predicted": ext_pass, "Conf": round(ext_pass / 50.0, 4), "PASS": ext_pass >= 48})

    # 3. 50 Unseen Natural Photos (Color + Grayscale from CIFAR10 tail)
    ood_block = 0
    for i in range(50):
        img_ood = cv2.resize(cifar_imgs[7000 + i], (256, 256))
        if i % 2 == 0:
            img_ood = cv2.cvtColor(cv2.cvtColor(img_ood, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        res = gate.predict(img_ood)
        if res["class_id"] == 1:
            ood_block += 1
    stress_rows.append({"Case": "50 Unseen Color+Gray Natural Photos (Block Rate)", "Expected": 50, "Predicted": ood_block, "Conf": round(ood_block / 50.0, 4), "PASS": ood_block >= 48})

    df_stress = pd.DataFrame(stress_rows)
    df_stress.to_csv("results/domain_gate_v2_test.csv", index=False)
    print("\n=== DOMAIN GATE V2 STRESS TEST RESULTS ===")
    print(df_stress.to_string(index=False))
    print(f"Completed in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
