import os
from typing import Tuple, Dict, Any, Optional
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from src.agents.base import get_device


class LightweightDomainGateNet(nn.Module):
    """Legacy 3-Way Image Classifier: [0: Valid Chest X-Ray, 1: Not a Chest X-Ray, 2: Low Quality / Corrupted]."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.fc = nn.Linear(256, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        feat = feat.view(feat.size(0), -1)
        return self.fc(feat)


class DomainGateV2Net(nn.Module):
    """
    Production 3-Way Out-Of-Domain Radiograph Gate based on MobileNetV3-Small.
    Input: 3x224x224 ImageNet-normalized tensor.
    Classes: [0: Valid Chest X-Ray, 1: Not a Chest X-Ray, 2: Corrupted / Unreadable].
    """
    def __init__(self, pretrained: bool = False):
        super().__init__()
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = models.mobilenet_v3_small(weights=weights)
        in_features = backbone.classifier[3].in_features
        backbone.classifier[3] = nn.Linear(in_features, 3)
        self.net = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DomainGate:
    """
    Stage 0 Safety Gate for Out-Of-Domain & Unreadable Image Rejection.
    Supports external chest X-rays (PA/AP, portable ICU, film-tinted screenshots, DICOMs)
    while rejecting true out-of-domain photos, non-chest scans, and corrupted images.
    """
    CLASS_LABELS = {
        0: "Valid chest X-ray",
        1: "Not a chest X-ray",
        2: "Chest X-ray but low quality/ambiguous",
    }

    IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(
        self,
        model_path: str = "checkpoints/domain_gate_v2.pt",
        train_df: Optional[pd.DataFrame] = None,
    ):
        self.device = get_device()
        self.model_path = model_path
        self.is_v2 = False

        # Prefer v2 MobileNetV3 gate if present, fallback to legacy v1
        if os.path.exists("checkpoints/domain_gate_v2.pt") and (
            model_path == "checkpoints/domain_gate_v2.pt" or model_path == "checkpoints/domain_gate.pt"
        ):
            self.model_path = "checkpoints/domain_gate_v2.pt"
            self.model = DomainGateV2Net(pretrained=False).to(self.device)
            self.is_v2 = True
            self.load()
        elif os.path.exists(model_path):
            state = torch.load(model_path, map_location=self.device)
            if any(k.startswith("net.") for k in state.keys()):
                self.model = DomainGateV2Net(pretrained=False).to(self.device)
                self.is_v2 = True
            else:
                self.model = LightweightDomainGateNet().to(self.device)
                self.is_v2 = False
            self.model.load_state_dict(state)
        elif train_df is not None:
            self.model = DomainGateV2Net(pretrained=True).to(self.device)
            self.is_v2 = True
            self.train_on_real_data(train_df)
        else:
            self.model = LightweightDomainGateNet().to(self.device)
            self.is_v2 = False

    def _extract_image_stats(self, img: np.ndarray) -> np.ndarray:
        """Legacy 128x128 grayscale tensor helper."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img.copy()
        resized = cv2.resize(gray, (128, 128))
        return resized.astype(np.float32) / 255.0

    def _prepare_v2_tensor(self, raw_img: np.ndarray) -> torch.Tensor:
        if len(raw_img.shape) == 2:
            rgb = cv2.cvtColor(raw_img, cv2.COLOR_GRAY2RGB)
        elif raw_img.shape[2] == 4:
            rgb = cv2.cvtColor(raw_img, cv2.COLOR_BGRA2RGB)
        else:
            rgb = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        norm = (resized - self.IMAGENET_MEAN) / self.IMAGENET_STD
        tensor = torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        return tensor

    def _check_quality_and_color_physics(self, raw_img: np.ndarray) -> Optional[Tuple[int, float, str]]:
        """
        Robust physics checks that DO NOT false-reject slightly tinted PACS screenshots
        or bright/dark external chest X-rays, while catching flat/blank images and
        multi-hue natural color photographs.
        """
        gray = cv2.cvtColor(raw_img, cv2.COLOR_BGR2GRAY) if len(raw_img.shape) == 3 else raw_img
        dyn_range = float(np.percentile(gray, 99.0) - np.percentile(gray, 1.0))
        std_val = float(np.std(gray))
        if std_val < 5.0 or dyn_range < 18.0:
            return 2, 0.99, "Image has near-zero contrast or is blank/corrupted."

        if len(raw_img.shape) == 3 and raw_img.shape[2] >= 3:
            hsv = cv2.cvtColor(raw_img[:, :, :3], cv2.COLOR_BGR2HSV)
            sat = hsv[:, :, 1].astype(np.float32)
            hue = hsv[:, :, 0].astype(np.float32)
            # Natural photos have high saturation AND wide hue diversity;
            # blue-tinted X-ray film has narrow hue or low saturation.
            high_sat_mask = sat > 55.0
            high_sat_frac = float(np.mean(high_sat_mask))
            hue_std_on_sat = float(np.std(hue[high_sat_mask])) if np.sum(high_sat_mask) > 100 else 0.0
            if high_sat_frac > 0.30 and hue_std_on_sat > 16.0:
                return 1, 0.98, "Multi-hue natural color photograph detected (not a chest radiograph)."

        return None

    def predict(self, raw_img: np.ndarray) -> Dict[str, Any]:
        """Runs Stage 0 Gate on any input image (internal or external)."""
        if raw_img is None or raw_img.size == 0:
            return {
                "class_id": 2,
                "label": self.CLASS_LABELS[2],
                "confidence": 1.0,
                "allow_inference": False,
                "message": "Empty or unreadable image file.",
            }

        physics_override = self._check_quality_and_color_physics(raw_img)
        if physics_override is not None:
            class_id, conf, custom_msg = physics_override
            return {
                "class_id": class_id,
                "label": self.CLASS_LABELS[class_id],
                "confidence": float(conf),
                "allow_inference": False,
                "message": custom_msg,
            }

        self.model.eval()
        with torch.no_grad():
            if self.is_v2:
                t_img = self._prepare_v2_tensor(raw_img)
            else:
                norm_img = self._extract_image_stats(raw_img)
                t_img = torch.from_numpy(norm_img).unsqueeze(0).unsqueeze(0).to(self.device)
            logits = self.model(t_img)
            probs = torch.softmax(logits, dim=-1)[0]
            class_id = int(torch.argmax(probs).item())
            conf = float(probs[class_id].item())

        # Extra check for severe blur when gate is uncertain
        gray = cv2.cvtColor(raw_img, cv2.COLOR_BGR2GRAY) if len(raw_img.shape) == 3 else raw_img
        gray_256 = cv2.resize(gray, (256, 256))
        lap_var = float(cv2.Laplacian(gray_256, cv2.CV_64F).var())
        if lap_var < 3.0 and class_id == 0:
            class_id = 2
            conf = max(conf, 0.92)

        label = self.CLASS_LABELS[class_id]
        allow_inference = class_id == 0

        if class_id == 1:
            msg = "Out-of-domain image detected (not a chest radiograph). Please upload a frontal chest X-ray."
        elif class_id == 2:
            msg = "Radiograph quality is severely blurred, blank, or corrupted for reliable diagnosis."
        else:
            msg = "Valid chest radiograph verified. Proceeding to preprocessing, RL localization, and ensemble triage."

        return {
            "class_id": class_id,
            "label": label,
            "confidence": float(conf),
            "allow_inference": allow_inference,
            "message": msg,
        }

    def save(self):
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        torch.save(self.model.state_dict(), self.model_path)

    def load(self):
        if os.path.exists(self.model_path):
            state = torch.load(self.model_path, map_location=self.device)
            self.model.load_state_dict(state)

    def train_on_real_data(self, train_df: pd.DataFrame, num_samples: int = 200, epochs: int = 10):
        """Fallback programmatic training helper."""
        self.model.train()
        optimizer = optim.Adam(self.model.parameters(), lr=3e-4)
        criterion = nn.CrossEntropyLoss()
        X, Y = [], []
        real_rows = train_df.sample(min(num_samples, len(train_df)), random_state=42)
        for _, row in real_rows.iterrows():
            img = cv2.imread(row["ImagePath"])
            if img is not None:
                X.append(self._prepare_v2_tensor(img).squeeze(0).cpu())
                Y.append(0)
                lq = cv2.GaussianBlur(img, (21, 21), 8)
                X.append(self._prepare_v2_tensor(lq).squeeze(0).cpu())
                Y.append(2)
        for _ in range(len(real_rows)):
            photo = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            cv2.rectangle(photo, (20, 20), (180, 180), (20, 200, 50), -1)
            X.append(self._prepare_v2_tensor(photo).squeeze(0).cpu())
            Y.append(1)

        t_X = torch.stack(X).to(self.device)
        t_Y = torch.tensor(Y, dtype=torch.long).to(self.device)
        for _ in range(epochs):
            optimizer.zero_grad()
            loss = criterion(self.model(t_X), t_Y)
            loss.backward()
            optimizer.step()
        self.save()


def test_domain_gate(output_path: str = "results/domain_gate_test.csv"):
    gate = DomainGate()
    sample_dir = "data/sample_images"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    test_cases = [
        ("positive_xray.png", 0, "Authentic Chest X-Ray (Pneumothorax Pos)"),
        ("negative_xray.png", 0, "Authentic Chest X-Ray (Normal Neg)"),
        ("non_chest_photo.jpg", 1, "Natural Photo (Out of Domain)"),
        ("non_chest_ct.png", 1, "Abdomen CT Slice (Out of Domain)"),
        ("low_quality_xray.png", 2, "Corrupted / Overexposed X-Ray"),
    ]
    results = []
    for filename, expected_id, desc in test_cases:
        filepath = os.path.join(sample_dir, filename)
        if not os.path.exists(filepath):
            continue
        img = cv2.imread(filepath)
        res = gate.predict(img)
        results.append({
            "SampleFile": filename,
            "Description": desc,
            "ExpectedClass": gate.CLASS_LABELS[expected_id],
            "PredictedClass": res["label"],
            "Confidence": f"{res['confidence']*100:.2f}%",
            "AllowedInference": res["allow_inference"],
            "Result": "PASS" if res["class_id"] == expected_id else "FAIL",
        })
    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)
    print(f"Saved Domain Gate audit to {output_path}")
    return df
