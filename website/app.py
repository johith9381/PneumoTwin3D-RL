import os
import sys
import base64
import json
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"

import cv2
import numpy as np
import pandas as pd
import torch
from flask import Flask, request, jsonify, render_template

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing.image_io import load_medical_image_bytes
from src.preprocessing.pipeline import MedicalImagePreprocessor
from src.domain_gate.gate import DomainGate
from src.models.multi_task_unet import MultiTaskUNet
from src.models.hybrid_ensemble import ExpertDenseNet
from src.agents.base import get_device
from src.agents.td0 import TD0Agent
from src.env.pneumo_loc_env_v2 import PneumoLocEnvV2

app = Flask(__name__, template_folder="templates", static_folder="static")
device = get_device()
preprocessor = MedicalImagePreprocessor(clahe_clip_limit=2.5)
domain_gate = DomainGate(model_path="checkpoints/domain_gate_v2.pt")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


class ModelManager:
    """Loads best available v3 (or v2 fallback) 384x384 ensemble + RL localization agent."""
    def __init__(self):
        self.cfg = {
            "weights": {"expert_a": 0.6, "expert_b": 0.4, "expert_c": 0.0},
            "temperatures": {"expert_a": 1.0, "expert_b": 1.0, "expert_c": 1.0},
            "optimal_decision_threshold": 0.530,
        }
        self.expert_a = None
        self.expert_b = None
        self.expert_c = None
        self.rl_dqn = None
        self.rl_td0 = None
        self.is_v3_b = False
        self.reload()

    def reload(self):
        if os.path.exists("results/model_config_v3.json"):
            try:
                with open("results/model_config_v3.json") as f:
                    self.cfg = json.load(f)
            except Exception:
                pass

        # Expert A: Multi-Task U-Net @ 384x384
        ckpt_a_path = "checkpoints/expert_a_v3_384.pt" if os.path.exists("checkpoints/expert_a_v3_384.pt") else "checkpoints/expert_a_v2_384.pt"
        if not os.path.exists(ckpt_a_path):
            ckpt_a_path = "checkpoints/expert_a_multitask_unet.pt"
        self.expert_a = MultiTaskUNet(in_channels=3, num_classes=1, pretrained=False).to(device)
        if os.path.exists(ckpt_a_path):
            self.expert_a.load_state_dict(torch.load(ckpt_a_path, map_location=device)["model_state_dict"])
        self.expert_a.eval()

        # Expert B: DenseNet-121 @ 384x384
        if os.path.exists("checkpoints/expert_b_v3_384.pt"):
            from scripts.train_multi_cohort_v3 import ExpertDenseNet384V3
            self.expert_b = ExpertDenseNet384V3(pretrained=False).to(device)
            self.expert_b.load_state_dict(torch.load("checkpoints/expert_b_v3_384.pt", map_location=device)["model_state_dict"])
            self.is_v3_b = True
        else:
            self.expert_b = ExpertDenseNet(num_classes=1).to(device)
            if os.path.exists("checkpoints/expert_b_densenet.pt"):
                self.expert_b.load_state_dict(torch.load("checkpoints/expert_b_densenet.pt", map_location=device)["model_state_dict"])
            self.is_v3_b = False
        self.expert_b.eval()

        # Expert C: ConvNeXt-Tiny @ 384x384
        if os.path.exists("checkpoints/expert_c_v3_384.pt"):
            from scripts.train_multi_cohort_v3 import ExpertConvNeXt384V3
            self.expert_c = ExpertConvNeXt384V3(pretrained=False).to(device)
            self.expert_c.load_state_dict(torch.load("checkpoints/expert_c_v3_384.pt", map_location=device)["model_state_dict"])
            self.expert_c.eval()
        else:
            self.expert_c = None

        # RL Localization Agent
        if os.path.exists("checkpoints/dqn_loc_v3.pt"):
            from scripts.benchmark_rl_localization_v3 import DuelingDQNNet
            rl_ck = torch.load("checkpoints/dqn_loc_v3.pt", map_location=device)
            n_act = int(rl_ck.get("n_actions", 9)) if isinstance(rl_ck, dict) else 9
            self.rl_dqn = DuelingDQNNet(n_act).to(device)
            self.rl_dqn.load_state_dict(rl_ck["policy_net"])
            self.rl_dqn.eval()
        else:
            self.rl_td0 = TD0Agent()
            if os.path.exists("checkpoints/td0_best.pt"):
                try:
                    self.rl_td0.load_checkpoint("checkpoints/td0_best.pt")
                except Exception:
                    pass


models_mgr = ModelManager()


def encode_img_b64(img: np.ndarray) -> str:
    img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if len(img.shape) == 2 else img
    _, buf = cv2.imencode(".png", img_bgr)
    return "data:image/png;base64," + base64.b64encode(buf).decode("utf-8")


def sigmoid_temp(logit: float, temp: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(logit / max(temp, 1e-3), -30.0, 30.0))))


def apply_calib(logit: float, key: str, cfg: dict) -> float:
    platt = cfg.get("platt", {}).get(key)
    if platt:
        z = float(platt["coef"]) * logit + float(platt["intercept"])
        return float(1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0))))
    temp = float(cfg.get("temperatures", {}).get(key, 1.0))
    return sigmoid_temp(logit, temp)


def run_diagnostic_pipeline(raw_bytes: bytes, filename: str):
    img_bgr, img_gray, io_meta = load_medical_image_bytes(raw_bytes, filename)
    b64_orig = encode_img_b64(img_gray)

    # 1. Stage 0 Domain Gate Check
    gate_res = domain_gate.predict(img_bgr)
    if not gate_res["allow_inference"]:
        return {
            "allow_inference": False,
            "domain_gate": {
                "passed": False,
                "confidence": round(float(gate_res["confidence"]), 4),
                "label": gate_res["label"],
                "message": gate_res["message"],
            },
            "message": gate_res["message"],
            "mip_steps": {"original": b64_orig},
            "io_meta": io_meta,
        }

    # 2. Stage 1 MIP Pipeline
    mip_res = preprocessor.process(img_gray)
    b64_denoised = encode_img_b64(mip_res["denoised"])
    b64_enhanced = encode_img_b64(mip_res["enhanced"])
    b64_mask = encode_img_b64(mip_res["lung_mask"])
    b64_edges = encode_img_b64(mip_res["canny_edges"])

    # 3. Stage 2 High-Resolution 384x384 Multi-Expert Inference (with H-Flip TTA)
    img_384 = preprocessor.step2_contrast_enhancement(cv2.resize(img_gray, (384, 384), interpolation=cv2.INTER_LINEAR))
    f384 = img_384.astype(np.float32) / 255.0
    arr_3 = np.repeat(f384[None, :, :], 3, axis=0)

    sym_tensor = torch.from_numpy((arr_3 - 0.5) / 0.5).unsqueeze(0).to(device)
    imgnet_tensor = torch.from_numpy((arr_3 - IMAGENET_MEAN) / IMAGENET_STD).unsqueeze(0).to(device)

    temps = models_mgr.cfg.get("temperatures", {})
    weights = models_mgr.cfg.get("weights", {})
    opt_thresh = float(models_mgr.cfg.get("optimal_decision_threshold", 0.530))

    with torch.no_grad():
        out_a = models_mgr.expert_a(sym_tensor)
        out_a_f = models_mgr.expert_a(torch.flip(sym_tensor, dims=[3]))
        logit_a = 0.5 * (float(out_a["cls_logit"].item()) + float(out_a_f["cls_logit"].item()))
        seg_prob = 0.5 * (
            torch.sigmoid(out_a["seg_logit"])[0, 0].cpu().numpy()
            + torch.sigmoid(out_a_f["seg_logit"])[0, 0].cpu().numpy()[:, ::-1]
        )
        prob_a = apply_calib(logit_a, "expert_a", models_mgr.cfg)

        b_in = imgnet_tensor if models_mgr.is_v3_b else sym_tensor
        logit_b = 0.5 * (float(models_mgr.expert_b(b_in).item()) + float(models_mgr.expert_b(torch.flip(b_in, dims=[3])).item()))
        prob_b = apply_calib(logit_b, "expert_b", models_mgr.cfg)

        if models_mgr.expert_c is not None:
            logit_c = 0.5 * (float(models_mgr.expert_c(imgnet_tensor).item()) + float(models_mgr.expert_c(torch.flip(imgnet_tensor, dims=[3])).item()))
            prob_c = apply_calib(logit_c, "expert_c", models_mgr.cfg)
            wa = float(weights.get("expert_a", 0.4))
            wb = float(weights.get("expert_b", 0.3))
            wc = float(weights.get("expert_c", 0.3))
            prob_pos = wa * prob_a + wb * prob_b + wc * prob_c
        else:
            prob_c = None
            prob_pos = 0.6 * prob_a + 0.4 * prob_b

    # 4. Stage 3 RL Localization Trajectory
    img_256 = cv2.resize(mip_res["enhanced"], (256, 256))
    lung_256 = cv2.resize(mip_res["lung_mask"], (256, 256))
    heat_256 = cv2.resize(seg_prob, (256, 256)).astype(np.float32)

    steps_visual = []
    action_names = [
        "Shift Up", "Shift Down", "Shift Left", "Shift Right",
        "Zoom In", "Zoom Out", "Narrow W-", "Shorten H-", "Commit ROI"
    ]

    if models_mgr.rl_dqn is not None:
        env = PneumoLocEnvV2([{
            "img_256": img_256,
            "lung_256": lung_256,
            "heat_256": heat_256,
            "gt_bbox": [0.15, 0.15, 0.70, 0.70],
            "init_bbox": [0.10, 0.10, 0.80, 0.80],
        }], max_steps=20)
        obs = env.reset(idx=0)
        for s_idx in range(16):
            with torch.no_grad():
                c_t = torch.from_numpy(obs["crop"]).unsqueeze(0).to(device)
                v_t = torch.from_numpy(obs["vec"]).unsqueeze(0).to(device)
                act = int(models_mgr.rl_dqn(c_t, v_t).argmax(dim=-1).item())
            obs, _, done, _ = env.step(act)
            vis = cv2.cvtColor(img_256, cv2.COLOR_GRAY2BGR)
            bx, by, bw, bh = [int(v * 256) for v in env.bbox]
            cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (238, 211, 34), 2)
            steps_visual.append({"step": s_idx + 1, "action": action_names[act], "image": encode_img_b64(vis)})
            if done:
                break
        top_bbox = list(env.bbox)
    else:
        from src.env.pneumo_env import PneumoEnv
        dummy = pd.DataFrame([{"ImagePath": "", "MaskPath": "", "HasPneumothorax": 1}])
        env = PneumoEnv(dummy, max_steps=8)
        env.img = img_256
        env.mask = np.zeros((256, 256), dtype=np.uint8)
        env.lung_mask = lung_256
        env.target_mask = lung_256
        obs = env._get_observation()
        for s_idx in range(6):
            act = models_mgr.rl_td0.select_action(obs, eval_mode=True) if models_mgr.rl_td0 else 6
            obs, _, done, _ = env.step(act)
            vis = cv2.cvtColor(img_256, cv2.COLOR_GRAY2BGR)
            bx, by, bw, bh = [int(v * 256) for v in env.bbox]
            cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (238, 211, 34), 2)
            steps_visual.append({"step": s_idx + 1, "action": action_names[act] if act < 7 else "Search", "image": encode_img_b64(vis)})
            if done:
                break
        top_bbox = list(env.bbox)

    # 5. Digital Twin Anatomical Mapping (driven by U-Net Segmentation Mask)
    pred_pos = 1 if prob_pos >= opt_thresh else 0
    seg_mask = (seg_prob > 0.42).astype(np.uint8)
    seg_area = int(np.sum(seg_mask))
    lung_area = max(int(np.sum(cv2.resize(mip_res["lung_mask"], (384, 384)) > 0)), 12000)

    if pred_pos == 1 or seg_area > 80:
        right_mass = int(np.sum(seg_mask[:, :192]))  # Viewer left = Anatomical Right
        left_mass = int(np.sum(seg_mask[:, 192:]))   # Viewer right = Anatomical Left
        if right_mass > 1.8 * max(left_mass, 1):
            affected_side = "right"
        elif left_mass > 1.8 * max(right_mass, 1):
            affected_side = "left"
        elif right_mass > 40 and left_mass > 40:
            affected_side = "bilateral"
        else:
            # Fallback to RL box center if mask is small
            cx_rl = top_bbox[0] + 0.5 * top_bbox[2]
            affected_side = "right" if cx_rl < 0.5 else "left"

        raw_ratio = (seg_area / float(lung_area)) * 180.0
        collapse_pct = round(float(np.clip(raw_ratio, 8.0, 80.0)) if pred_pos == 1 else float(np.clip(raw_ratio, 0.0, 15.0)), 1)
        ys, _ = np.where(seg_mask > 0)
        cy = float(np.mean(ys) / 384.0) if len(ys) > 0 else (top_bbox[1] + 0.5 * top_bbox[3])
        defect_zone = "Apical" if cy < 0.38 else ("Lateral" if cy < 0.68 else "Basilar")
    else:
        affected_side = "none"
        collapse_pct = 0.0
        defect_zone = "Normal"

    # Build diagnostic overlay (384x384)
    overlay_vis = cv2.cvtColor(img_384, cv2.COLOR_GRAY2BGR)
    if seg_area > 0 and pred_pos == 1:
        red_layer = np.zeros_like(overlay_vis)
        red_layer[seg_mask > 0] = [40, 40, 240]
        overlay_vis = cv2.addWeighted(overlay_vis, 0.85, red_layer, 0.45, 0)
    bx, by, bw, bh = [int(v * 384) for v in top_bbox]
    cv2.rectangle(overlay_vis, (bx, by), (bx + bw, by + bh), (238, 211, 34), 2)

    downgraded = bool(pred_pos == 1 and seg_area < 20)
    cal_conf = prob_pos if pred_pos == 1 else (1.0 - prob_pos)
    conf_pct = round(cal_conf * 100.0, 1)

    return {
        "allow_inference": True,
        "io_meta": io_meta,
        "domain_gate": {
            "passed": True,
            "confidence": round(float(gate_res["confidence"]), 4),
            "label": "IN_DOMAIN_CHEST_XRAY",
            "message": gate_res["message"],
        },
        "prediction": "PNEUMOTHORAX DETECTED" if pred_pos == 1 else "NORMAL (NO PNEUMOTHORAX)",
        "prediction_code": int(pred_pos),
        "raw_probability": round(prob_pos, 4),
        "expert_a_probability": round(prob_a, 4),
        "expert_b_probability": round(prob_b, 4),
        "expert_c_probability": round(prob_c, 4) if prob_c is not None else None,
        "confidence_percentage": conf_pct,
        "decision_threshold": opt_thresh,
        "consistency_filter_applied": downgraded,
        "warning_banner": bool(conf_pct < 70.0 or downgraded),
        "warning_message": "Borderline confidence or minimal pleural mask footprint — manual radiologist review recommended." if (conf_pct < 70.0 or downgraded) else None,
        "rl_proposed_roi": {"bbox_normalized": [round(float(v), 3) for v in top_bbox]},
        "digital_twin": {
            "affected_side": affected_side,
            "collapse_pct": collapse_pct,
            "defect_zone": defect_zone,
            "seg_area_px": seg_area,
        },
        "overlay_image": encode_img_b64(overlay_vis),
        "mip_steps": {
            "original": b64_orig,
            "denoised": b64_denoised,
            "enhanced": b64_enhanced,
            "lung_mask": b64_mask,
            "canny_edges": b64_edges,
        },
        "trajectory_steps": steps_visual,
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "device": str(device),
        "model_version": models_mgr.cfg.get("version", "v2_fallback"),
        "domain_gate_v2": domain_gate.is_v2,
    })


@app.route("/api/reload_models", methods=["POST"])
def reload_models():
    models_mgr.reload()
    return jsonify({"status": "reloaded", "version": models_mgr.cfg.get("version")})


@app.route("/api/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    f = request.files["file"]
    raw_bytes = f.read()
    try:
        res = run_diagnostic_pipeline(raw_bytes, f.filename or "")
        return jsonify(res)
    except Exception as e:
        return jsonify({"error": f"Failed to decode uploaded file: {e}"}), 400


@app.route("/api/predict_sample/<path:filename>", methods=["POST"])
def predict_sample(filename):
    safe_name = os.path.basename(filename)
    sample_path = os.path.join("data", "sample_images", safe_name)
    if not os.path.exists(sample_path):
        return jsonify({"error": "Sample not found"}), 404
    with open(sample_path, "rb") as f:
        res = run_diagnostic_pipeline(f.read(), safe_name)
    return jsonify(res)


if __name__ == "__main__":
    from waitress import serve
    port = int(os.environ.get("PORT", 5050))
    print(f"Starting Always-Running Thoracic Digital Twin & Pneumothorax Portal on http://0.0.0.0:{port} ...", flush=True)
    serve(app, host="0.0.0.0", port=port, threads=6)
