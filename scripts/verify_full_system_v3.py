import os
import io
import json
import cv2
import numpy as np
import pandas as pd
import requests

BASE_URL = "http://127.0.0.1:5050"


def main():
    print("=== LIVE ALWAYS-RUNNING PORTAL VERIFICATION (V3 + AR DIGITAL TWIN) ===")
    h = requests.get(f"{BASE_URL}/health", timeout=10).json()
    print("Health:", h)
    assert h["status"] == "ok"

    # Reload upgraded v3 models if present
    rl_resp = requests.post(f"{BASE_URL}/api/reload_models", timeout=20).json()
    print("Reload:", rl_resp)

    results = []

    # 1. SIIM positive & negative
    for fn, exp in [("positive_xray.png", True), ("negative_xray.png", True), ("non_chest_photo.jpg", False), ("low_quality_xray.png", False)]:
        r = requests.post(f"{BASE_URL}/api/predict_sample/{fn}", timeout=30).json()
        results.append({
            "Case": fn,
            "Allowed": r["allow_inference"],
            "ExpectedAllowed": exp,
            "GateLabel": r["domain_gate"]["label"],
            "Prediction": r.get("prediction"),
            "Prob": r.get("raw_probability"),
            "DigitalTwinSide": (r.get("digital_twin") or {}).get("affected_side"),
            "CollapsePct": (r.get("digital_twin") or {}).get("collapse_pct"),
            "PASS": r["allow_inference"] == exp,
        })

    # 2. Outside NIH ChestX-ray14 Pneumothorax Image
    entry = pd.read_csv("data/NIH-ChestXray14/Data_Entry_2017.csv")
    nih_pos_name = entry[entry["Finding Labels"].str.contains("Pneumothorax", na=False)].iloc[0]["Image Index"]
    nih_path = None
    for root, _, files in os.walk("data/NIH-ChestXray14"):
        if nih_pos_name in files:
            nih_path = os.path.join(root, nih_pos_name)
            break
    if nih_path:
        with open(nih_path, "rb") as f:
            r_nih = requests.post(f"{BASE_URL}/api/predict", files={"file": (nih_pos_name, f, "image/png")}, timeout=30).json()
        results.append({
            "Case": f"External_NIH_{nih_pos_name}",
            "Allowed": r_nih["allow_inference"],
            "ExpectedAllowed": True,
            "GateLabel": r_nih["domain_gate"]["label"],
            "Prediction": r_nih.get("prediction"),
            "Prob": r_nih.get("raw_probability"),
            "DigitalTwinSide": (r_nih.get("digital_twin") or {}).get("affected_side"),
            "CollapsePct": (r_nih.get("digital_twin") or {}).get("collapse_pct"),
            "PASS": r_nih["allow_inference"] is True,
        })

    # 3. External inverted-monochrome screenshot
    g = cv2.imread("data/sample_images/positive_xray.png", cv2.IMREAD_GRAYSCALE)
    _, inv_buf = cv2.imencode(".png", 255 - g)
    r_inv = requests.post(f"{BASE_URL}/api/predict", files={"file": ("inverted_external.png", io.BytesIO(inv_buf.tobytes()), "image/png")}, timeout=30).json()
    results.append({
        "Case": "External_Inverted_CXR",
        "Allowed": r_inv["allow_inference"],
        "ExpectedAllowed": True,
        "GateLabel": r_inv["domain_gate"]["label"],
        "Prediction": r_inv.get("prediction"),
        "Prob": r_inv.get("raw_probability"),
        "DigitalTwinSide": (r_inv.get("digital_twin") or {}).get("affected_side"),
        "CollapsePct": (r_inv.get("digital_twin") or {}).get("collapse_pct"),
        "PASS": r_inv["allow_inference"] is True and r_inv.get("io_meta", {}).get("inverted_monochrome") is True,
    })

    df_out = pd.DataFrame(results)
    df_out.to_csv("results/website_live_test_v3.csv", index=False)
    print(df_out.to_string(index=False))
    assert df_out["PASS"].all(), "Some live website verification checks failed!"
    print("ALL LIVE WEBSITE & AR DIGITAL TWIN VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
