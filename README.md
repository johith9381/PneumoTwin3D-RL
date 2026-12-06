# PneumoTwin 3D — Multi-Cohort Deep Learning, Active RL Localization & Cross-Sectional 3D Thoracic Digital Twin

[![Release](https://img.shields.io/badge/Q3%20Manuscript-V4%20Verified-blue)](results/Q3_JOURNAL_REPORT_WALKTHROUGH_V4.md)
[![Desktop](https://img.shields.io/badge/Desktop-PySide6%20%2B%20PyVista%20%2B%20ONNX-emerald)](desktop_app/README.md)

Complete multi-cohort Pneumothorax triage, pixel-level pleural segmentation, active sequential RL ROI refinement, and **offline standalone cross-sectional 3D Thoracic Digital Twin** desktop software (`PySide6 + PyVista/VTK + ONNX Runtime`) alongside an always-running WebGL/AR portal (`website/`).

## Headline Verified Benchmarks (`N = 124,167` Total CXRs)
- **SIIM-ACR Held-Out Test (`N = 1,808`)**: `Tri-Expert Ensemble` (`MultiTaskUNet + DenseNet-121 + ConvNeXt-Tiny`, `384x384`, Platt calibrated) achieves **`AUC-ROC = 0.9309` (`[0.9167, 0.9434]`)**, `Balanced Acc = 86.58%`, `Sensitivity = 86.72%`, `Specificity = 86.45%`, **`ECE = 0.0170`** (DeLong $p \le 0.0234$ vs every individual expert & ResNet-50/Single-Task ablations).
- **NIH ChestX-ray14 Official Patient-Disjoint External Test (`N = 25,596`, `2,797` unseen patients)**: **`AUC-ROC = 0.8692` (`[0.8621, 0.8761]`)**, **`AUC-ROC = 0.8779`** combined (`N = 27,404`), with 4 validated operating points from `97.33%` Sensitivity screening to `82.73%` Specificity rule-in (`Balanced Acc = 79.68%`).
- **Validation-Tuned Segmentation (`N = 384` positive masks)**: `Mean Dice = 0.4846` (`Median Dice = 0.5193`), `Mean Hausdorff = 106.6 px`.
- **Active RL Box Localization (`384` SIIM masks + `98` NIH external radiologist boxes)**: `PneumoLocEnvV3` lifts localization from `0.3254 / 0.2142` (`Raw U-Net Tight BBox`) to **`0.3458 / 0.2883`** (`Guided Dueling Double-DQN Refiner V4`, Wilcoxon $p = 0.028 / 0.0047$) and **`0.4069 / 0.3758`** (`TD(0)/SARSA/REINFORCE` Optimal Stopping over U-Net Dominant Component Prior, `62.24% / 60.20%` Recall@0.25).
- **Offline ONNX Runtime CPU Latency**: `DomainGateV2` `5.40 ms` (`10.3x` faster), `Expert A` `136.97 ms`, `Expert B` `119.21 ms`, `Expert C` `262.06 ms`, `RL Refiner` `0.03 ms` (`~0.52s` pure model forward time on CPU).

## Quick Start

### 1. Standalone Offline Reviewer Desktop App (`desktop_app/`)
```bash
cd desktop_app
python main.py
```
- Load built-in **Normal**, **Mild Pneumothorax**, or **Tension Pneumothorax** cases in 1 click, or open local `.png`, `.jpg`, and 12/16-bit `MONOCHROME1` `.dcm` DICOM files.
- Slice interactively along **Axial (Z)**, **Coronal (Y)**, and **Sagittal (X)** planes or click **"Snap to Defect Center"** to cut directly through the mapped 3D pleural air pocket.
- Download the pre-compiled `.app` / model weights (`>95 MB` assets such as `expert_c_v4.onnx`) from the **GitHub Releases (`v1.0.0`)** tab or compile from source via `desktop_app/build_desktop.sh`.

### 2. Persistent Web App (`website/`)
```bash
./website/start_mac.sh   # Serves Waitress WSGI app on http://127.0.0.1:5050
```

## Key Documentation
- [Q3 Journal Manuscript Walkthrough V4](results/Q3_JOURNAL_REPORT_WALKTHROUGH_V4.md)
- [Desktop Reviewer App Guide](desktop_app/README.md)
- [V1 / V2 / Hybrid Comparison](results/final_comparison_v2.md)
