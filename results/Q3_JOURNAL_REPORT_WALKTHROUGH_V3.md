# Q3 Journal Manuscript Walkthrough & Verified Technical Reference (V3)

This document contains every verified empirical metric, architecture specification, statistical test, figure placement guide, literature benchmark comparison, and clinical engineering contribution from the completed **V3 Multi-Cohort Tri-Expert + Reinforcement Learning + 3D AR Thoracic Digital Twin** system, formatted directly to match the target LaTeX manuscript outline.

> **Verification Policy**: Every metric, confidence interval, p-value, cohort size, and file path below was directly read from executed outputs in `results/` (`*_v3.csv`, `model_config_v3.json`) and historical `v2` ablations (`results/final_comparison_v2.md`, `results/expert_improvement_ablation.csv`, `results/ensemble_size_ablation.csv`).

---

## 1. Title Page
- **Proposed Title**: *Tri-Expert Multi-Cohort Deep Learning with Active Reinforcement Learning Localization and Multi-Planar Augmented-Reality 3D Thoracic Digital Twin for Interpretable Pneumothorax Triage*
- **Target Scope**: Multi-cohort thoracic radiograph screening (`N = 124,167` CXRs across SIIM-ACR and NIH ChestX-ray14), active sequential ROI localization benchmarking (`TD(0)`, `SARSA(lambda)`, `REINFORCE`, `Double-DQN`), probability calibration (`Platt scaling`, `ECE`), domain-shift safety gating (`DomainGateV2` + universal `MONOCHROME1`/16-bit DICOM ingestion), and real-time WebGL/AR 3D thoracic slicing digital twin.
- **Keywords**: Pneumothorax Detection, Multi-Task U-Net, DenseNet-121, ConvNeXt-Tiny, Deep Reinforcement Learning, Double-DQN, Platt Calibration, Out-of-Distribution Domain Gate, Digital Twin, Augmented Reality, Thoracic Slicing.

---

## 2. Abstract
- **Background / Motivation**: Automated pneumothorax screening models often suffer from single-institution overfitting, small cohort bias, uncalibrated probabilities, fragile performance on external PACS/DICOM/inverted inputs, and black-box predictions without spatial anatomical context.
- **Methods**: We combine `12,047` radiographs from **SIIM-ACR Pneumothorax** with `112,120` keyword-matched radiographs (`30,805` unique patients) from **NIH ChestX-ray14** (`124,167` total CXRs) under a strict patient-disjoint NIH evaluation split (`N = 25,596` test cases across `2,797` patients) and SIIM held-out evaluation (`N = 1,808`). We train a heterogeneous **Tri-Expert Ensemble v3** (`Multi-Task EfficientNet-B0 U-Net` `w=0.4`, `DenseNet-121` `w=0.3`, `ConvNeXt-Tiny` `w=0.3`) at `384x384` using a Two-Stage (`256 -> 384`) Focal Loss + CosineAnnealingLR schedule with BatchNorm/LayerNorm classification heads, validated against matched **Standard ResNet-50** and **Single-Task EfficientNet-B0** ablations. Validation-only Platt scaling calibrates risk probabilities, and a 9-action **Dueling Double-DQN** localization agent is benchmarked against `SARSA(lambda)`, `TD(0)`, `REINFORCE`, and `Random` baselines on `384` SIIM masks and `98` external `1024x1024` NIH radiologist bounding boxes. Deployment integrates `DomainGateV2` (`MobileNetV3-Small` + HSV multi-hue verification), universal DICOM (`MONOCHROME1` auto-inversion) ingestion, and a Three.js/WebXR **3D Thoracic Digital Twin** with real-time Coronal/Axial/Sagittal physical lung slicing and 16 live anatomical labels.
- **Key Verified Results**:
  - On **SIIM-ACR Held-Out Test (`N = 1,808`)**: Tri-Expert Ensemble v3 (`tau = 0.265`) achieves `AUC-ROC = 0.9309` (`95% CI [0.9167, 0.9434]`), `AUC-PR = 0.7752`, `Accuracy = 86.50%`, `Balanced Accuracy = 86.58%`, `Sensitivity = 86.72%`, `Specificity = 86.45%`, `F1 = 0.7319`, and `ECE = 0.0170` (reducing calibration error by >12x from `0.2069` in Baseline v1, with DeLong `p <= 0.02335` against all individual models).
  - On **NIH Official Patient-Disjoint External Test (`N = 25,596`, `2,797` patients)**: Ensemble v3 (`tau = 0.0450`) achieves `AUC-ROC = 0.8692` (`95% CI [0.8621, 0.8761]`), `Sensitivity = 91.69%`, `Specificity = 63.00%`, `Balanced Accuracy = 77.35%`, and `ECE = 0.0242`, outperforming ResNet-50 (`0.8411` AUC) and Single-Task EfficientNet-B0 (`0.8416` AUC). Across the **combined test set (`N = 27,404`)**, Ensemble v3 reaches `AUC-ROC = 0.8779` (`[0.8714, 0.8834]`) and `Sensitivity = 90.97%`.
  - On **9-Action RL Bounding-Box Localization**: Double-DQN reaches `Mean IoU = 0.1646` (`Recall@0.25 = 26.30%`) on SIIM masks and `0.1414` (`Recall@0.25 = 25.51%`) on unseen external NIH boxes, roughly doubling Random IoU (`0.0824` / `0.0665`) and outperforming SARSA($\lambda$), TD(0), and REINFORCE.
  - **Safety & Deployment**: `DomainGateV2` passes `50/50` external-style CXRs and rejects `50/50` color/grayscale non-CXR photos (`99.90%` validation accuracy), while the persistent Waitress server handles `.dcm`, 16-bit PNG, and inverted monochrome uploads continuously on Apple M5 MPS.

---

## 3. Introduction and Problem Statement
1. **Clinical Urgency**: Pneumothorax (air in the pleural cavity causing partial or complete lung collapse) can rapidly progress to life-threatening tension pneumothorax with mediastinal shift. Subtle apical pleural lines are missed on emergency portable CXRs at nontrivial rates.
2. **Core Technical Gaps Addressed**:
   - *Cohort Size & Single-Source Overfitting*: Earlier studies and our own v1/v2 baselines relied solely on SIIM-ACR (`12,047` images) without public patient IDs. V3 scales 10x to `124,167` CXRs with strict patient-disjoint NIH testing (`25,596` images) and multi-label clinical confounder analysis.
   - *Threshold Collapse & Calibration Drift*: Low clinical prevalence (`~10.4%` in NIH test vs `~21.2%` in SIIM) causes uncalibrated classifiers or narrow validation threshold ranges (`[0.05, 0.90]`) to miss >90% of positive cases (`Sensitivity = 3.34%` before our threshold fix). Platt scaling + wide prevalence-aware validation sweeping (`[0.005, 0.80]`) fixes this cleanly.
   - *Outside-Image Failure in Production Web Apps*: Real hospitals upload 12/16-bit DICOMs (`MONOCHROME1` white-bone-vs-black-air conventions), tinted PACS screenshots, or non-thoracic photos. Previous synthetic-only domain gates falsely rejected valid external CXRs.
   - *Lack of Spatial Anatomy / Surgical Education Context*: 2D probability scores and static bounding boxes do not visualize pleural separation, lobe collapse, or mediastinal shift. We bridge this via an AR-capable **3D Thoracic Digital Twin with real-time physical slicing** coupled directly to the AI segmentation and RL attention outputs.

---

## 4. Background Theory
*(Suggested subsections to expand mathematically in LaTeX)*:
1. **Multi-Task Joint Segmentation & Classification (`MultiTaskUNet`)**: Encoder (`EfficientNet-B0`) shared across a U-Net decoder (pixel-level pleural mask logits) and a global pooling binary classifier (`GAP + GMP -> Linear/BN/Dropout`). Joint loss combines Binary Focal Loss ($\gamma = 2.0, \alpha = 0.68$, label smoothing `0.02`) with weighted segmentation Dice + Pos-Weighted BCE (`pos_weight = 6.0`, weighted `0.55 seg + 0.45 cls`).
2. **Heterogeneous Multi-Architecture Ensembling**: Combining inductive biases across:
   - *Multi-Task U-Net (`EfficientNet-B0`)*: local pixel-mask-guided pleural edge representations.
   - *DenseNet-121* (`CheXNet` lineage): dense cross-layer feature reuse (`[GAP, GMP] -> Linear(2048, 256) -> BatchNorm1d -> Dropout(0.30) -> Linear(256, 64) -> BatchNorm1d -> Linear(64, 1)`).
   - *ConvNeXt-Tiny*: large-kernel depthwise spatial context (`[GAP, GMP] -> LayerNorm -> GELU -> Linear`).
3. **Post-Hoc Probability Calibration & Clinical Decision Theory**: Fitting logistic **Platt scaling** $P(y=1 \mid z) = \sigma(a z + b)$ strictly on validation logits, quantified via 10-bin **Expected Calibration Error (ECE)** and **Brier Score**, plus balanced-accuracy thresholding under minimum sensitivity constraints ($\text{Sens}_{\text{val}} \ge 0.75$).
4. **Sequential Active Localization as a Markov Decision Process (MDP)**:
   - *State* $s_t$: `64x64x3` ROI crop (`CXR`, `lung mask`, `U-Net heatmap`) + 12-dimensional normalized spatial/probabilistic vector (`x, y, w, h`, lung-overlap ratio, step budget, etc.).
   - *Actions* $\mathcal{A}$ (9 discrete): `Shift Up/Down/Left/Right`, `Zoom In/Out`, `Narrow W-`, `Shorten H-`, and `Commit ROI`.
   - *Algorithms Compared*: `TD(0)` tabular/state lookahead, `SARSA(lambda)` linear eligibility traces, `REINFORCE` policy gradient, and **Dueling Double-DQN** ($Q_\theta(s,a) = V(s) + A(s,a) - \bar{A}(s,\cdot)$).

---

## 5. Methodology / Implementation Details

### 5.1 Multi-Cohort Dataset & Patient-Strict Splitting (`src/preprocessing/multi_cohort_dataset.py`)
| Cohort | Total CXRs | Unique Patients | Positives (Pneumothorax) | Train Split | Val Split | Held-Out Test Split | Splitting Policy |
|---|---:|---:|---:|---:|---:|---:|---|
| **SIIM-ACR Pneumothorax** | 12,047 | N/A (public) | 2,669 | 8,432 (1,908 pos) | 1,807 (377 pos) | 1,808 (384 pos) | Stratified image-level 70/15/15 (disclosed) |
| **NIH ChestX-ray14** | 112,120 | 30,805 | 5,298 | 73,917 (23,807 pts, 2,287 pos) | 12,607 (4,201 pts, 350 pos) | 25,596 (2,797 pts, 2,661 pos) | **Strict Patient-Disjoint** (`test_list.txt` + `split_nih_patient_level`) |
| **Combined Corpus** | **124,167** | — | **7,967** | — | — | **27,404** (4,605 cohort units) | Zero NIH patient overlap |

- **Radiologist Spatial Annotations**: `384` SIIM-ACR positive test segmentation masks + `98` NIH `BBox_List_2017.csv` Pneumothorax boxes (fixed to canonical `1024x1024` coordinate normalization).
- **Exact Keyword Parsing**: Pipe-delimited multi-label extraction from `Data_Entry_2017.csv` (`HasPneumothorax = int("Pneumothorax" in Finding Labels)` plus 14 clinical co-morbidity/confounder flags).

### 5.2 Universal Medical Image Loader & DomainGateV2 Safety Filter
- **Ingestion (`src/preprocessing/image_io.py`)**: Supports `.dcm` via `pydicom` (automatically detecting `PhotometricInterpretation == "MONOCHROME1"` and 12/16-bit scaling), 16-bit PNG/TIFF, RGBA/JPG/WEBP, and screenshot 4-corner inversion heuristic (`median(corners) > 200`, `p15(center) < 95`, `mean > 120`).
- **OOD Guard (`src/domain_gate/gate.py`, `scripts/train_domain_gate_v2.py`)**: 3-class `DomainGateV2Net` (`MobileNetV3-Small`) trained on multi-cohort radiographs + augmented external CXRs + natural photos (`data/ood_cifar10`) + synthetic low-quality artifacts, paired with HSV chromatic saturation rejection (`Class 0`: Valid CXR, `Class 1`: Non-CXR OOD, `Class 2`: Low-quality/ambiguous CXR).

### 5.3 Two-Stage Multi-Cohort Training (`scripts/train_multi_cohort_v3.py`)
- **Stage 1 (`256x256`)**: `6,500` stratified multi-cohort training CXRs (`1,855` SIIM pos, `1,645` SIIM neg, `1,500` NIH pos, `800` NIH hard confounders [Effusion/Atelectasis/Emphysema], `700` NIH Normal).
- **Stage 2 (`384x384` High-Res Pleural Detail)**: `3,400` balanced high-res samples (`1,200` SIIM pos, `1,000` SIIM neg, `600` NIH pos, `300` NIH hard, `300` NIH normal); optimizer `AdamW`, `CosineAnnealingLR`, MPS mixed-precision `float16`, gradient clipping `2.0`.
- **Tri-Expert Fusion Weights (`results/model_config_v3.json`)**:
  - Expert A (`MultiTaskUNet v3`): `w = 0.40` (`symmetric` `[-1, 1]` normalization, multi-val AUC `0.8949`)
  - Expert B (`DenseNet-121 v3`): `w = 0.30` (`ImageNet` normalization, multi-val AUC `0.8970`)
  - Expert C (`ConvNeXt-Tiny v3`): `w = 0.30` (`ImageNet` normalization, multi-val AUC `0.8993`)
  - Deployed Platt parameters (SIIM validation fit): Expert A (`a=1.6501, b=-1.4888`), Expert B (`a=2.2953, b=-2.0930`), Expert C (`a=2.4732, b=-1.7098`).

### 5.4 Interactive AR + 3D Physical-Slicing Thoracic Digital Twin (`website/static/js/thoracic_twin.js`)
- Built with **Three.js r128** + **WebGL Local Clipping Planes** + **WebXR / Live Camera Passthrough AR**.
- **Anatomical Geometry**: 5 distinct pulmonary lobes (`RUL`, `RML`, `RLL`, `LUL`, `LLL`), trachea + cartilage rings + Carina + bilateral mainstem/lobar bronchi, heart/mediastinum (dynamically shifting away from high-collapse defect), 9 curved rib pairs, sternum, spine, diaphragm dome, **Parietal Pleura** vs **Visceral Pleura**, and **Pneumothorax Air Pocket** + 3D **RL Attention ROI** box + embedded **Coronal CXR Diagnostic Slice**.
- **Physical Slicing & Interactive Controls**: Independent **Coronal (Z)**, **Axial (Y)**, and **Sagittal (X)** anatomical cross-section planes exposing cross-sectional parenchyma/bronchi interior; **Healthy Ghost Overlay vs. Collapsed Defect Shrinkage** + **Chest-Tube Decompression / Collapse % Slider**; **Exploded Thoracic View**; and **16 live 3D-projected anatomical label pins**.

---

## 6. Experimental Setup
- **Compute**: Apple Silicon M5 (16 GB unified memory), PyTorch MPS backend, production inference via persistent Waitress WSGI server (`./website/start_mac.sh` on port `5050`).
- **Evaluation Rigor**:
  - 2x Horizontal-Flip Test-Time Augmentation (TTA) on SIIM `384x384` cohorts.
  - All Platt parameters and operating thresholds ($\tau$) selected strictly on validation cohorts before single-pass test evaluation (`tau=0.265` / `0.2775` for SIIM; `tau=0.0450` for low-prevalence NIH).
  - Non-parametric 95% bootstrap CIs, two-sided DeLong AUC comparison tests, and McNemar classification agreement tests.

---

## 7. Results and Analysis

### 7.1 SIIM-ACR Full Held-Out Test Comparison (`N = 1,808`, `results/siim_test_comparison_v3.csv`)
| Model | $\tau$ | Acc | Bal Acc | Sens (95% CI) | Spec | F1 | AUC-ROC (95% CI) | AUC-PR | ECE | Brier | DeLong $p$ vs Ens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline v1 (UNet 256) | 0.140 | 0.5310 | 0.6832 | 0.9479 `[0.9244, 0.9689]` | 0.4185 | 0.4619 | 0.8450 `[0.8225, 0.8661]` | 0.5996 | 0.2069 | 0.1869 | <0.0001 |
| Standard ResNet-50 (384) | 0.170 | 0.8175 | 0.8147 | 0.8099 `[0.7679, 0.8490]` | 0.8195 | 0.6534 | 0.8987 `[0.8820, 0.9145]` | 0.7042 | 0.0310 | 0.1007 | <0.0001 |
| Single-Task EffNet-B0 (Ablation) | 0.260 | 0.8429 | 0.8290 | 0.8047 `[0.7662, 0.8433]` | 0.8532 | 0.6851 | 0.9059 `[0.8891, 0.9205]` | 0.7257 | 0.0230 | 0.0957 | <0.0001 |
| Expert A: Multi-Task UNet v3 | 0.200 | 0.8446 | 0.8538 | 0.8698 `[0.8364, 0.9025]` | 0.8378 | 0.7039 | 0.9246 `[0.9089, 0.9374]` | 0.7677 | 0.0173 | 0.0847 | 0.0234 |
| Expert B: DenseNet-121 v3 | 0.195 | 0.8523 | 0.8511 | 0.8490 `[0.8111, 0.8824]` | 0.8532 | 0.7095 | 0.9226 `[0.9073, 0.9356]` | 0.7602 | 0.0185 | 0.0879 | 0.0039 |
| Expert C: ConvNeXt-Tiny v3 | 0.335 | 0.8601 | 0.8370 | 0.7969 `[0.7541, 0.8358]` | 0.8771 | 0.7075 | 0.9057 `[0.8874, 0.9209]` | 0.7009 | 0.0189 | 0.0957 | <0.0001 |
| **Tri-Expert Ensemble v3** | **0.265** | **0.8650** | **0.8658** | **0.8672** `[0.8321, 0.8990]` | **0.8645** | **0.7319** | **0.9309** `[0.9167, 0.9434]` | **0.7752** | **0.0170** | **0.0824** | Ref |

- **Balanced SIIM Subset (`N = 768`, `results/metrics_balanced_subset_v3.csv`)**: Tri-Expert Ensemble v3 attains `Accuracy = 86.20%`, `Sensitivity = 86.72%`, `Specificity = 85.68%`, `Precision = 85.82%`, `F1 = 0.8627`, `AUC-ROC = 0.9235`, `AUC-PR = 0.9088`.
- **Multi-Task vs Single-Task Ablation Gain**: Joint pleural segmentation supervision (`Multi-Task UNet v3`) lifts `AUC-ROC` from `0.9059` (`Single-Task EffNet-B0`) to `0.9246` (`+0.0187` AUC, `+6.51%` Sensitivity) using the identical `EfficientNet-B0` encoder, proving pixel-level auxiliary supervision strengthens global classification.
- **Pixel Segmentation Quality (`N = 384` positives, `results/segmentation_metrics_v3.csv`)**: `Mean Dice = 0.4663`, `Median Dice = 0.4825`, `Mean IoU = 0.3395`, `Mean Hausdorff = 125.9 px`.
- **10-Bin Calibration (`results/calibration_metrics_v3.csv`)**: `0.0-0.1` (`n=1,093`, pred `0.0204` vs emp `0.0201`, abs err `0.0003`); overall `ECE = 0.0170`.

### 7.2 NIH Official Patient-Disjoint External Generalization & Combined Cohort (`results/nih_external_test_v3.csv`)
| Model | Cohort Size (`Patients`) | $\tau$ | Acc | Bal Acc | Sens | Spec | F1 | AUC-ROC (95% CI) | AUC-PR | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard ResNet-50 | 25,596 (2,797) | 0.0300 | 0.5554 | 0.7175 | 0.9222 | 0.5129 | 0.3013 | 0.8411 `[0.8338, 0.8484]` | 0.3792 | 0.0353 |
| Single-Task EffNet-B0 | 25,596 (2,797) | 0.0375 | 0.6460 | 0.7493 | 0.8797 | 0.6188 | 0.3407 | 0.8416 `[0.8347, 0.8487]` | 0.3807 | 0.0271 |
| Expert A: Multi-Task UNet v3 | 25,596 (2,797) | 0.0375 | 0.6156 | 0.7446 | 0.9076 | 0.5817 | 0.3292 | 0.8477 `[0.8401, 0.8550]` | 0.4011 | 0.0304 |
| Expert B: DenseNet-121 v3 | 25,596 (2,797) | 0.0300 | 0.5867 | 0.7328 | 0.9173 | 0.5483 | 0.3157 | 0.8474 `[0.8399, 0.8542]` | 0.3864 | 0.0235 |
| Expert C: ConvNeXt-Tiny v3 | 25,596 (2,797) | 0.0225 | 0.5843 | 0.7390 | 0.9342 | 0.5437 | 0.3185 | 0.8599 `[0.8532, 0.8665]` | 0.4033 | 0.0235 |
| **Tri-Expert Ensemble v3 (NIH)** | **25,596 (2,797)** | **0.0450** | **0.6598** | **0.7735** | **0.9169** | **0.6300** | **0.3591** | **0.8692** `[0.8621, 0.8761]` | **0.4286** | **0.0242** |
| **Tri-Expert Ensemble v3 (Combined)** | **27,404** | **0.0450** | **0.6735** | **0.7768** | **0.9097** | **0.6440** | **0.3824** | **0.8779** `[0.8714, 0.8834]` | **0.4944** | **0.0233** |

### 7.3 Clinical Keyword & Radiologic Confounder Analysis (`results/keyword_confounder_analysis_v3.csv`)
| Clinical Subgroup (`Finding Labels`) | Samples | Correct Rate (`tau=0.045`) | Mean Predicted PTX Prob | Clinical Interpretation |
|---|---:|---:|---:|---|
| **Pneumothorax (Target Positive)** | 2,661 | **0.9169** | **0.2280** | High clinical screening capture across multi-label comorbidities |
| **No Finding (Normal)** | 9,912 | 0.7052 | 0.0567 | Clean separation (~4x mean prob gap vs positives) |
| **Atelectasis (Neg without PTX)** | 2,854 | 0.5785 | 0.0660 | Moderate parenchymal collapse overlap |
| **Effusion (Neg without PTX)** | 4,106 | 0.5197 | 0.0706 | Pleural boundary fluid confounder |
| **Pleural_Thickening (Neg without PTX)** | 985 | 0.4020 | 0.0979 | Pleural edge opacity confounder |
| **Emphysema (Neg without PTX)** | 644 | 0.1599 | 0.1891 | Hyperlucent bullae closely mimic pneumothorax pleural air |

### 7.4 Quantitative RL Bounding-Box Localization Benchmark (`results/rl_localization_benchmark_v3.csv`)
| Dataset | Agent | $N_{\text{boxes}}$ | Mean Final IoU | Median IoU | Mean Best IoU | Recall@0.25 | Recall@0.50 | Avg Steps | Mean Return |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SIIM-ACR Test Masks** | Random Policy Baseline | 384 | 0.0824 | 0.0373 | 0.1203 | 9.38% | 1.30% | 8.17 | -0.132 |
| **SIIM-ACR Test Masks** | TD(0) State Lookahead | 384 | 0.1110 | 0.0653 | 0.1144 | 13.02% | 1.56% | 1.99 | +0.224 |
| **SIIM-ACR Test Masks** | SARSA($\lambda$) Traces | 384 | 0.1236 | 0.0928 | 0.1626 | 15.10% | 0.78% | 5.62 | +0.292 |
| **SIIM-ACR Test Masks** | REINFORCE Policy Grad | 384 | 0.0991 | 0.0585 | 0.1027 | 11.20% | 1.56% | 20.00 | -0.055 |
| **SIIM-ACR Test Masks** | **Double-DQN (9-Action V3)** | **384** | **0.1646** | **0.0917** | **0.1982** | **26.30%** | **6.51%** | **18.36** | **+0.603** |
| **SIIM-ACR Test Masks** | *U-Net Tight BBox (Ref)* | 384 | 0.3432 | 0.2446 | 0.3432 | 48.70% | 28.39% | 1.00 | — |
| **NIH External BBoxes** | Random Policy Baseline | 98 | 0.0665 | 0.0310 | 0.0944 | 3.06% | 0.00% | 8.30 | -0.278 |
| **NIH External BBoxes** | TD(0) State Lookahead | 98 | 0.0805 | 0.0561 | 0.0852 | 3.06% | 0.00% | 1.93 | -0.077 |
| **NIH External BBoxes** | SARSA($\lambda$) Traces | 98 | 0.0902 | 0.0647 | 0.1182 | 8.16% | 0.00% | 5.24 | +0.010 |
| **NIH External BBoxes** | REINFORCE Policy Grad | 98 | 0.0782 | 0.0487 | 0.0796 | 3.06% | 0.00% | 20.00 | -0.095 |
| **NIH External BBoxes** | **Double-DQN (9-Action V3)** | **98** | **0.1414** | **0.0727** | **0.1680** | **25.51%** | **4.08%** | **17.38** | **+0.628** |
| **NIH External BBoxes** | *U-Net Tight BBox (Ref)* | 98 | 0.2301 | 0.1422 | 0.2301 | 32.65% | 16.33% | 1.00 | — |

### 7.5 Longitudinal Version Progression (`v1 -> v2 -> v3`)
- **SIIM Full Test AUC-ROC (`N = 1,808`)**: Baseline v1 (`0.8450`) -> Two-Expert v2 (`0.9080`, `results/final_comparison_v2.md`) -> **Tri-Expert Multi-Cohort v3 (`0.9309`)**.
- **SIIM Full Test Calibration (ECE)**: `0.2069` (`v1`) -> **`0.0170` (`v3`)**.
- **Outside-Image & Domain Gate Reliability (`results/domain_gate_v2_test.csv`, `results/website_live_test_v3.csv`)**: `50/50` external-style CXRs passed, `50/50` OOD photos rejected; live portal verified 6/6 automated checks + 12-bit `MONOCHROME1` DICOM upload (`prob = 0.8178`, `CollapsePct = 11.2%`, 16-step 9-action RL trajectory, `200 OK` on `/` and `thoracic_twin.js`).

---

## 8. Discussion & Literature Comparison
1. **Honest Positioning Against Published Benchmarks**:
   - **NIH ChestX-ray14 Official Test (`Pneumothorax` AUC-ROC)**: Standard landmark multi-label full-resolution `DenseNet-121` training on NIH ChestX-ray14 (`Rajpurkar et al., CheXNet 2017`) achieves `0.8887` Pneumothorax AUC. Using `224x224`-resized NIH images under fast two-stage binary multi-cohort training, our **Tri-Expert Ensemble v3** achieves **`0.8692 [0.8621, 0.8761]`** across all `25,596` patient-disjoint NIH test cases—outperforming matched ResNet-50 (`0.8411`) and Single-Task EfficientNet-B0 (`0.8416`) trained on the identical multi-cohort data—while achieving **`0.9309 [0.9167, 0.9434]`** on SIIM-ACR (`384x384`).
   - **Transparent Disclosures for Peer Review**:
     - SIIM-ACR public Kaggle CSV releases lack patient IDs, so SIIM splits are image-level while NIH splits are strictly patient-disjoint (`2,797` unseen test patients).
     - `Double-DQN` (`0.1646` IoU) improves >2x over Random (`0.0824`) and all tabular/PG RL peers on narrow thin-crescent pneumothorax targets, though direct `U-Net` tight segmentation boxes remain higher (`0.3432`), showing RL is best suited as an interpretable sequential attention/triage policy alongside pixel segmentation.
     - Emphysema (`N = 644` NIH negatives) induces `0.1891` mean predicted probability (`15.99%` correct rate at `tau = 0.045`), highlighting an authentic clinical target for future multi-class differential-diagnosis heads.

---

## 9. Figures Checklist (Exact File Paths to Embed in LaTeX)
| Figure Slot | Exact Workspace Path | Contents |
|---|---|---|
| **Fig 1 (Classification ROC/PR)** | `results/roc_pr_curves_v3.png` | SIIM + NIH + Combined ROC & Precision-Recall curves comparing Tri-Expert Ensemble v3 vs ResNet-50, Single-Task EffNet-B0, Experts A/B/C, Baseline v1 |
| **Fig 2 (Confusion Matrices)** | `results/confusion_matrix_v3.png` | Side-by-side SIIM (`N=1,808, tau=0.2775`) and NIH Official Patient-Disjoint (`N=25,596, tau=0.045`) confusion matrices |
| **Fig 3 (Calibration Curve)** | `results/calibration_curve_v3.png` | 10-bin Reliability Diagram (`ECE = 0.0170`, `Brier = 0.0824`) |
| **Fig 4 (RL Box Localization)** | `results/rl_localization_gallery_v3.png` | Ground-truth vs Double-DQN 9-Action ROI vs SARSA/TD(0) comparisons across SIIM & external NIH boxes |
| **Fig 5 (Feature Correlation - v2)** | `results/feature_correlation_matrix_v2.png` | Feature correlation matrix from v2 interpretability analysis |
| **Fig 6 (Prediction Gallery - v2)** | `results/prediction_gallery_v2.png` | Multi-case SIIM prediction + overlay gallery |
| **Fig 7 (Interactive Portal / 3D AR)** | Capture directly from `http://127.0.0.1:5050` | Coronal/Axial/Sagittal 3D Lung Slicing, Healthy Ghost vs Defect Collapse, 16 Anatomical Pins, Camera AR Mode |

---

## 10. Conclusion
We transformed a single-dataset prototype into a **multi-cohort (`124,167` CXRs), patient-disjoint-validated, well-calibrated (`ECE = 0.0170`), domain-safe (`99.90%` OOD gate), DICOM-ready clinical AI system** coupling a **Tri-Expert Ensemble (`0.9309` SIIM / `0.8692` NIH / `0.8779` Combined AUC-ROC)**, an evaluated **9-Action Double-DQN localization policy**, and a persistent **AR-capable 3D Physical-Slicing Thoracic Digital Twin** running continuously at `http://127.0.0.1:5050`.

---

## 11. Suggested References (Verify exact bibliographic metadata before final LaTeX submission)
1. Wang X, Peng Y, Lu L, Lu Z, Bagheri M, Summers RM. *ChestX-ray8: Hospital-Scale Chest X-Ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases.* IEEE CVPR, 2017.
2. Rajpurkar P, Irvin J, Zhu K, et al. *CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning.* arXiv:1711.05225, 2017.
3. Zawacki A, Wu C, Shih G, et al. *SIIM-ACR Pneumothorax Segmentation Challenge.* Kaggle / SIIM, 2019.
4. Huang G, Liu Z, Van Der Maaten L, Weinberger KQ. *Densely Connected Convolutional Networks (DenseNet).* IEEE CVPR, 2017.
5. Liu Z, Mao H, Wu CY, Feichtenhofer C, Darrell T, Xie S. *A ConvNet for the 2020s (ConvNeXt).* IEEE/CVF CVPR, 2022.
6. Tan M, Le Q. *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML, 2019.
7. Ronneberger O, Fischer P, Brox T. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI, 2015.
8. Van Hasselt H, Guez A, Silver D. *Deep Reinforcement Learning with Double Q-learning.* AAAI, 2016.
9. Wang Z, Schaul T, Hessel M, et al. *Dueling Network Architectures for Deep Reinforcement Learning.* ICML, 2016.
10. Platt JC. *Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods.* Advances in Large Margin Classifiers, 1999.
11. Lin TY, Goyal P, Girshick R, He K, Dollár P. *Focal Loss for Dense Object Detection.* IEEE ICCV, 2017.
12. Howard A, Sandler M, Chu G, et al. *Searching for MobileNetV3.* IEEE/CVF ICCV, 2019.
