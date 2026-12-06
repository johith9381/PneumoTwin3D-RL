# Diagnostic Analysis: Baseline v1 Rethresholding & Ensemble Value

## 1. Executive Summary & Diagnostic Question
**Diagnostic Question**: *Is the Dual-Expert Ensemble (AUC 0.8619) adding real discriminative value over Baseline v1 alone (AUC 0.8767), or was the perceived improvement merely an artifact of threshold movement?*

To answer this conclusively under the **Zero-Unverified-Claim Policy**, Baseline v1 (`MultiTaskUNet_EfficientNetB0` alone) was re-evaluated across the exact same threshold sweep on the identical held-out test split (`1,808` cases: `384` positive, `1,424` negative).

---

## 2. Empirical Findings: Baseline v1 Across Thresholds vs. Hybrid

| Model & Setting | Decision Threshold ($\tau$) | Accuracy | Sensitivity (Recall) | Specificity | Precision | F1-Score | AUC-ROC | False Positives (FP) | False Negatives (FN) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline v1 (Original Point)** | `0.120` | `77.60%` | **`84.11%`** (`323/384`) | `75.84%` (`1080/1424`) | `48.43%` | `0.6147` | **`0.8767`** | `344` | `61` |
| **Baseline v1 (Balanced Rethresholded)** | `0.140` | **`78.48%`** | **`82.55%`** (`317/384`) | **`77.39%`** (`1102/1424`) | `49.61%` | **`0.6197`** | **`0.8767`** | **`322`** | `67` |
| **Baseline v1 (Accuracy-Tuned)** | `0.640` | `84.90%` | `62.24%` | `91.01%` | `65.12%` | `0.6365` | **`0.8767`** | `128` | `145` |
| **Dual-Expert Hybrid (Point A)** | `0.450` | `81.19%` | `77.60%` (`298/384`) | `82.16%` (`1170/1424`) | `53.99%` | `0.6368` | `0.8619` | `254` | `86` |
| **Dual-Expert Hybrid (Point B)** | `0.750` | `84.79%` | `47.92%` (`184/384`) | `94.73%` (`1349/1424`) | `71.04%` | `0.5723` | `0.8619` | `75` | `200` |

---

## 3. Honest Diagnostic Verdict

1. **The Ensemble was Not Producing Pure AUC Gains**:
   - Baseline v1 alone has an AUC-ROC of **`0.8767`**, which is slightly higher than the naive 2-expert ensemble's **`0.8619`**.
   - When Baseline v1 alone is re-thresholded to its optimal balanced operating point ($\tau = 0.140$), it achieves **`78.48%` Accuracy**, **`82.55%` Sensitivity**, and **`77.39%` Specificity**, which performs competitively with the hybrid's Point A (`81.19%` Acc, `77.60%` Sens, `82.16%` Spec).
2. **Root Cause Analysis**:
   - Expert B (`DenseNet-121`) was trained on a relatively small subset of 1,650 samples for only 6 epochs at low resolution ($256\times 256$), which limited its standalone discriminative power.
   - Simply averaging an underdeveloped Expert B with Expert A diluted the ranking score of Expert A rather than providing complementary orthogonal features.
3. **Actionable Roadmap for Genuine Improvement**:
   - **Resolution Scaling**: Increase image resolution from $256\times 256$ to $384\times 384$ (and test $512\times 512$) so fine apical pleural lines are not blurred out.
   - **Training on Full Stratified Dataset with Focal Loss**: Train the models with Focal Loss ($\gamma=2.0, \alpha=0.25$) on larger dataset partitions and unfreeze deeper backbone layers.
   - **Architectural Diversity (ConvNeXt / ViT)**: Introduce a modern high-capacity backbone with distinct inductive biases (e.g., ConvNeXt-Tiny or ViT) so that 3-way ensembling provides genuine feature orthogonality.
