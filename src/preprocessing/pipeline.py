import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Dict

class MedicalImagePreprocessor:
    """
    Classical Medical Image Processing Pipeline (Biomedical Image Processing & Enhancement).
    1. Noise Removal (Gaussian / Median Filter)
    2. Image/Contrast Enhancement (CLAHE)
    3. Lung-Field Segmentation (Otsu/Adaptive Thresholding + Morphological Ops)
    4. Edge Detection (Canny) on lung boundary
    5. Domain Transformation (Resize & Scale Normalization)
    """

    def __init__(self, target_size: Tuple[int, int] = (256, 256), clahe_clip_limit: float = 2.5, tile_grid_size: Tuple[int, int] = (8, 8)):
        self.target_size = target_size
        self.clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=tile_grid_size)

    def step1_noise_removal(self, img: np.ndarray, method: str = "gaussian", kernel_size: int = 5) -> np.ndarray:
        """Step 1: Noise Removal via Gaussian or Median filtering."""
        if method == "median":
            return cv2.medianBlur(img, kernel_size)
        else:
            return cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)

    def step2_contrast_enhancement(self, img: np.ndarray) -> np.ndarray:
        """Step 2: Contrast Enhancement via CLAHE."""
        return self.clahe.apply(img)

    def step3_lung_segmentation(self, img: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """
        Step 3: Lung-Field Segmentation via Adaptive Thresholding & Morphological Ops.
        Tuned specifically for authentic clinical chest radiographs.
        Returns:
            lung_mask (uint8 binary 0/255 mask)
            roi_bbox (x, y, w, h) bounding box of lung ROI
        """
        # Thresholding - invert so darker lung fields become foreground
        inv_img = 255 - img
        _, thresh = cv2.threshold(inv_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Morphological Closing to fill internal vascular holes, then Opening to separate borders
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_close)
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_open)

        # Retain top contours corresponding to left and right lung fields
        contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        lung_mask = np.zeros_like(img, dtype=np.uint8)

        if contours:
            sorted_cnts = sorted(contours, key=cv2.contourArea, reverse=True)
            lung_cnts = []
            img_area = img.shape[0] * img.shape[1]
            for c in sorted_cnts[:6]:
                area = cv2.contourArea(c)
                # Keep significant lung fields avoiding full border artifacts
                if 0.03 * img_area < area < 0.70 * img_area:
                    lung_cnts.append(c)

            if lung_cnts:
                cv2.drawContours(lung_mask, lung_cnts, -1, 255, -1)

        # Compute combined bounding box ROI for RL agent initialization
        ys, xs = np.where(lung_mask > 0)
        if len(xs) > 50 and len(ys) > 50:
            x_min, x_max = int(np.min(xs)), int(np.max(xs))
            y_min, y_max = int(np.min(ys)), int(np.max(ys))
            roi_bbox = (x_min, y_min, max(20, x_max - x_min), max(20, y_max - y_min))
        else:
            H, W = img.shape
            roi_bbox = (int(W * 0.15), int(H * 0.15), int(W * 0.70), int(H * 0.70))

        return lung_mask, roi_bbox

    def step4_canny_edges(self, lung_mask: np.ndarray, threshold1: int = 50, threshold2: int = 150) -> np.ndarray:
        """Step 4: Canny Edge Detection on segmented lung boundaries."""
        return cv2.Canny(lung_mask, threshold1, threshold2)

    def step5_domain_transformation(self, img: np.ndarray) -> np.ndarray:
        """Step 5: Domain Transformation (Resize & Scale Normalization to [0, 1])."""
        resized = cv2.resize(img, self.target_size, interpolation=cv2.INTER_AREA)
        normalized = resized.astype(np.float32) / 255.0
        return normalized

    def process(self, raw_img: np.ndarray) -> Dict[str, np.ndarray]:
        """Runs complete MIP pipeline and returns step-by-step intermediate images."""
        if len(raw_img.shape) == 3:
            gray = cv2.cvtColor(raw_img, cv2.COLOR_BGR2GRAY)
        else:
            gray = raw_img.copy()

        denoised = self.step1_noise_removal(gray)
        enhanced = self.step2_contrast_enhancement(denoised)
        lung_mask, roi_bbox = self.step3_lung_segmentation(enhanced)
        canny_edges = self.step4_canny_edges(lung_mask)
        final_norm = self.step5_domain_transformation(enhanced)

        return {
            "original": gray,
            "denoised": denoised,
            "enhanced": enhanced,
            "lung_mask": lung_mask,
            "canny_edges": canny_edges,
            "normalized": final_norm,
            "roi_bbox": roi_bbox
        }

    def save_unit2_demo_panel(self, raw_img: np.ndarray, output_dir: str = "results/preprocessing_samples"):
        """Saves before/after comparison panel for each MIP step to results/preprocessing_samples/."""
        os.makedirs(output_dir, exist_ok=True)
        res = self.process(raw_img)

        fig, axes = plt.subplots(2, 3, figsize=(14, 9))
        axes = axes.flatten()

        axes[0].imshow(res["original"], cmap="gray")
        axes[0].set_title("1. Original Real Chest X-Ray")
        axes[0].axis("off")

        axes[1].imshow(res["denoised"], cmap="gray")
        axes[1].set_title("2. Noise Removal (Gaussian Filter)")
        axes[1].axis("off")

        axes[2].imshow(res["enhanced"], cmap="gray")
        axes[2].set_title("3. Contrast Enhancement (CLAHE clip=2.5)")
        axes[2].axis("off")

        axes[3].imshow(res["lung_mask"], cmap="bone")
        axes[3].set_title("4. Lung-Field Segmentation Mask")
        axes[3].axis("off")

        axes[4].imshow(res["canny_edges"], cmap="magma")
        axes[4].set_title("5. Canny Edge Detection (Lung Boundaries)")
        axes[4].axis("off")

        # Show bounding box on enhanced image
        bbox_img = cv2.cvtColor(res["enhanced"], cv2.COLOR_GRAY2RGB)
        x, y, w, h = res["roi_bbox"]
        cv2.rectangle(bbox_img, (x, y), (x + w, y + h), (0, 255, 0), 3)
        axes[5].imshow(bbox_img)
        axes[5].set_title("6. ROI Bounding Box & Transformation")
        axes[5].axis("off")

        plt.tight_layout()
        panel_path = os.path.join(output_dir, "mip_pipeline_panel.png")
        plt.savefig(panel_path, dpi=200, bbox_inches="tight")
        plt.close()

        # Save individual step images as well
        cv2.imwrite(os.path.join(output_dir, "step1_original.png"), res["original"])
        cv2.imwrite(os.path.join(output_dir, "step2_denoised.png"), res["denoised"])
        cv2.imwrite(os.path.join(output_dir, "step3_enhanced_clahe.png"), res["enhanced"])
        cv2.imwrite(os.path.join(output_dir, "step4_lung_segmentation.png"), res["lung_mask"])
        cv2.imwrite(os.path.join(output_dir, "step5_canny_edges.png"), res["canny_edges"])

        print(f"Saved MIP pipeline panel and steps to {output_dir}")
        return panel_path
