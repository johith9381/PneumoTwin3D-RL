import random
from typing import Dict, Any, List, Optional, Tuple
import cv2
import numpy as np


def mask_to_tight_bbox(mask: np.ndarray) -> List[float]:
    """Converts binary mask (H, W) into normalized [x, y, w, h] bounding box."""
    ys, xs = np.where(mask > 0)
    if len(xs) < 4 or len(ys) < 4:
        return [0.20, 0.15, 0.60, 0.60]
    H, W = mask.shape[:2]
    x1, x2 = float(np.min(xs)) / W, float(np.max(xs) + 1) / W
    y1, y2 = float(np.min(ys)) / H, float(np.max(ys) + 1) / H
    return [x1, y1, max(0.05, x2 - x1), max(0.05, y2 - y1)]


def unet_dominant_component_bbox(heat_256: np.ndarray, thresh: float = 0.32) -> List[float]:
    """
    Extracts the dominant probability-mass connected component from the U-Net heatmap
    to suppress isolated contralateral/diaphragmatic noise fragments as an RL prior.
    """
    H, W = heat_256.shape[:2]
    bin_m = (heat_256 >= thresh).astype(np.uint8)
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
    best_lbl = -1
    best_mass = -1.0
    for lbl in range(1, num_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 10:
            continue
        mass = float(np.sum(heat_256[labels == lbl]))
        if mass > best_mass:
            best_mass = mass
            best_lbl = lbl

    if best_lbl != -1:
        x = float(stats[best_lbl, cv2.CC_STAT_LEFT]) / W
        y = float(stats[best_lbl, cv2.CC_STAT_TOP]) / H
        w = max(0.06, float(stats[best_lbl, cv2.CC_STAT_WIDTH]) / W)
        h = max(0.06, float(stats[best_lbl, cv2.CC_STAT_HEIGHT]) / H)
        return [x, y, min(0.95 - x, w), min(0.95 - y, h)]

    # Fallback: center a 0.34 x 0.40 box on Gaussian-smoothed peak probability
    smooth = cv2.GaussianBlur(heat_256.astype(np.float32), (15, 15), 0)
    py, px = np.unravel_index(int(np.argmax(smooth)), smooth.shape)
    cx, cy = float(px) / W, float(py) / H
    w, h = 0.34, 0.40
    x = max(0.02, min(0.98 - w, cx - 0.5 * w))
    y = max(0.02, min(0.98 - h, cy - 0.5 * h))
    return [x, y, w, h]


def bbox_iou(b1: List[float], b2: List[float]) -> float:
    """Exact box-to-box Intersection over Union for [x, y, w, h]."""
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix1 = max(x1, x2)
    iy1 = max(y1, y2)
    ix2 = min(x1 + w1, x2 + w2)
    iy2 = min(y1 + h1, y2 + h2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    union = w1 * h1 + w2 * h2 - inter + 1e-8
    return float(inter / union)


class PneumoLocEnvV3:
    """
    11-Action U-Net-Prior Active Sequential Box Refiner MDP.
    Observation:
      - crop: (3, 64, 64) [CLAHE CXR, Lung Mask, U-Net Heatmap]
      - vec:  (20,) [bbox(4), history(4), center_dx, center_dy, mean_heat, max_heat,
                     out_top, out_bottom, out_left, out_right,
                     in_top, in_bottom, in_left, in_right]
    Actions (11 discrete):
      0: Shift Up, 1: Shift Down, 2: Shift Left, 3: Shift Right
      4: Shrink Balanced (W-, H-), 5: Expand Balanced (W+, H+)
      6: Narrow (W-), 7: Widen (W+)
      8: Shorten (H-), 9: Taller (H+)
      10: Commit ROI
    """
    ACTION_SHIFT_UP = 0
    ACTION_SHIFT_DOWN = 1
    ACTION_SHIFT_LEFT = 2
    ACTION_SHIFT_RIGHT = 3
    ACTION_SHRINK = 4
    ACTION_EXPAND = 5
    ACTION_NARROW = 6
    ACTION_WIDEN = 7
    ACTION_SHORTEN = 8
    ACTION_TALLER = 9
    ACTION_COMMIT_ROI = 10
    NUM_ACTIONS = 11
    CROP_SIZE = (64, 64)
    ACTION_NAMES = [
        "Shift Up", "Shift Down", "Shift Left", "Shift Right",
        "Shrink Box", "Expand Box", "Narrow W-", "Widen W+",
        "Shorten H-", "Taller H+", "Commit ROI",
    ]

    def __init__(self, samples: List[Dict[str, Any]], max_steps: int = 8):
        self.samples = samples
        self.max_steps = max_steps
        self.img = None
        self.lung_mask = None
        self.heat_map = None
        self.gt_bbox = [0.25, 0.20, 0.45, 0.45]
        self.bbox = [0.20, 0.15, 0.40, 0.45]
        self.init_iou = 0.0
        self.history = [0.0, 0.0, 0.0, 0.0]
        self.steps = 0
        self.best_iou = 0.0
        self.best_bbox = list(self.bbox)

    def reset(self, idx: Optional[int] = None, precomputed: Optional[Dict[str, Any]] = None) -> Dict[str, np.ndarray]:
        if precomputed is not None:
            item = precomputed
        else:
            idx = random.randint(0, len(self.samples) - 1) if idx is None else (idx % len(self.samples))
            item = self.samples[idx]

        self.img = item["img_256"]
        self.lung_mask = item["lung_256"]
        self.heat_map = item["heat_256"]
        self.gt_bbox = list(item.get("gt_bbox", [0.2, 0.2, 0.5, 0.5]))
        if "prior_bbox" in item:
            self.bbox = list(item["prior_bbox"])
        else:
            self.bbox = unet_dominant_component_bbox(self.heat_map)
        self.init_iou = bbox_iou(self.bbox, self.gt_bbox)
        self.history = [0.0, 0.0, 0.0, 0.0]
        self.steps = 0
        self.best_iou = self.init_iou
        self.best_bbox = list(self.bbox)
        return self._get_obs()

    def _get_obs(self) -> Dict[str, np.ndarray]:
        H, W = 256, 256
        x, y, w, h = self.bbox
        # 1.6x context viewport centered on current bbox so CNN sees pleural lines just outside edges
        cx, cy = x + 0.5 * w, y + 0.5 * h
        cw, ch = min(1.0, max(0.20, w * 1.6)), min(1.0, max(0.20, h * 1.6))
        vx0 = max(0.0, min(1.0 - cw, cx - 0.5 * cw))
        vy0 = max(0.0, min(1.0 - ch, cy - 0.5 * ch))
        px = max(0, min(W - 16, int(vx0 * W)))
        py = max(0, min(H - 16, int(vy0 * H)))
        pw = max(16, min(W - px, int(cw * W)))
        ph = max(16, min(H - py, int(ch * H)))

        # Binary indicator mask of current box inside the context viewport
        box_canvas = np.zeros((H, W), dtype=np.float32)
        bx0, by0 = max(0, int(x * W)), max(0, int(y * H))
        bx1, by1 = min(W, int((x + w) * W)), min(H, int((y + h) * H))
        box_canvas[by0:by1, bx0:bx1] = 1.0

        c_img = cv2.resize(self.img[py:py + ph, px:px + pw], self.CROP_SIZE).astype(np.float32) / 255.0
        c_lung = cv2.resize(self.lung_mask[py:py + ph, px:px + pw], self.CROP_SIZE).astype(np.float32) / 255.0
        c_heat = cv2.resize(self.heat_map[py:py + ph, px:px + pw], self.CROP_SIZE).astype(np.float32)
        c_box = cv2.resize(box_canvas[py:py + ph, px:px + pw], self.CROP_SIZE, interpolation=cv2.INTER_NEAREST).astype(np.float32)
        crop_4 = np.stack([c_img, c_lung, c_heat, c_box], axis=0).astype(np.float32)

        # Global heatmap centroid offset & scalar border heat probes
        total_h = float(np.sum(self.heat_map)) + 1e-6
        ys, xs = np.mgrid[0:H, 0:W]
        hx = float(np.sum(xs * self.heat_map) / total_h) / W
        hy = float(np.sum(ys * self.heat_map) / total_h) / H
        dx = hx - cx
        dy = hy - cy
        in_patch = self.heat_map[by0:max(by0 + 1, by1), bx0:max(bx0 + 1, bx1)]
        heat_in_box = float(np.mean(in_patch)) if in_patch.size > 0 else 0.0
        heat_max_box = float(np.max(in_patch)) if in_patch.size > 0 else 0.0

        m = 16
        def safe_mean(y0, y1, x0, x1):
            y0, y1 = max(0, y0), min(H, y1)
            x0, x1 = max(0, x0), min(W, x1)
            if y1 <= y0 or x1 <= x0:
                return 0.0
            return float(np.mean(self.heat_map[y0:y1, x0:x1]))

        out_top = safe_mean(by0 - m, by0, bx0, bx1)
        out_bot = safe_mean(by1, by1 + m, bx0, bx1)
        out_left = safe_mean(by0, by1, bx0 - m, bx0)
        out_right = safe_mean(by0, by1, bx1, bx1 + m)

        bw = max(2, int(0.20 * (bx1 - bx0)))
        bh = max(2, int(0.20 * (by1 - by0)))
        in_top = safe_mean(by0, by0 + bh, bx0, bx1)
        in_bot = safe_mean(by1 - bh, by1, bx0, bx1)
        in_left = safe_mean(by0, by1, bx0, bx0 + bw)
        in_right = safe_mean(by0, by1, bx1 - bw, bx1)

        vec = np.array(
            [x, y, w, h] + self.history + [
                dx, dy, heat_in_box, heat_max_box,
                out_top, out_bot, out_left, out_right,
                in_top, in_bot, in_left, in_right,
            ],
            dtype=np.float32,
        )
        return {"crop": crop_4, "vec": vec}

    @staticmethod
    def _apply_action(bbox: List[float], action: int) -> List[float]:
        x, y, w, h = bbox
        shift_x = max(0.025, 0.12 * w)
        shift_y = max(0.025, 0.12 * h)
        s_in, s_out = 0.88, 1.0 / 0.88

        if action == PneumoLocEnvV3.ACTION_SHIFT_UP:
            y = max(0.0, y - shift_y)
        elif action == PneumoLocEnvV3.ACTION_SHIFT_DOWN:
            y = min(1.0 - h, y + shift_y)
        elif action == PneumoLocEnvV3.ACTION_SHIFT_LEFT:
            x = max(0.0, x - shift_x)
        elif action == PneumoLocEnvV3.ACTION_SHIFT_RIGHT:
            x = min(1.0 - w, x + shift_x)
        elif action == PneumoLocEnvV3.ACTION_SHRINK:
            nw, nh = max(0.06, w * s_in), max(0.06, h * s_in)
            x += (w - nw) * 0.5
            y += (h - nh) * 0.5
            w, h = nw, nh
        elif action == PneumoLocEnvV3.ACTION_EXPAND:
            nw, nh = min(0.95, w * s_out), min(0.95, h * s_out)
            x = max(0.0, min(1.0 - nw, x - (nw - w) * 0.5))
            y = max(0.0, min(1.0 - nh, y - (nh - h) * 0.5))
            w, h = nw, nh
        elif action == PneumoLocEnvV3.ACTION_NARROW:
            nw = max(0.06, w * s_in)
            x += (w - nw) * 0.5
            w = nw
        elif action == PneumoLocEnvV3.ACTION_WIDEN:
            nw = min(0.95, w * s_out)
            x = max(0.0, min(1.0 - nw, x - (nw - w) * 0.5))
            w = nw
        elif action == PneumoLocEnvV3.ACTION_SHORTEN:
            nh = max(0.06, h * s_in)
            y += (h - nh) * 0.5
            h = nh
        elif action == PneumoLocEnvV3.ACTION_TALLER:
            nh = min(0.95, h * s_out)
            y = max(0.0, min(1.0 - nh, y - (nh - h) * 0.5))
            h = nh

        return [float(x), float(y), float(w), float(h)]

    def oracle_action(self) -> int:
        """One-step greedy IoU oracle used only during guided training replay."""
        cur_iou = bbox_iou(self.bbox, self.gt_bbox)
        best_a = self.ACTION_COMMIT_ROI
        best_iou = cur_iou + 0.002  # require strict gain to avoid redundant steps
        for a in range(self.NUM_ACTIONS - 1):
            cand = self._apply_action(self.bbox, a)
            ci = bbox_iou(cand, self.gt_bbox)
            if ci > best_iou:
                best_iou = ci
                best_a = a
        return best_a

    def step(self, action: int) -> Tuple[Dict[str, np.ndarray], float, bool, Dict[str, Any]]:
        self.steps += 1
        self.history = self.history[1:] + [action / 10.0]
        old_iou = bbox_iou(self.bbox, self.gt_bbox)

        done = (action == self.ACTION_COMMIT_ROI)
        if done:
            reward = 0.0
        else:
            self.bbox = self._apply_action(self.bbox, action)
            new_iou = bbox_iou(self.bbox, self.gt_bbox)
            if new_iou > self.best_iou:
                self.best_iou = new_iou
                self.best_bbox = list(self.bbox)
            reward = 10.0 * (new_iou - old_iou) - 0.015
            if self.steps >= self.max_steps:
                done = True

        new_iou = bbox_iou(self.bbox, self.gt_bbox)

        obs = self._get_obs()
        info = {
            "final_iou": new_iou,
            "best_iou": self.best_iou,
            "bbox": list(self.bbox),
            "best_bbox": list(self.best_bbox),
        }
        return obs, float(reward), done, info
