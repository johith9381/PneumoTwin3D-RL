import random
from typing import Dict, Any, List, Optional, Tuple
import cv2
import numpy as np


def mask_to_tight_bbox(mask: np.ndarray) -> List[float]:
    """Converts binary mask (H, W) into normalized [x, y, w, h] bounding box."""
    ys, xs = np.where(mask > 0)
    if len(xs) < 4 or len(ys) < 4:
        return [0.25, 0.20, 0.50, 0.55]
    H, W = mask.shape[:2]
    x1, x2 = float(np.min(xs)) / W, float(np.max(xs) + 1) / W
    y1, y2 = float(np.min(ys)) / H, float(np.max(ys) + 1) / H
    return [x1, y1, max(0.05, x2 - x1), max(0.05, y2 - y1)]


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


class PneumoLocEnvV2:
    """
    9-Action Aspect-Aware Sequential Decision MDP for Pneumothorax Localization.
    State observation:
      - crop: (3, 64, 64) [CLAHE X-ray, Lung Field Mask, Pleural Probability Map]
      - vec:  (12,) [bbox(4), action_history(4), center_dx, center_dy, mean_heat, max_heat]
    Actions (9 discrete):
      0: Up, 1: Down, 2: Left, 3: Right,
      4: Zoom In, 5: Zoom Out, 6: Narrower (W-), 7: Shorter (H-), 8: Commit/Trigger
    """
    ACTION_SHIFT_UP = 0
    ACTION_SHIFT_DOWN = 1
    ACTION_SHIFT_LEFT = 2
    ACTION_SHIFT_RIGHT = 3
    ACTION_ZOOM_IN = 4
    ACTION_ZOOM_OUT = 5
    ACTION_NARROW = 6
    ACTION_SHORTEN = 7
    ACTION_COMMIT_ROI = 8
    NUM_ACTIONS = 9
    CROP_SIZE = (64, 64)

    def __init__(self, samples: List[Dict[str, Any]], max_steps: int = 20):
        self.samples = samples
        self.max_steps = max_steps
        self.img = None
        self.lung_mask = None
        self.heat_map = None
        self.gt_bbox = [0.25, 0.20, 0.45, 0.45]
        self.bbox = [0.10, 0.10, 0.80, 0.80]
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
        self.bbox = list(item.get("init_bbox", [0.10, 0.10, 0.80, 0.80]))
        self.history = [0.0, 0.0, 0.0, 0.0]
        self.steps = 0
        self.best_iou = bbox_iou(self.bbox, self.gt_bbox)
        self.best_bbox = list(self.bbox)
        return self._get_obs()

    def _get_obs(self) -> Dict[str, np.ndarray]:
        H, W = 256, 256
        x, y, w, h = self.bbox
        px = max(0, min(W - 12, int(x * W)))
        py = max(0, min(H - 12, int(y * H)))
        pw = max(12, min(W - px, int(w * W)))
        ph = max(12, min(H - py, int(h * H)))

        c_img = cv2.resize(self.img[py:py + ph, px:px + pw], self.CROP_SIZE).astype(np.float32) / 255.0
        c_lung = cv2.resize(self.lung_mask[py:py + ph, px:px + pw], self.CROP_SIZE).astype(np.float32) / 255.0
        c_heat = cv2.resize(self.heat_map[py:py + ph, px:px + pw], self.CROP_SIZE).astype(np.float32)
        crop_3 = np.stack([c_img, c_lung, c_heat], axis=0).astype(np.float32)

        total_h = float(np.sum(self.heat_map)) + 1e-6
        ys, xs = np.mgrid[0:H, 0:W]
        hx = float(np.sum(xs * self.heat_map) / total_h) / W
        hy = float(np.sum(ys * self.heat_map) / total_h) / H
        dx = hx - (x + 0.5 * w)
        dy = hy - (y + 0.5 * h)
        heat_in_box = float(np.mean(c_heat))
        heat_max_box = float(np.max(c_heat))

        vec = np.array(
            [x, y, w, h] + self.history + [dx, dy, heat_in_box, heat_max_box],
            dtype=np.float32,
        )
        return {"crop": crop_3, "vec": vec}

    def step(self, action: int) -> Tuple[Dict[str, np.ndarray], float, bool, Dict[str, Any]]:
        self.steps += 1
        self.history = self.history[1:] + [action / 8.0]
        old_iou = bbox_iou(self.bbox, self.gt_bbox)

        x, y, w, h = self.bbox
        shift_x = max(0.04, 0.16 * w)
        shift_y = max(0.04, 0.16 * h)
        scale_in = 0.78
        done = False
        reward = -0.015

        if action == self.ACTION_SHIFT_UP:
            y = max(0.0, y - shift_y)
        elif action == self.ACTION_SHIFT_DOWN:
            y = min(1.0 - h, y + shift_y)
        elif action == self.ACTION_SHIFT_LEFT:
            x = max(0.0, x - shift_x)
        elif action == self.ACTION_SHIFT_RIGHT:
            x = min(1.0 - w, x + shift_x)
        elif action == self.ACTION_ZOOM_IN:
            nw, nh = max(0.06, w * scale_in), max(0.06, h * scale_in)
            x += (w - nw) * 0.5
            y += (h - nh) * 0.5
            w, h = nw, nh
        elif action == self.ACTION_ZOOM_OUT:
            nw, nh = min(0.95, w / scale_in), min(0.95, h / scale_in)
            x = max(0.0, min(1.0 - nw, x - (nw - w) * 0.5))
            y = max(0.0, min(1.0 - nh, y - (nh - h) * 0.5))
            w, h = nw, nh
        elif action == self.ACTION_NARROW:
            nw = max(0.06, w * scale_in)
            x += (w - nw) * 0.5
            w = nw
        elif action == self.ACTION_SHORTEN:
            nh = max(0.06, h * scale_in)
            y += (h - nh) * 0.5
            h = nh
        elif action == self.ACTION_COMMIT_ROI:
            done = True

        self.bbox = [float(x), float(y), float(w), float(h)]
        new_iou = bbox_iou(self.bbox, self.gt_bbox)
        if new_iou > self.best_iou:
            self.best_iou = new_iou
            self.best_bbox = list(self.bbox)

        reward += 4.0 * (new_iou - old_iou)

        if done:
            reward += 5.0 * new_iou + (2.0 if new_iou >= 0.50 else (0.5 if new_iou >= 0.25 else -0.5))
        elif self.steps >= self.max_steps:
            done = True
            reward += 2.5 * new_iou

        obs = self._get_obs()
        info = {
            "final_iou": new_iou,
            "best_iou": self.best_iou,
            "bbox": list(self.bbox),
            "best_bbox": list(self.best_bbox),
        }
        return obs, float(reward), done, info
