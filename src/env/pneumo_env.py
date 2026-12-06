import os
import cv2
import numpy as np
import pandas as pd
import random
from typing import Tuple, Dict, Any, Optional, List

class PneumoEnv:
    """
    Sequential Decision MDP Environment for Pure Anatomical Localization & Attention ROI Proposal.
    (22AIE401 Deep RL Coverage).
    """

    ACTION_SHIFT_UP = 0
    ACTION_SHIFT_DOWN = 1
    ACTION_SHIFT_LEFT = 2
    ACTION_SHIFT_RIGHT = 3
    ACTION_ZOOM_IN = 4
    ACTION_ZOOM_OUT = 5
    ACTION_COMMIT_ROI = 6

    NUM_ACTIONS = 7
    CROP_SIZE = (64, 64)

    def __init__(self, df: pd.DataFrame, 
                 preprocessor=None,
                 max_steps: int = 15,
                 use_reward_shaping: bool = True,
                 curriculum_start: bool = True,
                 multiscale_zoom: bool = True):
        self.df = df.reset_index(drop=True)
        self.preprocessor = preprocessor
        self.max_steps = max_steps
        self.use_reward_shaping = use_reward_shaping
        self.curriculum_start = curriculum_start
        self.multiscale_zoom = multiscale_zoom

        self.current_idx = 0
        self.img = None
        self.mask = None
        self.lung_mask = None
        self.roi_bbox = None
        self.gt_label = 0
        self.bbox = [0.0, 0.0, 1.0, 1.0] # [x, y, w, h] normalized
        self.history = [0] * 4
        self.steps = 0
        self.candidate_boxes = [] # [(iou, bbox, crop)]

    def reset(self, idx: Optional[int] = None) -> Dict[str, np.ndarray]:
        if idx is None:
            self.current_idx = random.randint(0, len(self.df) - 1)
        else:
            self.current_idx = idx % len(self.df)

        row = self.df.iloc[self.current_idx]
        self.gt_label = int(row['HasPneumothorax'])

        raw_img = cv2.imread(row['ImagePath'], cv2.IMREAD_GRAYSCALE)
        raw_mask = cv2.imread(row['MaskPath'], cv2.IMREAD_GRAYSCALE) if os.path.exists(row.get('MaskPath', '')) else None

        if raw_img is None:
            raw_img = np.zeros((256, 256), dtype=np.uint8)
        if raw_mask is None:
            raw_mask = np.zeros((256, 256), dtype=np.uint8)

        H, W = raw_img.shape
        self.img = cv2.resize(raw_img, (256, 256))
        self.mask = cv2.resize(raw_mask, (256, 256))

        if self.preprocessor:
            proc_res = self.preprocessor.process(self.img)
            self.lung_mask = proc_res['lung_mask']
            self.roi_bbox = proc_res['roi_bbox']
        else:
            self.lung_mask = (self.img > 50).astype(np.uint8) * 255
            self.roi_bbox = (int(W * 0.15), int(H * 0.15), int(W * 0.70), int(H * 0.70))

        # Target mask for localization: true pneumothorax mask if positive, or lung mask if negative
        if self.gt_label == 1 and np.sum(self.mask) > 10:
            self.target_mask = self.mask
        else:
            self.target_mask = self.lung_mask

        # Bounding box initialization
        if self.curriculum_start:
            rx, ry, rw, rh = self.roi_bbox
            self.bbox = [rx / 256.0, ry / 256.0, rw / 256.0, rh / 256.0]
        else:
            w_norm, h_norm = random.uniform(0.3, 0.6), random.uniform(0.3, 0.6)
            x_norm = random.uniform(0.0, 1.0 - w_norm)
            y_norm = random.uniform(0.0, 1.0 - h_norm)
            self.bbox = [x_norm, y_norm, w_norm, h_norm]

        self.history = [0] * 4
        self.steps = 0
        self.candidate_boxes = []

        initial_iou = self._calc_iou(self.bbox, self.target_mask)
        obs = self._get_observation()
        self.candidate_boxes.append((initial_iou, list(self.bbox), obs["crop"]))

        return obs

    def _get_observation(self) -> Dict[str, np.ndarray]:
        H, W = self.img.shape
        x, y, w, h = self.bbox

        px, py = int(x * W), int(y * H)
        pw, ph = int(w * W), int(h * H)

        px = max(0, min(W - 10, px))
        py = max(0, min(H - 10, py))
        pw = max(10, min(W - px, pw))
        ph = max(10, min(H - py, ph))

        crop = self.img[py:py + ph, px:px + pw]
        if crop.size == 0:
            crop = np.zeros(self.CROP_SIZE, dtype=np.uint8)
        else:
            crop = cv2.resize(crop, self.CROP_SIZE)

        crop_norm = (crop.astype(np.float32) / 255.0)[None, ...] # (1, 64, 64)
        bbox_arr = np.array(self.bbox, dtype=np.float32)
        history_arr = np.array(self.history, dtype=np.float32)

        return {
            "crop": crop_norm,
            "bbox": bbox_arr,
            "history": history_arr
        }

    def _calc_iou(self, bbox_norm: List[float], mask_256: np.ndarray) -> float:
        x, y, w, h = bbox_norm
        px, py = int(x * 256), int(y * 256)
        pw, ph = int(w * 256), int(h * 256)
        
        box_mask = np.zeros((256, 256), dtype=np.uint8)
        cv2.rectangle(box_mask, (px, py), (px + pw, py + ph), 1, -1)

        target_binary = (mask_256 > 0).astype(np.uint8)
        intersection = np.sum(box_mask & target_binary)
        union = np.sum(box_mask | target_binary) + 1e-6
        return float(intersection / union)

    def step(self, action: int) -> Tuple[Dict[str, np.ndarray], float, bool, Dict[str, Any]]:
        self.steps += 1
        self.history.append(action)
        self.history = self.history[-4:]

        old_iou = self._calc_iou(self.bbox, self.target_mask)
        x, y, w, h = self.bbox
        delta = 0.08
        zoom_factor = 0.85 if self.multiscale_zoom else 0.90

        reward = -0.01  # small exploration step cost
        done = False

        if action == self.ACTION_SHIFT_UP:
            y = max(0.0, y - delta * h)
        elif action == self.ACTION_SHIFT_DOWN:
            y = min(1.0 - h, y + delta * h)
        elif action == self.ACTION_SHIFT_LEFT:
            x = max(0.0, x - delta * w)
        elif action == self.ACTION_SHIFT_RIGHT:
            x = min(1.0 - w, x + delta * w)
        elif action == self.ACTION_ZOOM_IN:
            nw, nh = w * zoom_factor, h * zoom_factor
            x += (w - nw) / 2.0
            y += (h - nh) / 2.0
            w, h = max(0.12, nw), max(0.12, nh)
        elif action == self.ACTION_ZOOM_OUT:
            nw, nh = min(1.0, w / zoom_factor), min(1.0, h / zoom_factor)
            x = max(0.0, x - (nw - w) / 2.0)
            y = max(0.0, y - (nh - h) / 2.0)
            w, h = min(1.0 - x, nw), min(1.0 - y, nh)
        elif action == self.ACTION_COMMIT_ROI:
            done = True

        self.bbox = [float(x), float(y), float(w), float(h)]
        new_iou = self._calc_iou(self.bbox, self.target_mask)

        # Record candidate box
        obs = self._get_observation()
        self.candidate_boxes.append((new_iou, list(self.bbox), obs["crop"]))

        # Continuous Localization Reward: Delta IoU
        if self.use_reward_shaping:
            reward += 2.0 * (new_iou - old_iou)

        if done:
            # Terminal localization payoff based on final IoU
            reward += 3.0 * new_iou
            if new_iou > 0.40:
                reward += 1.0

        if self.steps >= self.max_steps and not done:
            done = True
            reward += 1.5 * new_iou

        # Sort candidate boxes by IoU
        sorted_candidates = sorted(self.candidate_boxes, key=lambda c: c[0], reverse=True)
        top2 = sorted_candidates[:2]

        info = {
            "final_iou": new_iou,
            "best_iou": sorted_candidates[0][0],
            "top_candidates": top2,
            "best_bbox": sorted_candidates[0][1],
            "gt_label": self.gt_label
        }

        return obs, reward, done, info
