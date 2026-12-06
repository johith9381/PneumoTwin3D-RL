import io
import os
from typing import Tuple, Dict, Any
import cv2
import numpy as np
import pydicom
from PIL import Image


def _to_uint8_windowed(arr: np.ndarray, p_low: float = 0.5, p_high: float = 99.5) -> np.ndarray:
    arr_f = arr.astype(np.float32)
    lo = np.percentile(arr_f, p_low)
    hi = np.percentile(arr_f, p_high)
    if hi <= lo + 1e-6:
        lo = float(np.min(arr_f))
        hi = float(np.max(arr_f))
    if hi <= lo + 1e-6:
        return np.zeros(arr_f.shape, dtype=np.uint8)
    scaled = np.clip((arr_f - lo) / (hi - lo), 0.0, 1.0) * 255.0
    return scaled.astype(np.uint8)


def load_medical_image_bytes(raw_bytes: bytes, filename: str = "") -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Universal radiograph loader supporting DICOM (.dcm), 16-bit PNG/TIFF,
    RGBA/RGB/Grayscale PNG/JPG/WEBP, with MONOCHROME1 handling.

    Returns:
        img_bgr: uint8 BGR image for DomainGate & visualization
        img_gray: uint8 grayscale radiograph (air=dark, bone=bright)
        meta: dict with format/bit-depth/inversion info
    """
    ext = os.path.splitext(filename.lower())[1]
    is_dcm = ext == ".dcm" or (len(raw_bytes) > 132 and raw_bytes[128:132] == b"DICM")

    meta: Dict[str, Any] = {
        "source_format": "DICOM" if is_dcm else (ext.lstrip(".").upper() or "IMAGE"),
        "inverted_monochrome": False,
        "bit_depth": 8,
    }

    if is_dcm:
        ds = pydicom.dcmread(io.BytesIO(raw_bytes), force=True)
        arr = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
        intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
        arr = arr * slope + intercept

        # Apply DICOM windowing if present
        wc = getattr(ds, "WindowCenter", None)
        ww = getattr(ds, "WindowWidth", None)
        if wc is not None and ww is not None:
            try:
                wc_val = float(wc[0]) if hasattr(wc, "__len__") and not isinstance(wc, str) else float(wc)
                ww_val = float(ww[0]) if hasattr(ww, "__len__") and not isinstance(ww, str) else float(ww)
                if ww_val > 1.0:
                    lo, hi = wc_val - ww_val / 2.0, wc_val + ww_val / 2.0
                    arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0) * 255.0
                    img_gray = arr.astype(np.uint8)
                else:
                    img_gray = _to_uint8_windowed(arr)
            except Exception:
                img_gray = _to_uint8_windowed(arr)
        else:
            img_gray = _to_uint8_windowed(arr)

        photometric = str(getattr(ds, "PhotometricInterpretation", "")).upper()
        if photometric == "MONOCHROME1":
            img_gray = 255 - img_gray
            meta["inverted_monochrome"] = True

        meta["bit_depth"] = int(getattr(ds, "BitsStored", 16))
        img_bgr = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
        return img_bgr, img_gray, meta

    # Try OpenCV IMREAD_UNCHANGED first (preserves 16-bit PNG/TIFF)
    nparr = np.frombuffer(raw_bytes, np.uint8)
    decoded = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        # Fallback to PIL for WEBP/HEIC/unusual encodings
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        rgb = np.array(pil_img)
        decoded = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    if decoded.dtype == np.uint16 or np.max(decoded) > 255:
        meta["bit_depth"] = 16
        if len(decoded.shape) == 3:
            decoded = cv2.cvtColor(decoded, cv2.COLOR_BGR2GRAY)
        img_gray = _to_uint8_windowed(decoded)
        img_bgr = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
        return img_bgr, img_gray, meta

    if len(decoded.shape) == 2:
        img_gray = decoded
        img_bgr = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    elif decoded.shape[2] == 4:
        # Handle RGBA transparent PNGs over white or black
        alpha = decoded[:, :, 3:4].astype(np.float32) / 255.0
        rgb_part = decoded[:, :, :3].astype(np.float32)
        img_bgr = (rgb_part * alpha).astype(np.uint8)
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    else:
        img_bgr = decoded[:, :, :3]
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Heuristic check ONLY if external monochrome image appears photographic-negative
    # (bright white outer corners > 210 while central bone/mediastinum is dark instead of bright)
    h, w = img_gray.shape
    if h >= 32 and w >= 32:
        c_sz_h, c_sz_w = max(8, h // 12), max(8, w // 12)
        corners = np.concatenate([
            img_gray[:c_sz_h, :c_sz_w].ravel(),
            img_gray[:c_sz_h, -c_sz_w:].ravel(),
            img_gray[-c_sz_h:, :c_sz_w].ravel(),
            img_gray[-c_sz_h:, -c_sz_w:].ravel(),
        ])
        center = img_gray[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        mean_sat = float(np.mean(hsv[:, :, 1]))
        if mean_sat < 25.0 and np.median(corners) > 200 and np.percentile(center, 15) < 95 and np.mean(img_gray) > 120:
            img_gray = 255 - img_gray
            img_bgr = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
            meta["inverted_monochrome"] = True

    return img_bgr, img_gray, meta
