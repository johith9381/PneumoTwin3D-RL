import os
from pathlib import Path
from typing import Dict, List, Tuple
import pandas as pd
import numpy as np

from src.preprocessing.dataset import scan_and_load_real_dataset, split_real_dataset

NIH_KEYWORDS = [
    "No Finding",
    "Pneumothorax",
    "Effusion",
    "Atelectasis",
    "Infiltration",
    "Consolidation",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Cardiomegaly",
    "Hernia",
]


def load_nih_chestxray14(nih_dir: str = "data/NIH-ChestXray14") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads NIH ChestX-ray14 (112,120 CXRs, 30,805 unique patients) with strict
    keyword parsing matching our Pneumothorax binary target + multi-label tags,
    official patient-level train_val / test split assignment, and bounding boxes.
    """
    root = Path(nih_dir)
    entry_csv = root / "Data_Entry_2017.csv"
    bbox_csv = root / "BBox_List_2017.csv"
    train_val_txt = root / "train_val_list.txt"
    test_txt = root / "test_list.txt"

    if not entry_csv.exists():
        raise FileNotFoundError(f"NIH Data_Entry_2017.csv not found at {entry_csv}")

    # Index all PNG paths rapidly using os.walk
    img_map: Dict[str, str] = {}
    for r_dir, _, fnames in os.walk(root):
        for fn in fnames:
            if fn.endswith(".png"):
                img_map[fn] = os.path.join(r_dir, fn)

    df = pd.read_csv(entry_csv)
    df["ImagePath"] = df["Image Index"].map(img_map)
    df = df[df["ImagePath"].notna()].copy().reset_index(drop=True)

    # Exact keyword matching on Finding Labels (pipe-delimited)
    labels_series = df["Finding Labels"].fillna("").astype(str)
    df["KeywordList"] = labels_series.apply(lambda s: [k.strip() for k in s.split("|") if k.strip()])
    df["HasPneumothorax"] = df["KeywordList"].apply(lambda ks: int("Pneumothorax" in ks))
    df["IsNormal"] = df["KeywordList"].apply(lambda ks: int(ks == ["No Finding"]))

    # Binary columns for each clinical keyword for confounder & co-morbidity analysis
    for kw in NIH_KEYWORDS:
        col = f"kw_{kw.lower().replace(' ', '_')}"
        df[col] = df["KeywordList"].apply(lambda ks, k=kw: int(k in ks))

    # Official patient-level train_val vs test list
    test_set = set(test_txt.read_text().splitlines()) if test_txt.exists() else set()
    df["official_split"] = df["Image Index"].apply(lambda x: "test" if x in test_set else "train_val")
    df["Cohort"] = "NIH-ChestXray14"
    df["PatientKey"] = "NIH_" + df["Patient ID"].astype(str)

    # Load radiologist bounding boxes (BBox_List_2017.csv)
    bbox_df = pd.DataFrame()
    if bbox_csv.exists():
        bbox_df = pd.read_csv(bbox_csv)
        # Clean unnamed trailing columns if any
        bbox_df = bbox_df.loc[:, ~bbox_df.columns.str.contains("^Unnamed")]
        bbox_df["ImagePath"] = bbox_df["Image Index"].map(img_map)
        bbox_df = bbox_df[bbox_df["ImagePath"].notna()].copy().reset_index(drop=True)
        # NIH BBox_List_2017.csv coordinates are strictly in 1024x1024 standard space
        norm_boxes = []
        for _, r in bbox_df.iterrows():
            bx = float(r.iloc[2]) / 1024.0
            by = float(r.iloc[3]) / 1024.0
            bw = float(r.iloc[4]) / 1024.0
            bh = float(r.iloc[5]) / 1024.0
            norm_boxes.append((
                max(0.0, min(1.0, bx)),
                max(0.0, min(1.0, by)),
                max(0.01, min(1.0, bw)),
                max(0.01, min(1.0, bh)),
            ))
        bbox_df["norm_x"] = [b[0] for b in norm_boxes]
        bbox_df["norm_y"] = [b[1] for b in norm_boxes]
        bbox_df["norm_w"] = [b[2] for b in norm_boxes]
        bbox_df["norm_h"] = [b[3] for b in norm_boxes]

    return df, bbox_df


def split_nih_patient_level(
    df: pd.DataFrame, val_ratio: float = 0.15, seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Strictly patient-disjoint Train / Val / Test splits for NIH ChestX-ray14.
    Honors the official NIH test_list.txt (which is already patient-disjoint),
    and splits official train_val into patient-disjoint train & val.
    """
    test_df = df[df["official_split"] == "test"].copy().reset_index(drop=True)
    tv_df = df[df["official_split"] == "train_val"].copy().reset_index(drop=True)

    # Group split by Patient ID
    rng = np.random.RandomState(seed)
    unique_pids = tv_df["Patient ID"].unique()
    rng.shuffle(unique_pids)
    n_val_pids = int(len(unique_pids) * val_ratio)
    val_pids = set(unique_pids[:n_val_pids])

    val_df = tv_df[tv_df["Patient ID"].isin(val_pids)].copy().reset_index(drop=True)
    train_df = tv_df[~tv_df["Patient ID"].isin(val_pids)].copy().reset_index(drop=True)

    # Assert ZERO patient overlap across all 3 splits
    tr_p = set(train_df["Patient ID"])
    va_p = set(val_df["Patient ID"])
    te_p = set(test_df["Patient ID"])
    assert len(tr_p & va_p) == 0, "Patient leakage between Train and Val!"
    assert len(tr_p & te_p) == 0, "Patient leakage between Train and Test!"
    assert len(va_p & te_p) == 0, "Patient leakage between Val and Test!"

    return train_df, val_df, test_df
