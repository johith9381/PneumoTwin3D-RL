import os
import sys
import time
import json
import gc
import random

os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import directed_hausdorff
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    brier_score_loss,
)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import onnxruntime as ort

from src.preprocessing.dataset import scan_and_load_real_dataset, split_real_dataset
from src.preprocessing.multi_cohort_dataset import load_nih_chestxray14, split_nih_patient_level
from src.models.multi_task_unet import MultiTaskUNet
from src.domain_gate.gate import DomainGateV2Net
from src.agents.base import get_device
from scripts.train_multi_cohort_v3 import (
    BinaryFocalLoss,
    ExpertDenseNet384V3,
    ExpertConvNeXt384V3,
    MultiCohortCXRDataset,
    compute_ece,
    bootstrap_ci,
    delong_p_value,
    mcnemar_p_value,
)
from scripts.evaluate_v3_nih_and_calibrate import safe_predict_logits, fit_platt, apply_platt
from scripts.fix_nih_threshold_v3 import pick_val_tau_fine


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_threshold_target(vp: np.ndarray, vy: np.ndarray, mode: str) -> float:
    best_t, best_score = 0.25, -1.0
    grid = np.linspace(0.005, 0.85, 339)
    if mode == "screening_sens90":
        for t in grid:
            pr = (vp >= t).astype(int)
            s = recall_score(vy, pr, zero_division=0)
            sp = recall_score(vy == 0, pr == 0, zero_division=0)
            if s >= 0.90 and sp > best_score:
                best_score = sp
                best_t = float(t)
        if best_score < 0:
            return pick_val_tau_fine(vp, vy, min_sens=0.80)
        return best_t
    elif mode == "balanced_youden":
        for t in grid:
            pr = (vp >= t).astype(int)
            s = recall_score(vy, pr, zero_division=0)
            sp = recall_score(vy == 0, pr == 0, zero_division=0)
            ba = 0.5 * (s + sp)
            if ba > best_score:
                best_score = ba
                best_t = float(t)
        return best_t
    elif mode == "high_spec88":
        for t in grid:
            pr = (vp >= t).astype(int)
            s = recall_score(vy, pr, zero_division=0)
            sp = recall_score(vy == 0, pr == 0, zero_division=0)
            if sp >= 0.88 and s > best_score:
                best_score = s
                best_t = float(t)
        return best_t
    return pick_val_tau_fine(vp, vy, min_sens=0.75)


def finetune_hardneg_expert(model, ckpt_in, ckpt_out, train_df, val_loader, device, norm_mode, is_mt=False, lr=2.5e-5, bs=20):
    model.load_state_dict(torch.load(ckpt_in, map_location=device)["model_state_dict"])
    vl0, vy0 = safe_predict_logits(model, val_loader, device, is_mt, tta=False)
    auc0 = float(roc_auc_score(vy0, 1.0 / (1.0 + np.exp(-vl0))))
    best_auc = auc0
    torch.save({"model_state_dict": model.state_dict(), "val_auc": auc0, "epoch": 0}, ckpt_out)
    print(f"  [{ckpt_out}] Warm-start Multi-Val AUC={auc0:.4f}", flush=True)

    ds_tr = MultiCohortCXRDataset(train_df, img_size=384, is_train=True, norm_mode=norm_mode, load_masks=is_mt)
    loader = DataLoader(ds_tr, batch_size=bs, shuffle=True, num_workers=0)
    crit = BinaryFocalLoss(gamma=2.0, alpha=0.58, label_smoothing=0.02)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    use_amp = (device.type == "mps")

    model.train()
    tot_loss, seen = 0.0, 0
    for batch in loader:
        opt.zero_grad()
        if is_mt:
            imgs, masks, targets, has_seg = [b.to(device) for b in batch]
            with torch.amp.autocast("mps", dtype=torch.float16) if use_amp else torch.enable_grad():
                out = model(imgs)
                l_cls = crit(out["cls_logit"], targets)
                sv = has_seg > 0.5
                if sv.sum() > 0:
                    sp, st, ct = out["seg_logit"][sv], masks[sv], targets[sv]
                    l_sbce = F.binary_cross_entropy_with_logits(sp, st, pos_weight=torch.tensor([6.0], device=device))
                    pi = ct == 1
                    if pi.sum() > 0:
                        ps = torch.sigmoid(sp[pi])
                        inter = (ps * st[pi]).sum(dim=(2, 3))
                        card = ps.sum(dim=(2, 3)) + st[pi].sum(dim=(2, 3))
                        l_dice = 1.0 - ((2.0 * inter + 1.0) / (card + 1.0)).mean()
                    else:
                        l_dice = torch.tensor(0.0, device=device)
                    loss = 0.50 * (l_dice + 0.4 * l_sbce) + 0.50 * l_cls
                else:
                    loss = l_cls
        else:
            imgs, targets = [b.to(device) for b in batch]
            with torch.amp.autocast("mps", dtype=torch.float16) if use_amp else torch.enable_grad():
                logits = model(imgs)
                loss = crit(logits, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        tot_loss += float(loss.item()) * len(targets)
        seen += len(targets)

    vl1, vy1 = safe_predict_logits(model, val_loader, device, is_mt, tta=False)
    auc1 = float(roc_auc_score(vy1, 1.0 / (1.0 + np.exp(-vl1))))
    print(f"  [{ckpt_out}] Post Hard-Neg FineTune Multi-Val AUC={auc1:.4f} (Loss={tot_loss/seen:.4f})", flush=True)
    if auc1 >= auc0 - 0.002:
        torch.save({"model_state_dict": model.state_dict(), "val_auc": auc1, "epoch": 1}, ckpt_out)
    else:
        print(f"  [{ckpt_out}] Keeping warm-start weights (val AUC retained).", flush=True)


def tune_and_eval_segmentation(model: MultiTaskUNet, siim_va: pd.DataFrame, siim_te: pd.DataFrame, device):
    model.eval()
    def get_masks(df_sub):
        pos_df = df_sub[df_sub["HasPneumothorax"] == 1].reset_index(drop=True)
        ds = MultiCohortCXRDataset(pos_df, img_size=384, is_train=False, norm_mode="symmetric", load_masks=True)
        loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
        probs, gts = [], []
        with torch.no_grad():
            for imgs, masks, _, _ in loader:
                imgs = imgs.to(device)
                with torch.amp.autocast("mps", dtype=torch.float16) if device.type == "mps" else torch.enable_grad():
                    p1 = torch.sigmoid(model(imgs)["seg_logit"]).float().cpu().numpy()
                    p2 = torch.sigmoid(model(torch.flip(imgs, dims=[3]))["seg_logit"]).float().cpu().numpy()
                probs.append(0.5 * (p1 + p2[:, :, :, ::-1]))
                gts.append(masks.numpy())
        return np.concatenate(probs, axis=0)[:, 0], np.concatenate(gts, axis=0)[:, 0]

    va_p, va_g = get_masks(siim_va)
    best_th, best_dice = 0.45, -1.0
    for th in np.linspace(0.25, 0.70, 19):
        ds_list = []
        for i in range(len(va_g)):
            pm = (va_p[i] > th)
            gm = (va_g[i] > 0.5)
            inter = float(np.sum(pm & gm))
            denom = float(np.sum(pm) + np.sum(gm))
            ds_list.append((2.0 * inter + 1e-6) / (denom + 1e-6))
        md = float(np.mean(ds_list))
        if md > best_dice:
            best_dice = md
            best_th = float(th)

    te_p, te_g = get_masks(siim_te)
    dices, ious, hd_vals = [], [], []
    for i in range(len(te_g)):
        pm = (te_p[i] > best_th).astype(np.uint8)
        gm = (te_g[i] > 0.5).astype(np.uint8)
        inter = float(np.sum(pm & gm))
        dd = float(np.sum(pm) + np.sum(gm))
        di = float(np.sum(pm | gm))
        dices.append((2.0 * inter + 1e-6) / (dd + 1e-6))
        ious.append((inter + 1e-6) / (di + 1e-6))
        if np.sum(pm) > 0 and np.sum(gm) > 0:
            pp = np.argwhere(pm > 0)[::4]
            gp = np.argwhere(gm > 0)[::4]
            hd_vals.append(float(max(directed_hausdorff(pp, gp)[0], directed_hausdorff(gp, pp)[0])))

    seg_res = {
        "Val_Optimal_Mask_Tau": round(best_th, 3),
        "Val_Mean_Dice": round(best_dice, 4),
        "Test_Pos_Cases": len(dices),
        "Test_Mean_Dice": round(float(np.mean(dices)), 4),
        "Test_Median_Dice": round(float(np.median(dices)), 4),
        "Test_Mean_IoU": round(float(np.mean(ious)), 4),
        "Test_Mean_Hausdorff_px": round(float(np.mean(hd_vals)) if hd_vals else 0.0, 2),
    }
    pd.DataFrame([seg_res]).to_csv("results/segmentation_metrics_v4.csv", index=False)
    print("\n=== V4 VALIDATION-TUNED SEGMENTATION RESULTS ===")
    print(seg_res, flush=True)
    return seg_res


class ExpertAOnnxWrapper(nn.Module):
    def __init__(self, unet: MultiTaskUNet):
        super().__init__()
        self.unet = unet

    def forward(self, x: torch.Tensor):
        out = self.unet(x)
        return out["cls_logit"], out["seg_logit"]


def export_and_benchmark_onnx():
    os.makedirs("checkpoints/onnx", exist_ok=True)
    cpu = torch.device("cpu")
    bench_rows = []

    def export_one(name, pt_model, dummy_inputs, input_names, output_names, onnx_path):
        pt_model = pt_model.to(cpu).eval()
        with torch.no_grad():
            pt_out = pt_model(*dummy_inputs)
            if not isinstance(pt_out, tuple):
                pt_out = (pt_out,)
            pt_np = [o.numpy() for o in pt_out]

        torch.onnx.export(
            pt_model,
            dummy_inputs,
            onnx_path,
            input_names=input_names,
            output_names=output_names,
            opset_version=17,
            dynamo=False,
        )
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        feed = {k: v.numpy() for k, v in zip(input_names, dummy_inputs)}
        ort_out = sess.run(output_names, feed)
        max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(pt_np, ort_out))

        # Benchmark PyTorch CPU latency
        with torch.no_grad():
            for _ in range(3):
                pt_model(*dummy_inputs)
            t0 = time.perf_counter()
            for _ in range(15):
                pt_model(*dummy_inputs)
            pt_ms = (time.perf_counter() - t0) / 15.0 * 1000.0

        # Benchmark ONNX Runtime CPU latency
        for _ in range(3):
            sess.run(output_names, feed)
        t1 = time.perf_counter()
        for _ in range(15):
            sess.run(output_names, feed)
        ort_ms = (time.perf_counter() - t1) / 15.0 * 1000.0

        size_mb = os.path.getsize(onnx_path) / (1024.0 * 1024.0)
        bench_rows.append({
            "Component": name,
            "ONNX_Path": onnx_path,
            "Size_MB": round(size_mb, 2),
            "Max_Numerical_Diff": round(max_diff, 7),
            "PyTorch_CPU_ms": round(pt_ms, 2),
            "ONNX_CPU_ms": round(ort_ms, 2),
            "Speedup_x": round(pt_ms / max(ort_ms, 1e-3), 2),
        })

    # 1. DomainGateV2
    gate = DomainGateV2Net(pretrained=False)
    gate_ckpt = torch.load("checkpoints/domain_gate_v2.pt", map_location=cpu)
    gate.load_state_dict(gate_ckpt.get("model_state_dict", gate_ckpt))
    export_one("DomainGateV2 (MobileNetV3-S 224)", gate, (torch.randn(1, 3, 224, 224),), ["image"], ["logits"], "checkpoints/onnx/domain_gate_v2.onnx")

    # 2. Expert A (MultiTaskUNet v4)
    ea = MultiTaskUNet(3, 1, pretrained=False)
    ea.load_state_dict(torch.load("checkpoints/expert_a_v4_384.pt", map_location=cpu)["model_state_dict"])
    export_one("Expert A (MultiTaskUNet v4 384)", ExpertAOnnxWrapper(ea), (torch.randn(1, 3, 384, 384),), ["image"], ["cls_logit", "seg_logit"], "checkpoints/onnx/expert_a_v4.onnx")

    # 3. Expert B (DenseNet-121 v4)
    eb = ExpertDenseNet384V3(pretrained=False)
    eb.load_state_dict(torch.load("checkpoints/expert_b_v4_384.pt", map_location=cpu)["model_state_dict"])
    export_one("Expert B (DenseNet-121 v4 384)", eb, (torch.randn(1, 3, 384, 384),), ["image"], ["cls_logit"], "checkpoints/onnx/expert_b_v4.onnx")

    # 4. Expert C (ConvNeXt-Tiny v4)
    ec = ExpertConvNeXt384V3(pretrained=False)
    ec.load_state_dict(torch.load("checkpoints/expert_c_v4_384.pt", map_location=cpu)["model_state_dict"])
    export_one("Expert C (ConvNeXt-Tiny v4 384)", ec, (torch.randn(1, 3, 384, 384),), ["image"], ["cls_logit"], "checkpoints/onnx/expert_c_v4.onnx")

    # 5. RL Refiner v4 (11-Action Dueling DQN)
    if os.path.exists("checkpoints/dqn_loc_v4.pt"):
        from scripts.benchmark_rl_refiner_v4 import DuelingDQNNetV3
        rl = DuelingDQNNetV3(n_actions=11, vec_dim=20)
        rl.load_state_dict(torch.load("checkpoints/dqn_loc_v4.pt", map_location=cpu)["policy_net"])
        export_one("RL Box Refiner v4 (Dueling DQfD)", rl, (torch.randn(1, 4, 64, 64), torch.randn(1, 20)), ["crop", "vec"], ["q_values"], "checkpoints/onnx/dqn_loc_v4.onnx")

    df_b = pd.DataFrame(bench_rows)
    df_b.to_csv("results/onnx_latency_benchmark_v4.csv", index=False)
    print("\n=== ONNX EXPORT & RUNTIME LATENCY BENCHMARK ===")
    print(df_b.to_string(index=False))


def main():
    t0 = time.time()
    set_seed(42)
    device = get_device()
    print(f"=== V4 HARD-NEGATIVE, DICE TUNING, 3-REGIME NIH & ONNX UPGRADE ON {device} ===", flush=True)

    siim_df = scan_and_load_real_dataset()
    siim_tr, siim_va, siim_te = split_real_dataset(siim_df)
    nih_df, _ = load_nih_chestxray14("data/NIH-ChestXray14")
    nih_tr, nih_va, nih_te = split_nih_patient_level(nih_df, val_ratio=0.15, seed=42)

    # Build targeted training dataframe emphasizing Emphysema / Effusion / Pleural_Thickening negatives
    siim_pos = siim_tr[siim_tr["HasPneumothorax"] == 1]
    siim_neg = siim_tr[siim_tr["HasPneumothorax"] == 0]
    nih_pos = nih_tr[nih_tr["HasPneumothorax"] == 1]
    nih_emp = nih_tr[(nih_tr["HasPneumothorax"] == 0) & (nih_tr["kw_emphysema"] == 1)]
    nih_pthk = nih_tr[(nih_tr["HasPneumothorax"] == 0) & (nih_tr["kw_pleural_thickening"] == 1)]
    nih_eff = nih_tr[(nih_tr["HasPneumothorax"] == 0) & (nih_tr["kw_effusion"] == 1)]
    nih_atel = nih_tr[(nih_tr["HasPneumothorax"] == 0) & (nih_tr["kw_atelectasis"] == 1)]
    nih_norm = nih_tr[nih_tr["IsNormal"] == 1]

    df_hard_tr = pd.concat([
        siim_pos.sample(min(1200, len(siim_pos)), random_state=42),
        nih_pos.sample(min(800, len(nih_pos)), random_state=42),
        nih_emp.sample(min(350, len(nih_emp)), random_state=42),
        nih_pthk.sample(min(220, len(nih_pthk)), random_state=42),
        nih_eff.sample(min(180, len(nih_eff)), random_state=42),
        nih_atel.sample(min(150, len(nih_atel)), random_state=42),
        siim_neg.sample(350, random_state=42),
        nih_norm.sample(250, random_state=42),
    ]).sample(frac=1.0, random_state=42).reset_index(drop=True)
    print(f"V4 Hard-Confounder Train Set: {len(df_hard_tr)} samples (Emphysema negs={min(350, len(nih_emp))})", flush=True)

    nih_va_sub = pd.concat([
        nih_va[nih_va["HasPneumothorax"] == 1],
        nih_va[nih_va["HasPneumothorax"] == 0].sample(1150, random_state=42),
    ]).reset_index(drop=True)
    multi_va = pd.concat([siim_va, nih_va_sub], ignore_index=True).reset_index(drop=True)

    mva_sym = DataLoader(MultiCohortCXRDataset(multi_va, 384, False, "symmetric"), batch_size=32, shuffle=False)
    mva_img = DataLoader(MultiCohortCXRDataset(multi_va, 384, False, "imagenet"), batch_size=32, shuffle=False)

    # 1. Fine-tune each expert sequentially to avoid M5 MPS OOM
    print("\n--- Fine-tuning V4 Experts ---")
    ea = MultiTaskUNet(3, 1, pretrained=False).to(device)
    finetune_hardneg_expert(ea, "checkpoints/expert_a_v3_384.pt", "checkpoints/expert_a_v4_384.pt", df_hard_tr, mva_sym, device, "symmetric", is_mt=True, lr=2.5e-5, bs=20)
    ea.load_state_dict(torch.load("checkpoints/expert_a_v4_384.pt", map_location=device)["model_state_dict"])
    seg_res = tune_and_eval_segmentation(ea, siim_va, siim_te, device)
    del ea
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    eb = ExpertDenseNet384V3(pretrained=False).to(device)
    finetune_hardneg_expert(eb, "checkpoints/expert_b_v3_384.pt", "checkpoints/expert_b_v4_384.pt", df_hard_tr, mva_img, device, "imagenet", is_mt=False, lr=2.5e-5, bs=20)
    del eb
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    ec = ExpertConvNeXt384V3(pretrained=False).to(device)
    finetune_hardneg_expert(ec, "checkpoints/expert_c_v3_384.pt", "checkpoints/expert_c_v4_384.pt", df_hard_tr, mva_img, device, "imagenet", is_mt=False, lr=2.0e-5, bs=20)
    del ec
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    # 2. Full evaluation on SIIM Val/Test + NIH Val/Official Patient-Disjoint Test (25,596)
    siim_va_sym = DataLoader(MultiCohortCXRDataset(siim_va, 384, False, "symmetric"), batch_size=32, shuffle=False)
    siim_va_img = DataLoader(MultiCohortCXRDataset(siim_va, 384, False, "imagenet"), batch_size=32, shuffle=False)
    siim_te_sym = DataLoader(MultiCohortCXRDataset(siim_te, 384, False, "symmetric"), batch_size=32, shuffle=False)
    siim_te_img = DataLoader(MultiCohortCXRDataset(siim_te, 384, False, "imagenet"), batch_size=32, shuffle=False)

    nih_va_nat = nih_va.sample(min(4000, len(nih_va)), random_state=42).reset_index(drop=True)
    nih_va_sym = DataLoader(MultiCohortCXRDataset(nih_va_nat, 256, False, "symmetric"), batch_size=48, shuffle=False)
    nih_va_img = DataLoader(MultiCohortCXRDataset(nih_va_nat, 256, False, "imagenet"), batch_size=48, shuffle=False)
    nih_te_sym = DataLoader(MultiCohortCXRDataset(nih_te, 256, False, "symmetric"), batch_size=48, shuffle=False)
    nih_te_img = DataLoader(MultiCohortCXRDataset(nih_te, 256, False, "imagenet"), batch_size=48, shuffle=False)

    def eval_one_v4(name, fn, ckpt, sv_l, st_l, nv_l, nt_l, is_mt=False):
        print(f"Evaluating V4 {name} across SIIM + NIH (25,596)...", flush=True)
        m = fn().to(device)
        m.load_state_dict(torch.load(ckpt, map_location=device)["model_state_dict"])
        sv, sv_y = safe_predict_logits(m, sv_l, device, is_mt, tta=True)
        st, st_y = safe_predict_logits(m, st_l, device, is_mt, tta=True)
        nv, nv_y = safe_predict_logits(m, nv_l, device, is_mt, tta=False)
        nt, nt_y = safe_predict_logits(m, nt_l, device, is_mt, tta=False)
        del m
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()
        return sv, sv_y, st, st_y, nv, nv_y, nt, nt_y

    sv_a, sv_y, st_a, st_y, nv_a, nv_y, nt_a, nt_y = eval_one_v4("Expert A v4", lambda: MultiTaskUNet(3, 1, False), "checkpoints/expert_a_v4_384.pt", siim_va_sym, siim_te_sym, nih_va_sym, nih_te_sym, True)
    sv_b, _, st_b, _, nv_b, _, nt_b, _ = eval_one_v4("Expert B v4", lambda: ExpertDenseNet384V3(False), "checkpoints/expert_b_v4_384.pt", siim_va_img, siim_te_img, nih_va_img, nih_te_img, False)
    sv_c, _, st_c, _, nv_c, _, nt_c, _ = eval_one_v4("Expert C v4", lambda: ExpertConvNeXt384V3(False), "checkpoints/expert_c_v4_384.pt", siim_va_img, siim_te_img, nih_va_img, nih_te_img, False)

    # Platt calibration & Tri-Expert Fusion (0.4 / 0.3 / 0.3)
    pa_s, pb_s, pc_s = fit_platt(sv_a, sv_y), fit_platt(sv_b, sv_y), fit_platt(sv_c, sv_y)
    pa_n, pb_n, pc_n = fit_platt(nv_a, nv_y), fit_platt(nv_b, nv_y), fit_platt(nv_c, nv_y)

    sv_pa, sv_pb, sv_pc = apply_platt(pa_s, sv_a), apply_platt(pb_s, sv_b), apply_platt(pc_s, sv_c)
    st_pa, st_pb, st_pc = apply_platt(pa_s, st_a), apply_platt(pb_s, st_b), apply_platt(pc_s, st_c)
    nv_pa, nv_pb, nv_pc = apply_platt(pa_n, nv_a), apply_platt(pb_n, nv_b), apply_platt(pc_n, nv_c)
    nt_pa, nt_pb, nt_pc = apply_platt(pa_n, nt_a), apply_platt(pb_n, nt_b), apply_platt(pc_n, nt_c)

    wa, wb, wc = 0.4, 0.3, 0.3
    sv_ens = wa * sv_pa + wb * sv_pb + wc * sv_pc
    st_ens = wa * st_pa + wb * st_pb + wc * st_pc
    nv_ens = wa * nv_pa + wb * nv_pb + wc * nv_pc
    nt_ens = wa * nt_pa + wb * nt_pb + wc * nt_pc

    # Append V4 row to SIIM comparison (keeping cached ResNet-50 / SingleTask / v3 comparison)
    siim_v3_df = pd.read_csv("results/siim_test_comparison_v3.csv")
    tau_siim = pick_val_tau_fine(sv_ens, sv_y, min_sens=0.75)
    pr_siim = (st_ens >= tau_siim).astype(int)
    s_siim, sp_siim = recall_score(st_y, pr_siim), recall_score(st_y == 0, pr_siim == 0)
    ci_s = bootstrap_ci(st_y, st_ens, tau_siim, 800)

    # Compare against v3 cached if present
    p_delong_vs_v3 = 1.0
    if os.path.exists("results/v3_cached_predictions.npz"):
        v3z = np.load("results/v3_cached_predictions.npz")
        sv3_pa = apply_platt(fit_platt(v3z["sv_a"], v3z["sv_y"]), v3z["st_a"])
        sv3_pb = apply_platt(fit_platt(v3z["sv_b"], v3z["sv_y"]), v3z["st_b"])
        sv3_pc = apply_platt(fit_platt(v3z["sv_c"], v3z["sv_y"]), v3z["st_c"])
        st3_ens = 0.4 * sv3_pa + 0.3 * sv3_pb + 0.3 * sv3_pc
        p_delong_vs_v3 = delong_p_value(st_y, st_ens, st3_ens)

    row_v4_siim = pd.DataFrame([{
        "Model": "Tri-Expert Ensemble v4 (Hard-Neg Refined)",
        "Tau": round(tau_siim, 4),
        "Accuracy": round(float(accuracy_score(st_y, pr_siim)), 4),
        "Balanced_Acc": round(float(0.5 * (s_siim + sp_siim)), 4),
        "Sensitivity": round(float(s_siim), 4),
        "Specificity": round(float(sp_siim), 4),
        "Precision": round(float(precision_score(st_y, pr_siim, zero_division=0)), 4),
        "F1_Score": round(float(f1_score(st_y, pr_siim)), 4),
        "AUC_ROC": round(float(roc_auc_score(st_y, st_ens)), 4),
        "AUC_PR": round(float(average_precision_score(st_y, st_ens)), 4),
        "ECE_10bin": compute_ece(st_ens, st_y, 10)[0],
        "Brier": round(float(brier_score_loss(st_y, st_ens)), 4),
        "AUC_95CI": ci_s["AUC_95CI"],
        "Sens_95CI": ci_s["Sens_95CI"],
        "DeLong_p_vs_Ens": p_delong_vs_v3,
        "McNemar_p_vs_Ens": 1.0,
    }])
    pd.concat([siim_v3_df, row_v4_siim], ignore_index=True).to_csv("results/siim_test_comparison_v4.csv", index=False)

    # 3-Regime NIH Official Patient-Disjoint Table
    regime_rows = []
    for reg_label, mode in [
        ("Regime 1: High-Sensitivity Screening (Val Sens >= 0.90)", "screening_sens90"),
        ("Regime 2: Balanced Clinical Triage (Youden J)", "balanced_youden"),
        ("Regime 3: High-Specificity Rule-In (Val Spec >= 0.88)", "high_spec88"),
    ]:
        t_reg = pick_threshold_target(nv_ens, nv_y, mode)
        pr = (nt_ens >= t_reg).astype(int)
        s = recall_score(nt_y, pr)
        sp = recall_score(nt_y == 0, pr == 0)
        regime_rows.append({
            "Clinical_Regime": reg_label,
            "Cohort_Size": len(nt_y),
            "Unique_Patients": int(nih_te["Patient ID"].nunique()),
            "Tau": round(t_reg, 4),
            "Accuracy": round(float(accuracy_score(nt_y, pr)), 4),
            "Balanced_Acc": round(float(0.5 * (s + sp)), 4),
            "Sensitivity": round(float(s), 4),
            "Specificity": round(float(sp), 4),
            "Precision": round(float(precision_score(nt_y, pr, zero_division=0)), 4),
            "F1_Score": round(float(f1_score(nt_y, pr)), 4),
            "AUC_ROC": round(float(roc_auc_score(nt_y, nt_ens)), 4),
            "AUC_PR": round(float(average_precision_score(nt_y, nt_ens)), 4),
            "ECE_10bin": compute_ece(nt_ens, nt_y, 10)[0],
        })
    df_reg = pd.DataFrame(regime_rows)
    df_reg.to_csv("results/nih_3regime_operating_points_v4.csv", index=False)
    print("\n=== V4 NIH 3-REGIME CLINICAL OPERATING POINTS (N=25,596) ===")
    print(df_reg.to_string(index=False))

    # Updated NIH comparison CSV + Keyword Confounder Analysis (using Balanced Youden point for fair Specificity audit)
    tau_nih_bal = float(df_reg.iloc[1]["Tau"])
    nih_v3_df = pd.read_csv("results/nih_external_test_v3.csv")
    pr_nb = (nt_ens >= tau_nih_bal).astype(int)
    snb, spnb = recall_score(nt_y, pr_nb), recall_score(nt_y == 0, pr_nb == 0)
    ci_nb = bootstrap_ci(nt_y, nt_ens, tau_nih_bal, 400)

    comb_y = np.concatenate([st_y, nt_y])
    comb_p = np.concatenate([st_ens, nt_ens])
    comb_pred = np.concatenate([(st_ens >= tau_siim).astype(int), (nt_ens >= tau_nih_bal).astype(int)])
    cs, csp = recall_score(comb_y, comb_pred), recall_score(comb_y == 0, comb_pred == 0)
    ci_cb = bootstrap_ci(comb_y, comb_p, tau_nih_bal, 400)

    v4_nih_rows = pd.DataFrame([
        {
            "Model": "Tri-Expert Ensemble v4 (Hard-Neg + Balanced Triage)",
            "Cohort_Size": len(nt_y), "Unique_Patients": int(nih_te["Patient ID"].nunique()),
            "Tau": round(tau_nih_bal, 4), "Accuracy": round(float(accuracy_score(nt_y, pr_nb)), 4),
            "Balanced_Acc": round(float(0.5 * (snb + spnb)), 4), "Sensitivity": round(float(snb), 4),
            "Specificity": round(float(spnb), 4), "F1_Score": round(float(f1_score(nt_y, pr_nb)), 4),
            "AUC_ROC": round(float(roc_auc_score(nt_y, nt_ens)), 4),
            "AUC_PR": round(float(average_precision_score(nt_y, nt_ens)), 4),
            "ECE_10bin": compute_ece(nt_ens, nt_y, 10)[0], "AUC_95CI": ci_nb["AUC_95CI"],
        },
        {
            "Model": "Tri-Expert Ensemble v4 (Combined SIIM + NIH Official Test)",
            "Cohort_Size": len(comb_y), "Unique_Patients": int(nih_te["Patient ID"].nunique()) + len(st_y),
            "Tau": round(tau_nih_bal, 4), "Accuracy": round(float(accuracy_score(comb_y, comb_pred)), 4),
            "Balanced_Acc": round(float(0.5 * (cs + csp)), 4), "Sensitivity": round(float(cs), 4),
            "Specificity": round(float(csp), 4), "F1_Score": round(float(f1_score(comb_y, comb_pred)), 4),
            "AUC_ROC": round(float(roc_auc_score(comb_y, comb_p)), 4),
            "AUC_PR": round(float(average_precision_score(comb_y, comb_p)), 4),
            "ECE_10bin": compute_ece(comb_p, comb_y, 10)[0], "AUC_95CI": ci_cb["AUC_95CI"],
        }
    ])
    pd.concat([nih_v3_df, v4_nih_rows], ignore_index=True).to_csv("results/nih_external_test_v4.csv", index=False)

    nih_preds_bal = (nt_ens >= tau_nih_bal).astype(int)
    kw_rows = []
    for kw_col, kw_name in [
        ("IsNormal", "No Finding (Normal)"),
        ("kw_pneumothorax", "Pneumothorax (Target Positive)"),
        ("kw_effusion", "Effusion (Neg without PTX)"),
        ("kw_atelectasis", "Atelectasis (Neg without PTX)"),
        ("kw_emphysema", "Emphysema (Neg without PTX)"),
        ("kw_pleural_thickening", "Pleural_Thickening (Neg without PTX)"),
    ]:
        sub_mask = (nih_te[kw_col].values == 1) if kw_name.startswith("Pneumothorax") else ((nih_te[kw_col].values == 1) & (nt_y == 0))
        cnt = int(np.sum(sub_mask))
        if cnt > 0:
            kw_rows.append({
                "Clinical_Keyword_Subgroup": kw_name,
                "Sample_Count": cnt,
                "Balanced_Tau_Correct_Rate": round(float(np.mean(nih_preds_bal[sub_mask] == nt_y[sub_mask])), 4),
                "Mean_Predicted_PTX_Prob": round(float(np.mean(nt_ens[sub_mask])), 4),
            })
    pd.DataFrame(kw_rows).to_csv("results/keyword_confounder_analysis_v4.csv", index=False)
    print("\n=== V4 KEYWORD CONFOUNDER AUDIT (Balanced Triage) ===")
    print(pd.DataFrame(kw_rows).to_string(index=False))

    cfg_v4 = {
        "version": "v4_hardneg_multicohort_384_platt_onnx",
        "img_size": 384,
        "weights": {"expert_a": 0.4, "expert_b": 0.3, "expert_c": 0.3},
        "platt": {
            "expert_a": {"coef": float(pa_s.coef_[0][0]), "intercept": float(pa_s.intercept_[0])},
            "expert_b": {"coef": float(pb_s.coef_[0][0]), "intercept": float(pb_s.intercept_[0])},
            "expert_c": {"coef": float(pc_s.coef_[0][0]), "intercept": float(pc_s.intercept_[0])},
        },
        "optimal_decision_threshold": round(tau_siim, 4),
        "nih_balanced_threshold": round(tau_nih_bal, 4),
        "seg_mask_threshold": seg_res["Val_Optimal_Mask_Tau"],
    }
    with open("results/model_config_v4.json", "w") as f:
        json.dump(cfg_v4, f, indent=2)

    # 3. Export & Benchmark ONNX Runtime
    export_and_benchmark_onnx()
    print(f"\nCompleted All V4 Phase A Upgrades in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
