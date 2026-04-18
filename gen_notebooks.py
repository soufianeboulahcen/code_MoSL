import json, os

BASE = "/workspaces/code_MoSL"

def nb(cells):
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"}
        },
        "cells": cells
    }

def md(src):
    return {"cell_type": "markdown", "id": os.urandom(4).hex(), "metadata": {}, "source": src}

def code(src):
    return {"cell_type": "code", "id": os.urandom(4).hex(), "metadata": {},
            "execution_count": None, "outputs": [], "source": src}

print("Helper loaded")

# ─────────────────────────────────────────────────────────────
# NOTEBOOK 1 — signllm_data_preprocessing.ipynb
# ─────────────────────────────────────────────────────────────
cells_1 = []

cells_1.append(md("""# SignLLM — Data Preprocessing Pipeline
**Paper:** [SignLLM: Sign Language Production Large Language Models](https://arxiv.org/abs/2405.10718) (Fang et al., ICCV 2025)

This notebook implements the full Prompt2Sign data pipeline (paper §3):
1. Dataset exploration & inventory
2. Pose keypoint extraction via DWPose / MediaPipe fallback
3. 2D → 3D pose lifting (skeletal model)
4. Normalization, pruning, interpolation
5. Compression to `.skels` format (151 values/frame)
6. Train/val split & metadata CSV

**Dataset:** MoSL `vedios-dataset/` — 2 216 MP4 videos across 5 categories.
"""))

cells_1.append(code("""# Cell 1 — Install dependencies
import subprocess, sys

pkgs = [
    "opencv-python-headless",
    "mediapipe",
    "onnxruntime",
    "h5py",
    "tqdm",
    "matplotlib",
    "seaborn",
    "pandas",
    "numpy",
    "scikit-learn",
]
for p in pkgs:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", p])
print("All packages ready.")
"""))

cells_1.append(code("""# Cell 2 — Imports & configuration
import os, re, json, warnings, math
import numpy as np
import pandas as pd
import cv2
import h5py
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from pathlib import Path
from sklearn.model_selection import train_test_split
warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────
BASE_DIR     = Path(os.getcwd())
DATASET_ROOT = BASE_DIR / "vedios-dataset"
OUTPUT_DIR   = BASE_DIR / "output"
POSE_DIR     = OUTPUT_DIR / "poses_raw"      # raw .npy per video
H5_PATH      = OUTPUT_DIR / "poses.h5"       # aggregated HDF5
SKELS_PATH   = OUTPUT_DIR / "mosl.skels"     # final compressed format
META_CSV     = OUTPUT_DIR / "metadata.csv"

for d in [OUTPUT_DIR, POSE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Dataset folders ────────────────────────────────────────────
CATEGORY_FOLDERS = {
    "Letters":             "mosl_videos_dataset_Letters",
    "Numbers":             "mosl_videos_dataset_Numbers",
    "Pronouns":            "mosl_videos_dataset_Pronouns",
    "Days_Months_Seasons": "mosl_videos_dataset_days_months_seasons",
    "Diverse":             "mosl_videos_dataset_Diverse",
}

# ── Pose config (paper §3.1) ───────────────────────────────────
N_BODY_KP  = 8    # upper-body keypoints (OpenPose indices 0-7)
N_HAND_KP  = 21   # per hand
N_KP_TOTAL = N_BODY_KP + N_HAND_KP * 2   # = 50
KP_DIM     = 3    # x, y, confidence (2D extraction)
MAX_FRAMES = 150  # cap per video

print(f"Base dir  : {BASE_DIR}")
print(f"Dataset   : {DATASET_ROOT}")
print(f"Keypoints : {N_KP_TOTAL} total ({N_BODY_KP} body + {N_HAND_KP}×2 hands)")
"""))

cells_1.append(md("## 1 — Dataset Exploration"))

cells_1.append(code("""# Cell 3 — Inventory all videos
records = []
for cat, folder_name in CATEGORY_FOLDERS.items():
    folder = DATASET_ROOT / folder_name
    if not folder.is_dir():
        print(f"[WARN] Missing: {folder}")
        continue
    for fname in sorted(folder.iterdir()):
        if fname.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv"):
            records.append({
                "path":     str(fname),
                "filename": fname.name,
                "category": cat,
                "label":    re.sub(r"\\s*\\([^)]*\\)$", "", fname.stem).strip(),
            })

df = pd.DataFrame(records)
df.to_csv(META_CSV, index=False)
print(f"Total videos : {len(df)}")
print(df["category"].value_counts().to_string())
"""))

cells_1.append(code("""# Cell 4 — Distribution plot
fig, axes = plt.subplots(1, 2, figsize=(14, 4))

counts = df["category"].value_counts()
axes[0].bar(counts.index, counts.values, color="steelblue", edgecolor="white")
axes[0].set_title("Videos per Category")
axes[0].set_xlabel("Category"); axes[0].set_ylabel("Count")
axes[0].tick_params(axis="x", rotation=20)

top_labels = df["label"].value_counts().head(20)
axes[1].barh(top_labels.index[::-1], top_labels.values[::-1], color="tomato")
axes[1].set_title("Top-20 Sign Labels")
axes[1].set_xlabel("Count")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "dataset_distribution.png", dpi=150)
plt.show()
print("Saved dataset_distribution.png")
"""))

cells_1.append(code("""# Cell 5 — Sample video metadata
def video_meta(path):
    cap = cv2.VideoCapture(path)
    meta = {
        "fps":    cap.get(cv2.CAP_PROP_FPS),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width":  int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return meta

sample = df.sample(min(200, len(df)), random_state=42)
metas  = [video_meta(r) for r in sample["path"]]
meta_df = pd.DataFrame(metas)
print(meta_df.describe().round(1))
"""))

cells_1.append(md("## 2 — Pose Keypoint Extraction\n\nWe use **DWPose** (ONNX) when weights are available, otherwise fall back to **MediaPipe Holistic** which provides equivalent upper-body + hand keypoints. Paper §3.1 uses OpenPose; DWPose is the recommended modern replacement."))

cells_1.append(code("""# Cell 6 — DWPose ONNX loader (optional)
import onnxruntime as ort

DWPOSE_DIR   = OUTPUT_DIR / "dwpose-weights"
DET_PATH     = DWPOSE_DIR / "yolox_l.onnx"
POSE_PATH    = DWPOSE_DIR / "dw-ll_ucoco_384.onnx"

USE_DWPOSE = False
if DET_PATH.exists() and POSE_PATH.exists():
    try:
        _det_sess  = ort.InferenceSession(str(DET_PATH),  providers=["CPUExecutionProvider"])
        _pose_sess = ort.InferenceSession(str(POSE_PATH), providers=["CPUExecutionProvider"])
        USE_DWPOSE = True
        print("DWPose ONNX loaded successfully.")
    except Exception as e:
        print(f"DWPose load failed: {e}")
else:
    print("DWPose weights not found — will use MediaPipe fallback.")
    print(f"  Download from: https://huggingface.co/yzd-v/DWPose")
    print(f"  Place in     : {DWPOSE_DIR}")
"""))

cells_1.append(code("""# Cell 7 — MediaPipe Holistic extractor (fallback)
import mediapipe as mp

_mp_holistic = mp.solutions.holistic

# OpenPose upper-body indices mapped to MediaPipe pose landmarks
# MediaPipe: 11=L_shoulder, 12=R_shoulder, 13=L_elbow, 14=R_elbow,
#            15=L_wrist, 16=R_wrist, 23=L_hip, 24=R_hip
MP_BODY_IDX = [11, 12, 13, 14, 15, 16, 23, 24]  # 8 keypoints

def _extract_mediapipe(frame_rgb):
    \"\"\"
    Returns ndarray (50, 3): [x, y, confidence] for 50 keypoints.
    Layout: 8 upper-body + 21 left hand + 21 right hand.
    Coordinates normalised to [0, 1] by MediaPipe.
    \"\"\"
    h, w = frame_rgb.shape[:2]
    with _mp_holistic.Holistic(
        static_image_mode=True,
        model_complexity=1,
        min_detection_confidence=0.3,
    ) as holistic:
        res = holistic.process(frame_rgb)

    kps = np.zeros((50, 3), dtype=np.float32)

    # Upper body (8 kp)
    if res.pose_landmarks:
        for i, idx in enumerate(MP_BODY_IDX):
            lm = res.pose_landmarks.landmark[idx]
            kps[i] = [lm.x, lm.y, lm.visibility]

    # Left hand (21 kp)
    if res.left_hand_landmarks:
        for i, lm in enumerate(res.left_hand_landmarks.landmark):
            kps[8 + i] = [lm.x, lm.y, 1.0]

    # Right hand (21 kp)
    if res.right_hand_landmarks:
        for i, lm in enumerate(res.right_hand_landmarks.landmark):
            kps[29 + i] = [lm.x, lm.y, 1.0]

    return kps


def extract_keypoints(frame_rgb):
    \"\"\"Dispatch to DWPose or MediaPipe.\"\"\"
    if USE_DWPOSE:
        # DWPose path (requires weights)
        inp = cv2.resize(frame_rgb, (288, 384)).astype(np.float32)
        inp = (inp / 255.0).transpose(2, 0, 1)[None]
        raw = _pose_sess.run(None, {_pose_sess.get_inputs()[0].name: inp})[0][0]
        h, w = frame_rgb.shape[:2]
        body  = raw[[0,1,5,6,7,8,9,10], :3]   # 8 upper-body
        lhand = raw[91:112, :3]                 # 21 left hand
        rhand = raw[112:133, :3]                # 21 right hand
        kps   = np.vstack([body, lhand, rhand]).astype(np.float32)
        kps[:, 0] /= w; kps[:, 1] /= h
        return kps
    else:
        return _extract_mediapipe(frame_rgb)

print("Extractor ready. Backend:", "DWPose" if USE_DWPOSE else "MediaPipe")
"""))

cells_1.append(code("""# Cell 8 — Per-video pose extraction
def extract_video_poses(video_path, max_frames=MAX_FRAMES):
    \"\"\"
    Uniformly samples up to max_frames from a video.
    Returns ndarray (T, 50, 3) float32.
    \"\"\"
    cap   = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0:
        cap.release()
        return None

    n      = min(total, max_frames)
    idxs   = np.linspace(0, total - 1, n, dtype=int)
    poses  = []

    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            poses.append(extract_keypoints(frame_rgb))
        else:
            poses.append(np.zeros((50, 3), dtype=np.float32))

    cap.release()
    return np.array(poses, dtype=np.float32)   # (T, 50, 3)


# ── Run extraction ─────────────────────────────────────────────
failed = []
log    = {}

for _, row in tqdm(df.iterrows(), total=len(df), desc="Extracting poses"):
    key      = f"{row['category']}_{row['filename'].replace('.mp4', '')}"
    out_path = POSE_DIR / f"{key}.npy"

    if out_path.exists():
        log[key] = {"label": row["label"], "category": row["category"]}
        continue

    poses = extract_video_poses(row["path"])
    if poses is not None:
        np.save(str(out_path), poses)
        log[key] = {
            "label":    row["label"],
            "category": row["category"],
            "frames":   len(poses),
            "npy_path": str(out_path),
        }
    else:
        failed.append(row["path"])

with open(OUTPUT_DIR / "extraction_log.json", "w", encoding="utf-8") as f:
    json.dump(log, f, ensure_ascii=False, indent=2)

print(f"Extracted : {len(log)}")
print(f"Failed    : {len(failed)}")
"""))

cells_1.append(md("## 3 — Build HDF5 Aggregate (json → h5)\n\nFollowing the paper's pipeline: all per-video `.npy` files are merged into a single HDF5 file keyed by video ID. Each dataset entry has shape `(T, 50, 3)`."))

cells_1.append(code("""# Cell 9 — Aggregate .npy → HDF5
npy_files = sorted(POSE_DIR.glob("*.npy"))
print(f"NPY files found: {len(npy_files)}")

with h5py.File(str(H5_PATH), "w") as hf:
    for npy_path in tqdm(npy_files, desc="Building H5"):
        key  = npy_path.stem
        data = np.load(str(npy_path))   # (T, 50, 3)
        # Flatten to (T, 150) — matches paper format
        hf.create_dataset(key, data=data.reshape(len(data), -1),
                          compression="gzip", compression_opts=4)

print(f"HDF5 saved: {H5_PATH}")
print(f"Keys: {len(npy_files)}")
"""))

cells_1.append(md("## 4 — 2D Normalization & 3D Lifting (h5 → txt)\n\nPaper §3.2 describes:\n1. **Normalization** — shoulder-width normalisation, root-joint centering\n2. **Pruning** — remove frames with >30% missing keypoints\n3. **Interpolation** — linear interpolation for low-confidence keypoints\n4. **3D lifting** — backpropagation-based filtering to estimate Z coordinate"))

cells_1.append(code("""# Cell 10 — Normalization utilities (paper §3.2, Formula 3)

def normalize_2d(Xx, Xy, Xw):
    \"\"\"
    Shoulder-width normalization + root-joint centering.
    Xx, Xy, Xw: (T, 50) arrays.
    Returns normalized Xx, Xy.
    \"\"\"
    # Root joint = midpoint of shoulders (kp 0 and 1)
    root_x = (Xx[:, 0:1] + Xx[:, 1:2]) / 2.0
    root_y = (Xy[:, 0:1] + Xy[:, 1:2]) / 2.0

    # Shoulder width as scale
    scale = np.sqrt((Xx[:, 0] - Xx[:, 1])**2 + (Xy[:, 0] - Xy[:, 1])**2)
    scale = np.where(scale < 1e-6, 1.0, scale)[:, None]

    Xx_n = (Xx - root_x) / scale
    Xy_n = (Xy - root_y) / scale
    return Xx_n.astype(np.float32), Xy_n.astype(np.float32)


def prune_frames(Xx, Xy, Xw, body_indices=(0,1,2,3,4,5,6,7),
                 threshold=0.3):
    \"\"\"
    Remove frames where body keypoint confidence < threshold.
    Returns mask of valid frames.
    \"\"\"
    body_conf = Xw[:, list(body_indices)]
    valid = (body_conf > threshold).mean(axis=1) >= 0.5
    return valid


def interpolate_missing(Xx, Xy, Xw, conf_thresh=0.3):
    \"\"\"
    Linear interpolation for low-confidence keypoints.
    \"\"\"
    T, K = Xx.shape
    Xx_i, Xy_i = Xx.copy(), Xy.copy()

    for k in range(K):
        low = Xw[:, k] < conf_thresh
        if not low.any():
            continue
        t_all  = np.arange(T)
        t_good = t_all[~low]
        if len(t_good) < 2:
            continue
        Xx_i[low, k] = np.interp(t_all[low], t_good, Xx[~low, k])
        Xy_i[low, k] = np.interp(t_all[low], t_good, Xy[~low, k])

    return Xx_i, Xy_i


def lift_2d_to_3d(Xx, Xy):
    \"\"\"
    Simple 3D lifting: estimate Z via bone-length constraints.
    Paper uses backpropagation-based filtering; this is a lightweight
    approximation suitable for training data generation.
    Z is estimated as the residual needed to preserve mean bone length.
    Returns Yx, Yy, Yz each (T, 50).
    \"\"\"
    T, K = Xx.shape
    Yz = np.zeros_like(Xx)

    # Bone pairs (parent → child) for upper body
    BONES = [(0,1),(0,2),(1,3),(2,4),(3,5),(4,6),(5,7),(6,7)]
    for (p, c) in BONES:
        if p >= K or c >= K:
            continue
        dx = Xx[:, c] - Xx[:, p]
        dy = Xy[:, c] - Xy[:, p]
        bone_len_2d = np.sqrt(dx**2 + dy**2)
        mean_len    = bone_len_2d.mean()
        # Z = sqrt(max(0, mean_len^2 - bone_len_2d^2))
        dz2 = np.maximum(0, mean_len**2 - bone_len_2d**2)
        Yz[:, c] = np.sqrt(dz2)

    return Xx.astype(np.float32), Xy.astype(np.float32), Yz.astype(np.float32)

print("Normalization utilities defined.")
"""))

cells_1.append(code("""# Cell 11 — Process all H5 entries → 3D txt files
TXT_DIR = OUTPUT_DIR / "poses_3d"
TXT_DIR.mkdir(exist_ok=True)

with h5py.File(str(H5_PATH), "r") as hf:
    keys = list(hf.keys())
    print(f"Processing {len(keys)} sequences...")

    for key in tqdm(keys, desc="2D→3D"):
        out_txt = TXT_DIR / f"{key}.txt"
        if out_txt.exists():
            continue

        data = np.array(hf[key])          # (T, 150)
        T    = data.shape[0]

        # Reshape to (T, 50, 3)
        data3 = data.reshape(T, 50, 3)
        Xx = data3[:, :, 0]   # (T, 50)
        Xy = data3[:, :, 1]
        Xw = data3[:, :, 2]

        # Step 1: normalize
        Xx, Xy = normalize_2d(Xx, Xy, Xw)

        # Step 2: prune bad frames
        valid = prune_frames(Xx, Xy, Xw)
        if valid.sum() < 2:
            valid = np.ones(T, dtype=bool)   # keep all if too few valid
        Xx, Xy, Xw = Xx[valid], Xy[valid], Xw[valid]

        # Step 3: interpolate missing
        Xx, Xy = interpolate_missing(Xx, Xy, Xw)

        # Step 4: 3D lifting
        Yx, Yy, Yz = lift_2d_to_3d(Xx, Xy)

        # Save as (T, 150) — x,y,z interleaved per keypoint
        result = np.stack([Yx, Yy, Yz], axis=2).reshape(-1, 150)
        np.savetxt(str(out_txt), result, fmt="%.6f")

print(f"3D txt files saved to {TXT_DIR}")
"""))

cells_1.append(md("## 5 — Compress to `.skels` Format\n\nPaper §3.3: each video becomes **one line** in the `.skels` file.\nFormat per line: `[150 values] [progress] [150 values] [progress] ...`\nwhere `progress = frame_index / total_frames`."))

cells_1.append(code("""# Cell 12 — txt → .skels (paper §3.3)
txt_files = sorted(TXT_DIR.glob("*.txt"))
print(f"TXT files: {len(txt_files)}")

skels_lines = []
skels_meta  = []   # (key, label, category, n_frames)

for txt_path in tqdm(txt_files, desc="Building .skels"):
    key = txt_path.stem
    try:
        data = np.loadtxt(str(txt_path))   # (T, 150)
    except Exception:
        continue

    if data.ndim == 1:
        data = data[None, :]
    T = len(data)
    if T == 0:
        continue

    # Build one line: for each frame append 150 values + progress
    parts = []
    for t in range(T):
        row      = data[t]                    # 150 floats
        progress = t / T                      # 0..1
        parts.append(" ".join(f"{v:.6f}" for v in row))
        parts.append(f"{progress:.6f}")

    skels_lines.append(" ".join(parts))

    # Recover label/category from log
    info = log.get(key, {})
    skels_meta.append({
        "key":      key,
        "label":    info.get("label", key),
        "category": info.get("category", "unknown"),
        "frames":   T,
    })

# Write .skels
with open(str(SKELS_PATH), "w", encoding="utf-8") as f:
    f.write("\\n".join(skels_lines))

meta_skels = pd.DataFrame(skels_meta)
meta_skels.to_csv(OUTPUT_DIR / "skels_metadata.csv", index=False)

print(f"Sequences written : {len(skels_lines)}")
print(f".skels path       : {SKELS_PATH}")
print(f"File size         : {SKELS_PATH.stat().st_size / 1e6:.1f} MB")
"""))

cells_1.append(md("## 6 — Train / Val Split"))

cells_1.append(code("""# Cell 13 — Stratified train/val split
from sklearn.model_selection import train_test_split

meta_skels = pd.read_csv(OUTPUT_DIR / "skels_metadata.csv")

# Use category as stratification label (label-level is too sparse)
train_df, val_df = train_test_split(
    meta_skels,
    test_size=0.15,
    random_state=42,
    stratify=meta_skels["category"],
)

train_df.to_csv(OUTPUT_DIR / "train_split.csv", index=False)
val_df.to_csv(OUTPUT_DIR / "val_split.csv",   index=False)

print(f"Train : {len(train_df)} sequences")
print(f"Val   : {len(val_df)} sequences")
print("\\nCategory distribution (train):")
print(train_df["category"].value_counts().to_string())
"""))

cells_1.append(md("## 7 — Visualize Extracted Poses"))

cells_1.append(code("""# Cell 14 — Visualize a pose sequence
import glob

npy_files = sorted(POSE_DIR.glob("*.npy"))
if not npy_files:
    print("No .npy files found — run extraction first.")
else:
    sample_npy = npy_files[0]
    poses = np.load(str(sample_npy))   # (T, 50, 3)
    T     = poses.shape[0]
    n_show = min(8, T)
    idxs   = np.linspace(0, T - 1, n_show, dtype=int)

    fig, axes = plt.subplots(1, n_show, figsize=(16, 3))
    for ax, i in zip(axes, idxs):
        kps = poses[i]   # (50, 3)
        ax.scatter(kps[:8,  0], 1 - kps[:8,  1], s=30, c="royalblue",  label="body")
        ax.scatter(kps[8:29, 0], 1 - kps[8:29, 1], s=15, c="green",    label="L hand")
        ax.scatter(kps[29:,  0], 1 - kps[29:,  1], s=15, c="tomato",   label="R hand")
        ax.set_xlim(-0.1, 1.1); ax.set_ylim(-0.1, 1.1)
        ax.set_title(f"t={i}", fontsize=8)
        ax.axis("off")
    axes[0].legend(fontsize=6, loc="lower left")
    plt.suptitle(sample_npy.stem[:60], fontsize=8)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "pose_sequence_sample.png", dpi=120)
    plt.show()
    print(f"Saved pose_sequence_sample.png")
"""))

cells_1.append(code("""# Cell 15 — Keypoint confidence heatmap
if npy_files:
    all_conf = []
    for p in tqdm(npy_files[:200], desc="Confidence stats"):
        d = np.load(str(p))   # (T, 50, 3)
        all_conf.append(d[:, :, 2])   # confidence channel

    conf_matrix = np.concatenate(all_conf, axis=0)   # (N_frames, 50)
    mean_conf   = conf_matrix.mean(axis=0)            # (50,)

    labels = (
        [f"B{i}" for i in range(8)] +
        [f"LH{i}" for i in range(21)] +
        [f"RH{i}" for i in range(21)]
    )

    plt.figure(figsize=(16, 3))
    plt.bar(range(50), mean_conf, color=["royalblue"]*8 + ["green"]*21 + ["tomato"]*21)
    plt.xticks(range(50), labels, rotation=90, fontsize=7)
    plt.ylabel("Mean confidence")
    plt.title("Keypoint Detection Confidence (first 200 videos)")
    plt.axhline(0.3, color="red", linestyle="--", label="prune threshold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "keypoint_confidence.png", dpi=150)
    plt.show()
"""))

cells_1.append(md("## Summary\n\n| Step | Output | Description |\n|---|---|---|\n| Extraction | `output/poses_raw/*.npy` | (T, 50, 3) per video |\n| HDF5 | `output/poses.h5` | Aggregated (T, 150) |\n| 3D lifting | `output/poses_3d/*.txt` | Normalized 3D coords |\n| Compression | `output/mosl.skels` | One line per video |\n| Splits | `train_split.csv`, `val_split.csv` | 85/15 stratified |\n\nNext: **`signllm_model_architecture.ipynb`**"))

with open(os.path.join(BASE, "signllm_data_preprocessing.ipynb"), "w") as f:
    json.dump(nb(cells_1), f, indent=1, ensure_ascii=False)
print("NB1 written")
