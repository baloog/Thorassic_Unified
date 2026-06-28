r"""
unified/scripts/establish_project_a_baseline.py

Establish the official baseline metrics for Project A (4-class COVID classifier).
Evaluation-only — no training, no weight updates.

Produces:
  unified/outputs/project_a/predictions/val_predictions.csv
  unified/outputs/project_a/metrics/confusion_matrix.csv
  unified/outputs/project_a/metrics/classification_report.json
  unified/outputs/project_a/metrics/baseline_summary.json

Critical gotchas replicated:
  #6  Non-ImageNet normalization: mean=0.5, std=0.5
  #11 Sorted glob before train_test_split for reproducible val split
      (original build_samples() is unsorted — we fix it here)
  Mask applied BEFORE normalize: img_masked = img * mask
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from glob import glob

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from torchvision import models
import torchvision.transforms as T

# ---------------------------------------------------------------------------
# Ensure ROOT is on sys.path so unified.config imports work
# ---------------------------------------------------------------------------
_HERE  = Path(__file__).resolve()
_ROOT  = _HERE.parents[2]   # .../0/
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from unified.config import master_config as MC


# ===========================================================================
# Config pulled exclusively from master_config — no hardcoded values below
# ===========================================================================
CKPT_PATH    = MC.CKPT_A
DATA_ROOT    = MC.DATASET_A_ROOT
CLASS_NAMES  = MC.PROJECT_A_CLASSES          # ["COVID","Normal","Lung_Opacity","Viral Pneumonia"]
NUM_CLASSES  = MC.TRAIN_CONFIG_A["num_classes"]
IMG_SIZE     = MC.TRAIN_CONFIG_A["image_size"]
NORM_MEAN    = MC.TRAIN_CONFIG_A["norm_mean"]
NORM_STD     = MC.TRAIN_CONFIG_A["norm_std"]
VAL_RATIO    = MC.TRAIN_CONFIG_A["val_ratio"]
SEED         = MC.TRAIN_CONFIG_A["seed"]

OUT_DIR      = MC.OUT_A
PRED_DIR     = MC.OUT_A_PREDS
METRICS_DIR  = MC.OUT_A_METRICS


# ===========================================================================
# 1. Build sample list — SORTED (Gotcha #11 fix)
# ===========================================================================

def build_samples_sorted():
    """
    Replicates Chest_X-Ray/src/dataset.py build_samples() but SORTS the
    image_files list before appending, making the split reproducible.

    Original code uses unsorted glob() — this is the documented bug (Gotcha #11).
    """
    samples = []   # (img_path_str, mask_path_str, label_int)
    missing_masks = []

    class_to_label = {name: idx for idx, name in enumerate(CLASS_NAMES)}

    for cls in CLASS_NAMES:
        cls_dir  = DATA_ROOT / cls
        img_dir  = cls_dir / "images"
        mask_dir = cls_dir / "masks"

        raw_files = (
            glob(str(img_dir / "*.png"))
            + glob(str(img_dir / "*.jpg"))
            + glob(str(img_dir / "*.jpeg"))
        )
        # SORT — key fix vs. original
        raw_files = sorted(raw_files)

        label = class_to_label[cls]
        for img_path_str in raw_files:
            filename  = Path(img_path_str).name
            mask_path = mask_dir / filename
            if not mask_path.exists():
                missing_masks.append(img_path_str)
                continue
            samples.append((img_path_str, str(mask_path), label))

    return samples, missing_masks


# ===========================================================================
# 2. Model — same architecture as src/model.py get_model()
# ===========================================================================

def build_model(num_classes: int = 4) -> nn.Module:
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


# ===========================================================================
# 3. Transforms — eval only (no augmentation)
# ===========================================================================

def make_eval_transforms():
    """
    Eval transform: Resize -> ToTensor, then we apply the mask, then Normalize.
    Normalize is applied AFTER masking (as in dataset.py __getitem__).
    """
    to_tensor = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
    ])
    normalize = T.Normalize(mean=NORM_MEAN, std=NORM_STD)
    return to_tensor, normalize


# ===========================================================================
# 4. Inference loop
# ===========================================================================

def run_inference(val_samples, device):
    """
    For each (img_path, mask_path, label) in val_samples:
      1. Load image as RGB, mask as grayscale
      2. Resize + ToTensor (no augmentation)
      3. Binarize mask at 0.5
      4. img_masked = img * mask
      5. Normalize img_masked (0.5/0.5)
      6. Forward pass → softmax probabilities
    Returns list of dicts ready for DataFrame.
    """
    to_tensor, normalize = make_eval_transforms()

    model = build_model(NUM_CLASSES)
    state = torch.load(CKPT_PATH, map_location=device)
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()

    idx_to_name = {i: n for i, n in enumerate(CLASS_NAMES)}
    records = []

    softmax = nn.Softmax(dim=1)

    print(f"Running inference on {len(val_samples)} val images...")
    with torch.no_grad():
        for i, (img_path_str, mask_path_str, true_idx) in enumerate(val_samples):
            if (i + 1) % 500 == 0:
                print(f"  {i+1}/{len(val_samples)}")

            img  = Image.open(img_path_str).convert("RGB")
            mask = Image.open(mask_path_str).convert("L")

            img_t  = to_tensor(img)       # [3,H,W]
            mask_t = to_tensor(mask)      # [1,H,W]
            mask_t = (mask_t > 0.5).float()

            img_masked = img_t * mask_t   # broadcast mask over 3 channels
            img_norm   = normalize(img_masked)

            inp = img_norm.unsqueeze(0).to(device)   # [1,3,H,W]
            logits = model(inp)
            probs  = softmax(logits).cpu().squeeze(0).numpy()  # [4]

            pred_idx = int(probs.argmax())
            records.append({
                "image_path":          img_path_str,
                "true_class_idx":      true_idx,
                "true_class_name":     idx_to_name[true_idx],
                "pred_class_idx":      pred_idx,
                "pred_class_name":     idx_to_name[pred_idx],
                "p_COVID":             float(probs[0]),
                "p_Normal":            float(probs[1]),
                "p_Lung_Opacity":      float(probs[2]),
                "p_Viral_Pneumonia":   float(probs[3]),
            })

    return records


# ===========================================================================
# 5. Main
# ===========================================================================

def main():
    # --- Preflight checks ---
    if not CKPT_PATH.exists():
        print(f"ERROR: checkpoint not found: {CKPT_PATH}")
        sys.exit(1)
    if not DATA_ROOT.exists():
        print(f"ERROR: data root not found: {DATA_ROOT}")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Checkpoint: {CKPT_PATH}")
    print(f"Data root: {DATA_ROOT}")

    # --- Create output dirs ---
    MC.ensure_output_dirs()

    # --- Build sample list ---
    print("\nBuilding sorted sample list...")
    all_samples, missing_masks = build_samples_sorted()

    if missing_masks:
        print(f"WARNING: {len(missing_masks)} images skipped (missing mask):")
        for p in missing_masks[:10]:
            print(f"  {p}")
        if len(missing_masks) > 10:
            print(f"  ... ({len(missing_masks) - 10} more)")
    else:
        print("All masks found — no skipped images.")

    print(f"Total matched image+mask pairs: {len(all_samples)}")

    # --- Val split (exact same logic as dataset.py create_dataloaders) ---
    labels = [s[2] for s in all_samples]
    _, val_samples = train_test_split(
        all_samples,
        test_size=VAL_RATIO,
        random_state=SEED,
        stratify=labels,
    )

    # Per-class val counts
    from collections import Counter
    val_label_counts = Counter(s[2] for s in val_samples)
    print(f"\nVal split: {len(val_samples)} images (expected ~4,233)")
    print("Per-class val counts:")
    for idx, name in enumerate(CLASS_NAMES):
        print(f"  [{idx}] {name}: {val_label_counts[idx]}")

    # --- Inference ---
    print()
    records = run_inference(val_samples, device)

    # --- Build DataFrame ---
    df = pd.DataFrame(records)
    y_true = df["true_class_idx"].values
    y_pred = df["pred_class_idx"].values

    # --- Metrics ---
    acc = float((y_true == y_pred).mean())
    report_dict = classification_report(
        y_true, y_pred,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))

    # --- Print summary ---
    print("\n" + "=" * 60)
    print("PROJECT A — VALIDATION RESULTS")
    print("=" * 60)
    print(f"\nOverall accuracy: {acc:.4f} ({acc*100:.2f}%)")
    print(f"\nPer-class precision / recall / F1:")
    print(f"  {'Class':<20} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    print(f"  {'-'*60}")
    for cls in CLASS_NAMES:
        r = report_dict[cls]
        print(f"  {cls:<20} {r['precision']:>10.4f} {r['recall']:>10.4f} {r['f1-score']:>10.4f} {int(r['support']):>10}")
    print(f"  {'-'*60}")
    ma = report_dict["macro avg"]
    wa = report_dict["weighted avg"]
    print(f"  {'macro avg':<20} {ma['precision']:>10.4f} {ma['recall']:>10.4f} {ma['f1-score']:>10.4f}")
    print(f"  {'weighted avg':<20} {wa['precision']:>10.4f} {wa['recall']:>10.4f} {wa['f1-score']:>10.4f}")

    print(f"\n4×4 Confusion Matrix (rows=true, cols=pred):")
    header = f"  {'':>20}" + "".join(f"  {n[:8]:>10}" for n in CLASS_NAMES)
    print(header)
    for i, cls in enumerate(CLASS_NAMES):
        row_str = f"  {cls:<20}" + "".join(f"  {cm[i,j]:>10}" for j in range(NUM_CLASSES))
        print(row_str)

    # --- Write predictions CSV ---
    pred_csv = PRED_DIR / "val_predictions.csv"
    df.to_csv(pred_csv, index=False)
    print(f"\nWritten: {pred_csv}")

    # --- Write confusion matrix CSV ---
    cm_df = pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES)
    cm_csv = METRICS_DIR / "confusion_matrix.csv"
    cm_df.to_csv(cm_csv)
    print(f"Written: {cm_csv}")

    # --- Write classification report JSON ---
    report_json_path = METRICS_DIR / "classification_report.json"
    with report_json_path.open("w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2)
    print(f"Written: {report_json_path}")

    # --- Write baseline summary JSON ---
    per_class_f1 = {cls: report_dict[cls]["f1-score"] for cls in CLASS_NAMES}
    per_class_val_counts = {CLASS_NAMES[k]: int(v) for k, v in sorted(val_label_counts.items())}

    baseline = {
        "val_accuracy":          round(acc, 6),
        "macro_f1":              round(report_dict["macro avg"]["f1-score"], 6),
        "weighted_f1":           round(report_dict["weighted avg"]["f1-score"], 6),
        "per_class_f1":          {cls: round(v, 6) for cls, v in per_class_f1.items()},
        "n_val_images":          len(val_samples),
        "per_class_val_counts":  per_class_val_counts,
        "n_missing_masks":       len(missing_masks),
        "checkpoint_path":       str(CKPT_PATH),
        "established_date":      date.today().isoformat(),
        "normalization":         {"mean": NORM_MEAN, "std": NORM_STD},
        "notes": [
            "Gotcha #6: non-ImageNet norm (0.5/0.5) applied — matches training",
            "Gotcha #11: glob sorted before train_test_split — stable val split",
            "Mask applied before normalization: img_masked = img * mask",
            "Eval transform only: Resize(256) -> ToTensor -> (mask) -> Normalize",
        ],
    }

    summary_path = METRICS_DIR / "baseline_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(baseline, f, indent=2)
    print(f"Written: {summary_path}")

    print(f"\n{'='*60}")
    print(f"Project A baseline ESTABLISHED")
    print(f"  val_accuracy = {acc:.4f}")
    print(f"  macro_f1     = {baseline['macro_f1']:.4f}")
    print(f"{'='*60}")

    return baseline


if __name__ == "__main__":
    main()
