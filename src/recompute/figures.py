"""
unified/src/recompute/figures.py

Generate image-free visualizations for all three projects.
Requires only the probability/label CSVs (no raw images, no GPU).

Outputs
-------
project_a/figures/
  confusion_matrix.png    4x4 heatmap
  roc_ovr.png             one-vs-rest ROC for 4 classes

project_b/figures/
  roc_curve.png           binary ROC from p_pneu (test rows)
  confusion_matrix.png    2x2 heatmap

project_c/figures/
  roc_curves.png          8-panel per-disease ROC curves
  auroc_bars.png          horizontal bar chart of per-disease AUROC
  calibration_curves.png  8-panel reliability diagrams (new — missing from original pipeline)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    auc,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

_HERE = Path(__file__).resolve()
_ROOT = _HERE.parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from unified.config import master_config as MC

DISEASES = MC.PROJECT_C_DISEASES
_FIG_DPI = 150


# ===========================================================================
# Project A
# ===========================================================================

def figures_project_a(pred_dir: Path, fig_dir: Path) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    pred_csv = pred_dir / "val_predictions.csv"
    if not pred_csv.exists():
        print(f"[A figures] SKIP — {pred_csv} not found")
        return []

    df = pd.read_csv(pred_csv)
    classes = MC.PROJECT_A_CLASSES
    y_true = df["true_class_idx"].values
    y_pred = df["pred_class_idx"].values
    prob_cols = ["p_COVID", "p_Normal", "p_Lung_Opacity", "p_Viral_Pneumonia"]

    generated = []

    # Confusion matrix heatmap
    cm = confusion_matrix(y_true, y_pred, labels=list(range(4)))
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(cm, display_labels=classes)
    disp.plot(ax=ax, colorbar=True, cmap="Blues")
    ax.set_title("Project A — Confusion Matrix (val set)")
    plt.tight_layout()
    out = fig_dir / "confusion_matrix.png"
    fig.savefig(out, dpi=_FIG_DPI)
    plt.close(fig)
    generated.append(str(out))

    # One-vs-rest ROC for 4 classes
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for i, (cls, col) in enumerate(zip(classes, prob_cols)):
        y_bin = (y_true == i).astype(int)
        p = df[col].values
        fpr, tpr, _ = roc_curve(y_bin, p)
        auc_val = auc(fpr, tpr)
        axes[i].plot(fpr, tpr, lw=2, label=f"AUC={auc_val:.3f}")
        axes[i].plot([0, 1], [0, 1], "k--", lw=1)
        axes[i].set_title(cls, fontsize=10)
        axes[i].set_xlabel("FPR")
        axes[i].set_ylabel("TPR")
        axes[i].legend(fontsize=9)
        axes[i].set_xlim([0, 1])
        axes[i].set_ylim([0, 1])
    fig.suptitle("Project A — One-vs-Rest ROC Curves (val set)")
    plt.tight_layout()
    out = fig_dir / "roc_ovr.png"
    fig.savefig(out, dpi=_FIG_DPI)
    plt.close(fig)
    generated.append(str(out))

    print(f"[A figures] {len(generated)} figures written")
    return generated


# ===========================================================================
# Project B
# ===========================================================================

def figures_project_b(pred_dir: Path, fig_dir: Path) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    pred_csv = pred_dir / "image_predictions.csv"
    if not pred_csv.exists():
        print(f"[B figures] SKIP — {pred_csv} not found")
        return []

    df   = pd.read_csv(pred_csv)
    test = df[df["split"] == "test"].copy()
    y_true = test["true_label"].values
    y_pred = test["pred_label"].values
    y_prob = test["p_pneu"].values

    generated = []

    # ROC curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_val = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, lw=2, label=f"AUROC = {auc_val:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Project B — ROC Curve (test set, n=624)")
    ax.legend()
    plt.tight_layout()
    out = fig_dir / "roc_curve.png"
    fig.savefig(out, dpi=_FIG_DPI)
    plt.close(fig)
    generated.append(str(out))

    # Confusion matrix heatmap
    classes = MC.PROJECT_B_CLASSES
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 4))
    disp = ConfusionMatrixDisplay(cm, display_labels=classes)
    disp.plot(ax=ax, colorbar=True, cmap="Blues")
    ax.set_title("Project B — Confusion Matrix (test set)")
    plt.tight_layout()
    out = fig_dir / "confusion_matrix.png"
    fig.savefig(out, dpi=_FIG_DPI)
    plt.close(fig)
    generated.append(str(out))

    print(f"[B figures] {len(generated)} figures written")
    return generated


# ===========================================================================
# Project C
# ===========================================================================

def figures_project_c(pred_dir: Path, fig_dir: Path) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    probs_csv = pred_dir / "test_scan_probs.csv"
    if not probs_csv.exists():
        print(f"[C figures] SKIP — {probs_csv} not found")
        return []

    df = pd.read_csv(probs_csv)
    generated = []

    # Per-disease data (masking uncertain)
    disease_data = {}
    for d in DISEASES:
        y = pd.to_numeric(df[d], errors="coerce").values
        p = pd.to_numeric(df[f"{d}_prob"], errors="coerce").values
        mask = y != MC.C_LABEL_UNCERTAIN
        disease_data[d] = {"y": y[mask], "p": p[mask]}

    # --- 8-panel ROC curves ---
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, d in zip(axes.flat, DISEASES):
        y, p = disease_data[d]["y"], disease_data[d]["p"]
        fpr, tpr, _ = roc_curve(y, p)
        auc_val = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2, color="steelblue", label=f"AUC={auc_val:.3f}")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_title(d.replace("_", " ").title(), fontsize=11)
        ax.set_xlabel("FPR", fontsize=8)
        ax.set_ylabel("TPR", fontsize=8)
        ax.legend(fontsize=9)
        ax.set_xlim([0, 1]); ax.set_ylim([0, 1])
    fig.suptitle("Project C — Per-Disease ROC Curves (test set, uncertain labels masked)")
    plt.tight_layout()
    out = fig_dir / "roc_curves.png"
    fig.savefig(out, dpi=_FIG_DPI)
    plt.close(fig)
    generated.append(str(out))

    # --- AUROC bar chart ---
    aurocs = {d: float(roc_auc_score(disease_data[d]["y"], disease_data[d]["p"]))
              for d in DISEASES}
    macro  = np.mean(list(aurocs.values()))

    sorted_items = sorted(aurocs.items(), key=lambda x: x[1], reverse=True)
    names  = [d.replace("_", " ").title() for d, _ in sorted_items]
    values = [v for _, v in sorted_items]
    colors = ["#2196F3" if v >= 0.8 else "#FF9800" if v >= 0.75 else "#F44336" for v in values]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(names, values, color=colors)
    ax.axvline(macro, color="black", linestyle="--", lw=1.5, label=f"Macro={macro:.3f}")
    ax.set_xlim([0.5, 1.0])
    ax.set_xlabel("AUROC")
    ax.set_title("Project C — Per-Disease AUROC (test set)")
    ax.legend()
    for bar, val in zip(bars, values):
        ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9)
    plt.tight_layout()
    out = fig_dir / "auroc_bars.png"
    fig.savefig(out, dpi=_FIG_DPI)
    plt.close(fig)
    generated.append(str(out))

    # --- Calibration / reliability diagrams (8-panel) ---
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, d in zip(axes.flat, DISEASES):
        y, p = disease_data[d]["y"], disease_data[d]["p"]
        try:
            prob_true, prob_pred = calibration_curve(y, p, n_bins=10, strategy="uniform")
            ax.plot(prob_pred, prob_true, "s-", color="steelblue", label="Model")
        except Exception:
            ax.text(0.5, 0.5, "too few +ve", ha="center", va="center")
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect")
        ax.set_title(d.replace("_", " ").title(), fontsize=10)
        ax.set_xlabel("Mean predicted prob.", fontsize=8)
        ax.set_ylabel("Fraction of positives", fontsize=8)
        ax.set_xlim([0, 1]); ax.set_ylim([0, 1])
        ax.legend(fontsize=8)
    fig.suptitle("Project C — Calibration / Reliability Diagrams (test set)\n"
                 "[New: not in original pipeline — added for Week-6 paper deliverable]")
    plt.tight_layout()
    out = fig_dir / "calibration_curves.png"
    fig.savefig(out, dpi=_FIG_DPI)
    plt.close(fig)
    generated.append(str(out))

    print(f"[C figures] {len(generated)} figures written  macro_AUROC={macro:.4f}")
    return generated


# ===========================================================================
# Entry point
# ===========================================================================

def run_all() -> dict[str, list[str]]:
    return {
        "a": figures_project_a(MC.OUT_A_PREDS, MC.OUT_A_FIGURES),
        "b": figures_project_b(MC.OUT_B_PREDS, MC.OUT_B_FIGURES),
        "c": figures_project_c(MC.OUT_C_PREDS, MC.OUT_C_FIGURES),
    }


if __name__ == "__main__":
    run_all()
