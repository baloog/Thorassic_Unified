"""
unified/src/recompute/b_metrics.py

Recompute Project B test-set classification metrics from ingested predictions.
Reads from unified/outputs/project_b/predictions/ only.
Writes to unified/outputs/project_b/metrics/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

_HERE = Path(__file__).resolve()
_ROOT = _HERE.parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from unified.config import master_config as MC
from unified.config import benchmarks as BM


def run(pred_dir: Path, metrics_dir: Path) -> dict:
    """
    Returns dict of computed metrics. Raises AssertionError if any benchmark fails.
    """
    metrics_dir.mkdir(parents=True, exist_ok=True)

    preds_csv = pred_dir / "image_predictions.csv"
    if not preds_csv.exists():
        raise FileNotFoundError(f"Missing: {preds_csv}")

    df = pd.read_csv(preds_csv)

    # Identify test rows
    test = df[df["split"] == "test"].copy()
    assert len(test) == 624, f"Expected 624 test rows, got {len(test)}"

    y_true = test["true_label"].values
    y_pred = test["pred_label"].values
    y_prob = test["p_pneu"].values

    acc   = float(accuracy_score(y_true, y_pred))
    auroc = float(roc_auc_score(y_true, y_prob))
    cr    = classification_report(
        y_true, y_pred,
        target_names=MC.PROJECT_B_CLASSES,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "test_accuracy":       round(acc, 4),
        "test_auroc":          round(auroc, 4),
        "normal_precision":    round(cr["Normal"]["precision"], 4),
        "normal_recall":       round(cr["Normal"]["recall"], 4),
        "normal_f1":           round(cr["Normal"]["f1-score"], 4),
        "pneumonia_precision": round(cr["Pneumonia"]["precision"], 4),
        "pneumonia_recall":    round(cr["Pneumonia"]["recall"], 4),
        "pneumonia_f1":        round(cr["Pneumonia"]["f1-score"], 4),
        "macro_f1":            round(cr["macro avg"]["f1-score"], 4),
        "weighted_f1":         round(cr["weighted avg"]["f1-score"], 4),
        "n_test_images":       len(test),
    }

    # --- Assert against benchmarks ---
    _APPROX_CHECKS = {
        "test_accuracy":   ("project_b", "test_accuracy"),
        "test_auroc":      ("project_b", "test_auroc"),
        "normal_f1":       ("project_b", "normal_f1"),
        "pneumonia_f1":    ("project_b", "pneumonia_f1"),
        "macro_f1":        ("project_b", "macro_f1"),
    }
    for key, (proj, metric) in _APPROX_CHECKS.items():
        ok, msg = BM.check_approx(metrics[key], proj, metric)
        assert ok, f"BENCHMARK FAIL — {proj}.{metric}: {msg}"

    # --- Write test_metrics.json ---
    with (metrics_dir / "test_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # --- Write classification_report.json ---
    with (metrics_dir / "classification_report.json").open("w", encoding="utf-8") as f:
        json.dump(cr, f, indent=2)

    # --- Write confusion_matrix.csv ---
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cm_df = pd.DataFrame(cm, index=MC.PROJECT_B_CLASSES, columns=MC.PROJECT_B_CLASSES)
    cm_df.to_csv(metrics_dir / "confusion_matrix.csv")

    print(f"[B metrics] accuracy={acc:.4f}  AUROC={auroc:.4f}  normal_f1={metrics['normal_f1']:.4f}  pneumonia_f1={metrics['pneumonia_f1']:.4f}")
    return metrics


if __name__ == "__main__":
    run(MC.OUT_B_PREDS, MC.OUT_B_METRICS)
