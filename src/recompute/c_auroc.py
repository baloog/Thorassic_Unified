"""
unified/src/recompute/c_auroc.py

Recompute Project C per-disease AUROC table from ingested test_scan_probs.csv.
Mask: only rows where label != -1 (uncertain) are used.
Writes unified/outputs/project_c/metrics/auroc_table.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

_HERE = Path(__file__).resolve()
_ROOT = _HERE.parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from unified.config import master_config as MC
from unified.config import benchmarks as BM

DISEASES = MC.PROJECT_C_DISEASES


def run(pred_dir: Path, metrics_dir: Path) -> dict:
    """Returns {disease: auroc, ..., 'macro': auroc}. Raises on benchmark failure."""
    metrics_dir.mkdir(parents=True, exist_ok=True)

    probs_csv = pred_dir / "test_scan_probs.csv"
    if not probs_csv.exists():
        raise FileNotFoundError(f"Missing: {probs_csv}")

    df = pd.read_csv(probs_csv)

    aurocs: dict[str, float] = {}
    rows = []

    for d in DISEASES:
        label_col = d
        prob_col  = f"{d}_prob"

        y = pd.to_numeric(df[label_col], errors="coerce").values
        p = pd.to_numeric(df[prob_col],  errors="coerce").values

        mask = y != MC.C_LABEL_UNCERTAIN
        y_m, p_m = y[mask], p[mask]

        auc = float(roc_auc_score(y_m, p_m))
        aurocs[d] = round(auc, 4)

        # Assert against benchmark
        ok, msg = BM.check_approx(round(auc, 4), "project_c", f"auroc_{d}")
        assert ok, f"BENCHMARK FAIL — project_c.auroc_{d}: {msg}"

        target = BM.get_benchmark("project_c", f"auroc_{d}")["target"]
        tol    = BM.get_benchmark("project_c", f"auroc_{d}")["tolerance"]
        rows.append({
            "disease":  d,
            "auroc":    round(auc, 4),
            "target":   target,
            "tolerance": f"+/-{tol}",
            "status":   "PASS",
        })

    macro = float(np.mean(list(aurocs.values())))
    aurocs["macro"] = round(macro, 4)

    ok, msg = BM.check_approx(round(macro, 4), "project_c", "macro_auroc")
    assert ok, f"BENCHMARK FAIL — project_c.macro_auroc: {msg}"

    rows.append({
        "disease":   "MACRO",
        "auroc":     round(macro, 4),
        "target":    BM.get_benchmark("project_c", "macro_auroc")["target"],
        "tolerance": f"+/-{BM.get_benchmark('project_c', 'macro_auroc')['tolerance']}",
        "status":    "PASS",
    })

    pd.DataFrame(rows).to_csv(metrics_dir / "auroc_table.csv", index=False)
    print(f"[C AUROC] macro={macro:.4f}  all diseases PASS")
    return aurocs


if __name__ == "__main__":
    run(MC.OUT_C_PREDS, MC.OUT_C_METRICS)
