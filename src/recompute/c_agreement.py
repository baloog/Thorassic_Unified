"""
unified/src/recompute/c_agreement.py

Recompute Project C model-vs-report progression agreement.
Replicates 12_compare_progression.py exactly.
Reads from unified/outputs/project_c/progression_model/ and progression/.
Writes to unified/outputs/project_c/agreement/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

_HERE = Path(__file__).resolve()
_ROOT = _HERE.parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from unified.config import master_config as MC
from unified.config import benchmarks as BM

DISEASES = MC.PROJECT_C_DISEASES

MAP = {
    "Improved":    "Improved",
    "Resolved":    "Improved",
    "Worsened":    "Worsened",
    "Onset":       "Worsened",
    "Stable":      "Stable",
    "Fluctuating": "Fluctuating",
}


def run(prog_dir: Path, prog_model_dir: Path, agree_dir: Path) -> dict:
    """
    Returns {disease: f1, ...}. Raises AssertionError on benchmark failure.
    """
    agree_dir.mkdir(parents=True, exist_ok=True)

    model_csv  = prog_model_dir / "model_progression_by_patient_disease.csv"
    report_csv = prog_dir / "report_progression_by_patient_disease.csv"

    if not model_csv.exists():
        raise FileNotFoundError(f"Missing: {model_csv}")
    if not report_csv.exists():
        raise FileNotFoundError(f"Missing: {report_csv}")

    m = pd.read_csv(model_csv)
    r = pd.read_csv(report_csv)

    for df in (m, r):
        df["subject_id"] = df["subject_id"].astype(str)
        df["disease"]    = df["disease"].astype(str)
        df["trend"]      = df["trend"].map(MAP).fillna(df["trend"])

    merged = m.merge(
        r[["subject_id", "disease", "trend"]].rename(columns={"trend": "report_trend"}),
        on=["subject_id", "disease"],
        how="inner",
    ).rename(columns={"trend": "model_trend"})

    assert len(merged) == 973, (
        f"BENCHMARK FAIL — agreement merged pairs: expected 973, got {len(merged)}"
    )

    merged["report_resolved"] = (merged["report_trend"] == "Improved").astype(int)
    merged["model_resolved"]  = (merged["model_trend"]  == "Improved").astype(int)

    summary_rows = []
    f1_map = {}

    for disease, g in merged.groupby("disease"):
        y_true = g["report_resolved"].values
        y_pred = g["model_resolved"].values

        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0
        )

        f1_map[disease] = round(float(f1), 4)

        # Assert against benchmark
        metric = f"agreement_{disease}_f1"
        ok, msg = BM.check_approx(round(float(f1), 3), "project_c", metric)
        assert ok, f"BENCHMARK FAIL — {metric}: {msg}"

        summary_rows.append({
            "disease":           disease,
            "n_cases":           int(len(g)),
            "precision_resolve": float(prec),
            "recall_resolve":    float(rec),
            "f1_resolve":        float(f1),
            "agreement_rate":    float((g["model_trend"] == g["report_trend"]).mean()),
        })

    summary_df = pd.DataFrame(summary_rows).sort_values("f1_resolve", ascending=False)
    summary_df.to_csv(agree_dir / "progression_agreement_summary.csv", index=False)
    merged.to_csv(agree_dir / "progression_agreement_detailed.csv", index=False)

    print(f"[C agreement] {len(merged)} matched pairs  effusion_f1={f1_map.get('effusion', 0):.3f}  all PASS")
    return f1_map


if __name__ == "__main__":
    run(
        MC.OUT_C_PROG,
        MC.OUT_C / "progression_model",
        MC.OUT_C_AGREEMENT,
    )
