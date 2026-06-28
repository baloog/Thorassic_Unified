"""
unified/src/recompute/c_model_progression.py

Recompute Project C model-derived progression from test_scan_probs.csv.
Replicates 11_progression_report_model.py exactly.
Reads from unified/outputs/project_c/predictions/.
Writes to unified/outputs/project_c/progression_model/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve()
_ROOT = _HERE.parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from unified.config import master_config as MC

DISEASES    = MC.PROJECT_C_DISEASES
DELTA       = MC.TRAIN_CONFIG_C["progression_delta"]        # 0.15
SUSTAINED_K = MC.TRAIN_CONFIG_C["progression_sustained_k"]  # 2
MIN_STUDIES = 2


def classify_trend(p_first: float, p_last: float, delta: float = 0.15) -> str:
    if p_last <= p_first - delta:
        return "Improved"
    if p_last >= p_first + delta:
        return "Worsened"
    return "Stable"


def run(pred_dir: Path, prog_model_dir: Path) -> int:
    """Returns row count of model progression CSV. Raises on mismatch."""
    prog_model_dir.mkdir(parents=True, exist_ok=True)

    probs_csv = pred_dir / "test_scan_probs.csv"
    if not probs_csv.exists():
        raise FileNotFoundError(f"Missing: {probs_csv}")

    df = pd.read_csv(probs_csv)
    df["subject_id"]     = df["subject_id"].astype(str)
    df["study_id"]       = df["study_id"].astype(str)
    df["study_datetime"] = pd.to_datetime(df["study_datetime"], errors="coerce")
    df = df.dropna(subset=["study_datetime"])

    prob_cols = [f"{d}_prob" for d in DISEASES]
    keep_cols = ["subject_id", "study_id", "study_datetime"] + prob_cols

    # Collapse to study-level by averaging probs across same-study images
    g = (
        df[keep_cols]
        .groupby(["subject_id", "study_id"], as_index=False)
        .agg({**{"study_datetime": "first"}, **{c: "mean" for c in prob_cols}})
    )
    g = g.sort_values(["subject_id", "study_datetime", "study_id"]).reset_index(drop=True)

    rows = []
    for sid, pg in g.groupby("subject_id"):
        if len(pg) < MIN_STUDIES:
            continue

        first = pg.iloc[0]
        k     = min(SUSTAINED_K, len(pg))
        lastk = pg.iloc[-k:][prob_cols].mean()

        for d in DISEASES:
            p_first = float(first[f"{d}_prob"])
            p_last  = float(lastk[f"{d}_prob"])
            trend   = classify_trend(p_first, p_last, delta=DELTA)

            rows.append({
                "subject_id":         sid,
                "disease":            d,
                "n_studies":          int(len(pg)),
                "p_first":            p_first,
                "p_last_avg_lastk":   p_last,
                "delta":              p_last - p_first,
                "trend":              trend,
                "first_datetime":     str(first["study_datetime"]),
                "last_datetime":      str(pg.iloc[-1]["study_datetime"]),
            })

    out_df = pd.DataFrame(rows)
    out_csv = prog_model_dir / "model_progression_by_patient_disease.csv"
    out_df.to_csv(out_csv, index=False)

    n = len(out_df)
    assert n == 8120, f"BENCHMARK FAIL — model_progression rows: expected 8120, got {n}"
    print(f"[C model progression] {n} rows  PASS")
    return n


if __name__ == "__main__":
    run(MC.OUT_C_PREDS, MC.OUT_C / "progression_model")
