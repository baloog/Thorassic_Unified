"""
unified/src/recompute/c_progression.py

Recompute Project C report-derived progression from ingested test.csv labels.
Replicates 05b_progression_scan.py + 12a_build_report_progression.py exactly.
Reads from unified/outputs/project_c/splits/ only.
Writes to unified/outputs/project_c/progression/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve()
_ROOT = _HERE.parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from unified.config import master_config as MC
from unified.config import benchmarks as BM

DISEASES = MC.PROJECT_C_DISEASES
MIN_TIMEPOINTS = 2
SUSTAINED_K    = 2

_NON_DISEASE = {
    "subject_id", "study_id", "dicom_id", "study_datetime",
    "view", "view_id", "report_path", "text_source", "image_path",
}


def _to_binary(x: pd.Series) -> pd.Series:
    x = pd.to_numeric(x, errors="coerce")
    return x.where(x.isin([0, 1]), np.nan)


def run(splits_dir: Path, prog_dir: Path) -> dict:
    """
    Returns dict with totals d2n, n2d, fluctuating.
    Raises AssertionError on benchmark failure.
    """
    prog_dir.mkdir(parents=True, exist_ok=True)

    test_csv = splits_dir / "test.csv"
    if not test_csv.exists():
        raise FileNotFoundError(f"Missing: {test_csv}")

    df = pd.read_csv(test_csv)
    df["subject_id"] = df["subject_id"].astype(str)
    df["study_id"]   = df["study_id"].astype(str)
    df["study_datetime"] = pd.to_datetime(df["study_datetime"], errors="coerce")

    disease_cols = [c for c in df.columns if c not in _NON_DISEASE]

    for c in disease_cols:
        df[c] = _to_binary(df[c])

    # Collapse to study-level (max across same study)
    df_sorted = df.sort_values(["subject_id", "study_datetime", "study_id"])
    collapsed_labels = (
        df_sorted.groupby(["subject_id", "study_id"], sort=False)[disease_cols]
        .max(numeric_only=True)
    )
    collapsed_time = (
        df_sorted.groupby(["subject_id", "study_id"], sort=False)["study_datetime"]
        .first()
    )
    study_df = collapsed_labels.join(collapsed_time).reset_index()
    study_df["study_datetime"] = pd.to_datetime(study_df["study_datetime"], errors="coerce")
    study_df = study_df.dropna(subset=["study_datetime"])

    rows_d2n, rows_n2d, rows_flp = [], [], []

    for sid, g in study_df.groupby("subject_id", sort=False):
        g = g.sort_values("study_datetime")
        if len(g) < MIN_TIMEPOINTS:
            continue

        for d in disease_cols:
            s = g[d].dropna()
            if len(s) < MIN_TIMEPOINTS:
                continue

            first = int(s.iloc[0])
            last  = int(s.iloc[-1])

            k = min(SUSTAINED_K, len(s))
            last_k = s.iloc[-k:].tolist()
            sustained_resolve = (first == 1 and all(v == 0 for v in last_k))
            sustained_onset   = (first == 0 and all(v == 1 for v in last_k))
            strict_resolve    = (first == 1 and last == 0)
            strict_onset      = (first == 0 and last == 1)

            has_both    = (0 in set(s.tolist()) and 1 in set(s.tolist()))
            fluctuating = has_both and not sustained_resolve and not sustained_onset

            if strict_resolve or sustained_resolve:
                rows_d2n.append({
                    "subject_id":      sid,
                    "disease":         d,
                    "timepoints_used": int(len(s)),
                    "first":           first,
                    "last":            last,
                    "type":            "sustained" if sustained_resolve else "strict",
                })

            if strict_onset or sustained_onset:
                rows_n2d.append({
                    "subject_id":      sid,
                    "disease":         d,
                    "timepoints_used": int(len(s)),
                    "first":           first,
                    "last":            last,
                    "type":            "sustained" if sustained_onset else "strict",
                })

            if fluctuating:
                rows_flp.append({
                    "subject_id":      sid,
                    "disease":         d,
                    "timepoints_used": int(len(s)),
                    "pattern":         "fluctuating",
                })

    d2n_df = (pd.DataFrame(rows_d2n).sort_values(["disease", "subject_id"])
              if rows_d2n else pd.DataFrame())
    n2d_df = (pd.DataFrame(rows_n2d).sort_values(["disease", "subject_id"])
              if rows_n2d else pd.DataFrame())
    flp_df = (pd.DataFrame(rows_flp).sort_values(["disease", "subject_id"])
              if rows_flp else pd.DataFrame())

    d2n_df.to_csv(prog_dir / "disease_to_normal.csv", index=False)
    n2d_df.to_csv(prog_dir / "normal_to_disease.csv", index=False)
    flp_df.to_csv(prog_dir / "fluctuating.csv", index=False)

    # --- Assert totals ---
    assert len(d2n_df) == 305, f"BENCHMARK FAIL — d2n total: expected 305, got {len(d2n_df)}"
    assert len(n2d_df) == 352, f"BENCHMARK FAIL — n2d total: expected 352, got {len(n2d_df)}"
    assert len(flp_df) == 759, f"BENCHMARK FAIL — fluctuating total: expected 759, got {len(flp_df)}"

    # --- Assert per-disease counts ---
    d2n_vc = d2n_df["disease"].value_counts().to_dict() if not d2n_df.empty else {}
    n2d_vc = n2d_df["disease"].value_counts().to_dict() if not n2d_df.empty else {}
    _D2N_EXPECTED = dict(zip(DISEASES, [68,27,34,52,34,54,12,24]))
    _N2D_EXPECTED = dict(zip(DISEASES, [98,45,43,55,20,52,31,8]))
    for d in DISEASES:
        a = int(d2n_vc.get(d, 0)); e = _D2N_EXPECTED[d]
        assert a == e, f"BENCHMARK FAIL — d2n_{d}: expected {e}, got {a}"
        a = int(n2d_vc.get(d, 0)); e = _N2D_EXPECTED[d]
        assert a == e, f"BENCHMARK FAIL — n2d_{d}: expected {e}, got {a}"

    # --- Build report_progression_by_patient_disease.csv (12a logic) ---
    report_rows = []
    if not d2n_df.empty:
        for _, r in d2n_df.iterrows():
            report_rows.append({"subject_id": str(r["subject_id"]), "disease": r["disease"], "trend": "Improved"})
    if not n2d_df.empty:
        for _, r in n2d_df.iterrows():
            report_rows.append({"subject_id": str(r["subject_id"]), "disease": r["disease"], "trend": "Worsened"})
    if not flp_df.empty:
        for _, r in flp_df.iterrows():
            report_rows.append({"subject_id": str(r["subject_id"]), "disease": r["disease"], "trend": "Fluctuating"})

    report_df = pd.DataFrame(report_rows).drop_duplicates(subset=["subject_id", "disease"], keep="first")
    report_df.to_csv(prog_dir / "report_progression_by_patient_disease.csv", index=False)

    # --- Summary txt ---
    studies_n = study_df[["subject_id", "study_id"]].drop_duplicates().shape[0]
    summary_lines = [
        f"Input: {test_csv}",
        f"Patients in input: {df['subject_id'].nunique():,}",
        f"Studies analyzed (after collapse): {studies_n:,}",
        "",
        f"Disease->Normal rows: {len(d2n_df):,}",
        f"Normal->Disease rows: {len(n2d_df):,}",
        f"Fluctuating rows: {len(flp_df):,}",
        "",
    ]
    if not d2n_df.empty:
        summary_lines += ["Disease->Normal by disease:", d2n_df["disease"].value_counts().to_string(), ""]
    if not n2d_df.empty:
        summary_lines += ["Normal->Disease by disease:", n2d_df["disease"].value_counts().to_string(), ""]

    (prog_dir / "progression_summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")

    totals = {"d2n": len(d2n_df), "n2d": len(n2d_df), "fluctuating": len(flp_df)}
    print(f"[C progression] d2n={totals['d2n']}  n2d={totals['n2d']}  flp={totals['fluctuating']}  all PASS")
    return totals


if __name__ == "__main__":
    from unified.config import master_config as _MC
    run(_MC.OUT_C / "splits", _MC.OUT_C_PROG)
