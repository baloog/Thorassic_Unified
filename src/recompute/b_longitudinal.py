"""
unified/src/recompute/b_longitudinal.py

Recompute Project B patient longitudinal trajectory summary from ingested predictions.
Replicates Pneumonia_longitudinal/src/longitudinal_analysis.py logic exactly.
Reads from unified/outputs/project_b/predictions/ only.
Writes to unified/outputs/project_b/longitudinal/.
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
from unified.config import benchmarks as BM

DELTA_THRESHOLD = 0.15


def classify_trajectory(num_scans, p_first, p_last, delta, threshold=DELTA_THRESHOLD):
    if num_scans == 1:
        explanation = (
            f"Only one scan available (p_pneu = {p_first:.2f}); "
            "trend cannot be determined."
        )
        return "single_scan", explanation

    if delta <= -threshold:
        explanation = (
            f"p_pneu decreased from {p_first:.2f} to {p_last:.2f} "
            f"over {num_scans} scans (delta = {delta:.2f}) -> classified as improved."
        )
        return "improved", explanation

    if delta >= threshold:
        explanation = (
            f"p_pneu increased from {p_first:.2f} to {p_last:.2f} "
            f"over {num_scans} scans (delta = {delta:.2f}) -> classified as worsened."
        )
        return "worsened", explanation

    explanation = (
        f"p_pneu changed from {p_first:.2f} to {p_last:.2f} "
        f"over {num_scans} scans (delta = {delta:.2f}), below the "
        f"{threshold:.2f} threshold -> classified as stable/uncertain."
    )
    return "stable_or_uncertain", explanation


def run(pred_dir: Path, longit_dir: Path, ref_csv: Path | None = None) -> dict:
    """
    Returns dict of trajectory counts. Raises AssertionError if benchmarks fail.
    ref_csv: path to original patient_longitudinal_summary.csv for row-for-row comparison.
    """
    longit_dir.mkdir(parents=True, exist_ok=True)

    preds_csv = pred_dir / "image_predictions.csv"
    if not preds_csv.exists():
        raise FileNotFoundError(f"Missing: {preds_csv}")

    df = pd.read_csv(preds_csv)
    df_sorted = df.sort_values(["patient_id", "scan_order"])

    patient_rows = []
    for patient_id, group in df_sorted.groupby("patient_id"):
        num_scans = len(group)
        first_row = group.iloc[0]
        last_row  = group.iloc[-1]

        p_first = float(first_row["p_pneu"])
        p_last  = float(last_row["p_pneu"])
        delta   = p_last - p_first

        label, explanation = classify_trajectory(
            num_scans=num_scans,
            p_first=p_first,
            p_last=p_last,
            delta=delta,
        )

        patient_rows.append({
            "patient_id":        patient_id,
            "num_scans":         num_scans,
            "first_scan_order":  int(first_row["scan_order"]),
            "last_scan_order":   int(last_row["scan_order"]),
            "p_first":           p_first,
            "p_last":            p_last,
            "delta_p":           delta,
            "trajectory_label":  label,
            "explanation":       explanation,
        })

    out_df = pd.DataFrame(patient_rows).sort_values("patient_id").reset_index(drop=True)

    # --- Assert trajectory counts ---
    vc = out_df["trajectory_label"].value_counts().to_dict()
    expected = {
        "single_scan":         1751,
        "stable_or_uncertain": 1314,
        "improved":            11,
        "worsened":            5,
    }
    for label, target in expected.items():
        actual = int(vc.get(label, 0))
        assert actual == target, (
            f"BENCHMARK FAIL — B traj {label}: expected {target}, got {actual}"
        )
    assert len(out_df) == 3081, f"BENCHMARK FAIL — total patients: expected 3081, got {len(out_df)}"

    # --- Row-for-row comparison with reference ---
    if ref_csv is not None and ref_csv.exists():
        ref = pd.read_csv(ref_csv).sort_values("patient_id").reset_index(drop=True)
        ref_compare = ref[["patient_id", "trajectory_label"]].reset_index(drop=True)
        out_compare = out_df[["patient_id", "trajectory_label"]].reset_index(drop=True)
        mismatch = (ref_compare != out_compare).any(axis=1).sum()
        assert mismatch == 0, (
            f"BENCHMARK FAIL — recomputed longitudinal differs from reference on {mismatch} rows"
        )
        print(f"[B longitudinal] Row-for-row match with reference: OK")

    out_path = longit_dir / "patient_longitudinal_summary_recomputed.csv"
    out_df.to_csv(out_path, index=False)

    counts = {k: int(vc.get(k, 0)) for k in ["single_scan", "stable_or_uncertain", "improved", "worsened"]}
    counts["total_patients"] = len(out_df)
    print(f"[B longitudinal] {counts}")
    return counts


if __name__ == "__main__":
    run(MC.OUT_B_PREDS, MC.OUT_B_LONGIT, ref_csv=MC.B_LONGITUDINAL_CSV)
