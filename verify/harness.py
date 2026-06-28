r"""
unified/verify/harness.py

Verification harness for the unified chest X-ray pipeline.

Philosophy: recompute-first.
  Re-derives every metric FROM SAVED ARTIFACTS (probability/label CSVs,
  trajectory CSVs, progression outputs).  No training, no raw images, no GPU.

  Verdict:
    All targets PASS  -> reproduction confirmed by recompute; no retrain needed.
    Any FAIL or required artifact MISSING -> flag as "RETRAIN/DATA NEEDED".

Source of truth: unified/config/master_config.py, unified/config/benchmarks.py
                 guide.md (divergence hints, Section 12)

Status codes
------------
  PASS        metric within tolerance of target
  FAIL        metric outside tolerance
  UNVERIFIED  compare="establish" -- value recorded, never fails
  SKIPPED     required input file missing
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
)

# ---------------------------------------------------------------------------
# Ensure the repo root is on sys.path so config imports work regardless of
# where the script is invoked from.
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve()
_UNIFIED = _HERE.parents[1]
_ROOT = _HERE.parents[2]
for _p in [str(_ROOT), str(_UNIFIED)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from unified.config import master_config as MC  # noqa: E402
from unified.config import benchmarks as BM     # noqa: E402

# ---------------------------------------------------------------------------
# Divergence hints (guide.md Section 12)
# ---------------------------------------------------------------------------
_HINTS: dict[str, str] = {
    # Project B
    "test_accuracy": (
        "Check that the correct test split (split='test', n=624) is used. "
        "Ensure val carve uses seed=42, binary_class stratification."
    ),
    "test_auroc": (
        "Recheck that p_pneu column is the raw sigmoid probability (not a class label). "
        "Confirm roc_auc_score(true_label, p_pneu) on test rows only."
    ),
    "normal_f1": (
        "Class 0 (Normal) F1 mismatch. Verify binary_class encoding: NORMAL=0, BACTERIA/VIRUS=1."
    ),
    "pneumonia_f1": (
        "Class 1 (Pneumonia) F1 mismatch. Check that BACTERIA and VIRUS both map to binary_class=1."
    ),
    "macro_f1": "Weighted-average F1 mismatch. Recheck class encoding and test-set isolation.",
    "traj_single_scan": (
        "Trajectory counts are deterministic from image_predictions.csv. "
        "If this differs, the wrong predictions CSV is loaded or the longitudinal "
        "analysis thresholds changed."
    ),
    "traj_stable_or_uncertain": "See traj_single_scan hint.",
    "traj_improved": "See traj_single_scan hint.",
    "traj_worsened": "See traj_single_scan hint.",
    "total_patients": "Total patient count from patient_longitudinal_summary.csv.",

    # Project C — AUROC
    "macro_auroc": (
        "Recheck: (1) same test.csv used (10,267/2,201/2,201 patient split, seed=42); "
        "(2) label encoding -- uncertain(-1) masked at eval (y != -1); "
        "(3) epochs=5, batch=32, lr=1e-4, AdamW weight_decay=0.01 (default); "
        "(4) run 09_eval_test.py on the EXISTING checkpoint first to isolate "
        "data-vs-training issues."
    ),
    # Per-disease AUROC: share the macro hint
    **{
        f"auroc_{d}": (
            f"Per-disease AUROC mismatch for {d}. "
            "Confirm y != -1 masking; verify test split patient assignment; "
            "run 09_eval_test.py on existing checkpoint."
        )
        for d in MC.PROJECT_C_DISEASES
    },

    # Project C — progression counts
    "test_scan_probs_rows": (
        "Row count mismatch in test_scan_probs.csv. "
        "Recheck test.csv row count (should be 8,458) and that 10_infer_split.py "
        "ran without image-load errors."
    ),
    "disease_to_normal_total": (
        "Progression count mismatch. Recheck test.csv labels, NaT datetime handling "
        "(NaT rows are dropped), and min_timepoints=2 threshold in 05b_progression_scan.py."
    ),
    "normal_to_disease_total": "See disease_to_normal_total hint.",
    "fluctuating_total": "See disease_to_normal_total hint.",
    **{
        f"d2n_{d}": "See disease_to_normal_total hint." for d in MC.PROJECT_C_DISEASES
    },
    **{
        f"n2d_{d}": "See disease_to_normal_total hint." for d in MC.PROJECT_C_DISEASES
    },

    # Project C — agreement
    **{
        f"agreement_{d}_f1": (
            f"Agreement F1 mismatch for {d}. "
            "Recheck that subject_id is cast to str before merge (dtype mismatch silently "
            "drops rows), and that MAP={Improved/Resolved, Worsened/Onset, Stable, "
            "Fluctuating} is applied to both model and report trends."
        )
        for d in MC.PROJECT_C_DISEASES
    },

    # Sanity
    "checkpoint_size_mb": (
        "Wrong checkpoint file or corrupted download. "
        "Expected ~44.8 MB (ResNet18 + 8-class head). "
        "Re-download or re-train with epochs=5, batch=32, lr=1e-4."
    ),
}


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class CheckResult:
    project: str
    metric: str
    target: Any
    tolerance: Any
    actual: Any
    status: str          # PASS | FAIL | UNVERIFIED | SKIPPED
    note: str = ""
    hint: str = ""

    @property
    def marker(self) -> str:
        return {"PASS": "✓", "FAIL": "✗", "UNVERIFIED": "–", "SKIPPED": "?"}[self.status]


# ---------------------------------------------------------------------------
# Generic check engine
# ---------------------------------------------------------------------------

def check(
    project: str,
    metric: str,
    actual: Any,
    spec: dict | None = None,
) -> CheckResult:
    """
    Compare `actual` against the benchmark spec.

    Parameters
    ----------
    project : "project_a" | "project_b" | "project_c"
    metric  : key in BENCHMARKS[project]
    actual  : computed value (None = input was missing)
    spec    : override spec dict; if None, loaded from BENCHMARKS
    """
    if spec is None:
        spec = BM.get_benchmark(project, metric)

    target    = spec["target"]
    tolerance = spec["tolerance"]
    compare   = spec["compare"]
    note      = spec.get("note", "")
    hint      = _HINTS.get(metric, "")

    if actual is None:
        return CheckResult(project, metric, target, tolerance, None,
                           "SKIPPED", note, hint)

    if compare == "establish":
        return CheckResult(project, metric, None, None, actual,
                           "UNVERIFIED", note or "No baseline — recording.", hint)

    if compare == "exact":
        passed = (actual == target)
        status = "PASS" if passed else "FAIL"
        return CheckResult(project, metric, target, "exact", actual, status, note, hint)

    if compare == "approx":
        passed = abs(float(actual) - float(target)) <= float(tolerance)
        status = "PASS" if passed else "FAIL"
        return CheckResult(project, metric, target, tolerance, actual, status, note, hint)

    raise ValueError(f"Unknown compare mode: {compare!r}")


# ===========================================================================
# PROJECT A — recompute
# ===========================================================================

def verify_project_a(results_dir: Path | None = None) -> list[CheckResult]:
    """
    Load the established Project A baseline artifacts and record actual values.
    All entries have compare="establish" so they are always UNVERIFIED (never FAIL),
    but actual values are now populated from the saved files.

    Artifact precedence:
      1. results_dir (Phase 2 freshly computed)
      2. MC.OUT_A_METRICS  (Phase 1 — established by establish_project_a_baseline.py)
    """
    import json as _json

    results = []

    # --- Resolve metrics directory (unified tree or direct override) ---
    if results_dir is not None:
        # Check unified tree layout first: results_dir/project_a/metrics/
        candidate = results_dir / "project_a" / "metrics"
        if candidate.exists():
            metrics_dir = candidate
            pred_dir    = results_dir / "project_a" / "predictions"
        else:
            # Flat Phase 2 override — results_dir IS the metrics dir
            metrics_dir = results_dir
            pred_dir    = results_dir / "predictions"
    else:
        metrics_dir = MC.OUT_A_METRICS
        pred_dir    = MC.OUT_A_PREDS

    summary_path  = metrics_dir / "baseline_summary.json"
    report_path   = metrics_dir / "classification_report.json"
    cm_path       = metrics_dir / "confusion_matrix.csv"
    pred_csv_path = pred_dir    / "val_predictions.csv"

    # --- Load baseline summary if present ---
    summary: dict = {}
    if summary_path.exists():
        try:
            with summary_path.open(encoding="utf-8") as f:
                summary = _json.load(f)
        except Exception:
            pass

    # --- val_accuracy ---
    acc_actual = summary.get("val_accuracy") if summary else None
    results.append(check("project_a", "val_accuracy", acc_actual))

    # --- per_class_precision_recall_f1 (use macro_f1 as the scalar proxy) ---
    macro_f1_actual = summary.get("macro_f1") if summary else None
    results.append(check("project_a", "per_class_precision_recall_f1", macro_f1_actual))

    # --- confusion_matrix (diagonal sum = total correct predictions) ---
    cm_actual = None
    if cm_path.exists():
        try:
            import pandas as _pd
            cm_df = _pd.read_csv(cm_path, index_col=0)
            cm_actual = int(cm_df.values.diagonal().sum())
        except Exception:
            pass
    results.append(check("project_a", "confusion_matrix", cm_actual))

    return results


# ===========================================================================
# PROJECT B — recompute
# ===========================================================================

def verify_project_b(results_dir: Path | None = None) -> list[CheckResult]:
    """
    Load image_predictions.csv and patient_longitudinal_summary.csv from
    either `results_dir` (Phase 2) or the original project locations (Phase 1).
    """
    results: list[CheckResult] = []

    # --- Resolve artifact paths ---
    # UNIFIED-TREE-AWARE: check unified/project_b/ subdirs first
    def _pick_b(subdir: str, filename: str, fallback: Path) -> Path:
        if results_dir:
            # Try unified tree layout: results_dir/project_b/<subdir>/<filename>
            candidate = results_dir / "project_b" / subdir / filename
            if candidate.exists():
                return candidate
            # Try flat layout (Phase 2 one-dir override)
            candidate = results_dir / filename
            if candidate.exists():
                return candidate
        return fallback

    preds_csv  = _pick_b("predictions", "image_predictions.csv",              MC.B_PREDICTIONS_CSV)
    longit_csv = _pick_b("longitudinal", "patient_longitudinal_summary.csv",   MC.B_LONGITUDINAL_CSV)

    # -----------------------------------------------------------------------
    # Classification metrics
    # -----------------------------------------------------------------------
    clf_metrics: dict[str, Any] = {}

    if not preds_csv.exists():
        for m in [
            "test_accuracy", "test_auroc",
            "normal_precision", "normal_recall", "normal_f1",
            "pneumonia_precision", "pneumonia_recall", "pneumonia_f1",
            "macro_f1",
        ]:
            results.append(check("project_b", m, None))
    else:
        df = pd.read_csv(preds_csv)

        # Identify test rows.  The split column is present in image_predictions.csv
        # (it has columns: split, file_name, file_path, patient_id, scan_order,
        # true_label, pred_label, p_normal, p_pneu).
        if "split" in df.columns:
            test = df[df["split"] == "test"].copy()
        else:
            # Fallback: merge with metadata.csv on file_name to get split column
            if MC.B_METADATA_CSV.exists():
                meta = pd.read_csv(MC.B_METADATA_CSV)
                test = df.merge(
                    meta[["file_name", "split"]].drop_duplicates(),
                    on="file_name", how="left",
                )
                test = test[test["split"] == "test"].copy()
            else:
                # Last resort: assume all rows are test
                test = df.copy()

        y_true = test["true_label"].values
        y_pred = test["pred_label"].values
        y_prob = test["p_pneu"].values

        accuracy = float(accuracy_score(y_true, y_pred))
        auroc    = float(roc_auc_score(y_true, y_prob))

        cr = classification_report(
            y_true, y_pred,
            target_names=MC.PROJECT_B_CLASSES,
            output_dict=True,
            zero_division=0,
        )

        clf_metrics = {
            "test_accuracy":       accuracy,
            "test_auroc":          auroc,
            "normal_precision":    cr["Normal"]["precision"],
            "normal_recall":       cr["Normal"]["recall"],
            "normal_f1":           cr["Normal"]["f1-score"],
            "pneumonia_precision": cr["Pneumonia"]["precision"],
            "pneumonia_recall":    cr["Pneumonia"]["recall"],
            "pneumonia_f1":        cr["Pneumonia"]["f1-score"],
            "macro_f1":            cr["macro avg"]["f1-score"],
        }

        for m, v in clf_metrics.items():
            results.append(check("project_b", m, round(v, 4)))

    # -----------------------------------------------------------------------
    # Longitudinal trajectory counts
    # -----------------------------------------------------------------------
    traj_metrics: dict[str, Any] = {}

    if not longit_csv.exists():
        for m in [
            "traj_single_scan", "traj_stable_or_uncertain",
            "traj_improved", "traj_worsened", "total_patients",
        ]:
            results.append(check("project_b", m, None))
    else:
        ls = pd.read_csv(longit_csv)
        vc = ls["trajectory_label"].value_counts().to_dict()

        traj_metrics = {
            "traj_single_scan":          int(vc.get("single_scan", 0)),
            "traj_stable_or_uncertain":  int(vc.get("stable_or_uncertain", 0)),
            "traj_improved":             int(vc.get("improved", 0)),
            "traj_worsened":             int(vc.get("worsened", 0)),
            "total_patients":            int(len(ls)),
        }

        for m, v in traj_metrics.items():
            results.append(check("project_b", m, v))

    return results


# ===========================================================================
# PROJECT C — recompute
# ===========================================================================

def verify_project_c(results_dir: Path | None = None) -> list[CheckResult]:
    """
    Load the saved CSVs from either results_dir (Phase 2) or original locations.
    Does NOT require raw MIMIC-CXR images or a GPU.
    """
    results: list[CheckResult] = []

    # --- Resolve artifact paths ---
    def _pick(filename: str, original: Path) -> Path:
        if results_dir:
            candidate = results_dir / filename
            if candidate.exists():
                return candidate
        return original

    # UNIFIED-TREE-AWARE: try unified/project_c/ subdirs before fallback
    def _pick(filename: str, original: Path, subdir: str = "") -> Path:
        if results_dir:
            # unified tree layout
            candidate = results_dir / "project_c" / subdir / filename if subdir else results_dir / "project_c" / filename
            if candidate.exists():
                return candidate
            # flat Phase 2 override
            candidate = results_dir / filename
            if candidate.exists():
                return candidate
        return original

    probs_csv    = _pick("test_scan_probs.csv",                   MC.C_TEST_PROBS_CSV,          "predictions")
    d2n_csv      = _pick("disease_to_normal.csv",                 MC.C_PROG_D2N_CSV,            "progression")
    n2d_csv      = _pick("normal_to_disease.csv",                 MC.C_PROG_N2D_CSV,            "progression")
    fluct_csv    = _pick("fluctuating.csv",                       MC.C_PROG_FLUCT_CSV,          "progression")
    agree_csv    = _pick("progression_agreement_summary.csv",     MC.C_AGREEMENT_SUMMARY_CSV,   "agreement")
    ckpt_path    = MC.CKPT_C

    diseases = MC.PROJECT_C_DISEASES

    # -----------------------------------------------------------------------
    # Checkpoint sanity
    # -----------------------------------------------------------------------
    if not ckpt_path.exists():
        results.append(check("project_c", "checkpoint_size_mb", None))
    else:
        size_mb = round(ckpt_path.stat().st_size / 1e6, 1)
        results.append(check("project_c", "checkpoint_size_mb", size_mb))

    # -----------------------------------------------------------------------
    # Row count
    # -----------------------------------------------------------------------
    if not probs_csv.exists():
        results.append(check("project_c", "test_scan_probs_rows", None))
        # All AUROC metrics SKIPPED too
        for m in ["macro_auroc"] + [f"auroc_{d}" for d in diseases]:
            results.append(check("project_c", m, None))
    else:
        df = pd.read_csv(probs_csv)
        results.append(check("project_c", "test_scan_probs_rows", len(df)))

        # -------------------------------------------------------------------
        # Per-disease AUROC  (eval mask: label != -1)
        # -------------------------------------------------------------------
        per_auroc: dict[str, float] = {}

        for d in diseases:
            label_col = d
            prob_col  = f"{d}_prob"

            if label_col not in df.columns or prob_col not in df.columns:
                results.append(check("project_c", f"auroc_{d}", None))
                continue

            y = pd.to_numeric(df[label_col], errors="coerce").values
            p = pd.to_numeric(df[prob_col],  errors="coerce").values

            # Apply uncertain mask
            mask = y != MC.C_LABEL_UNCERTAIN
            y_m, p_m = y[mask], p[mask]

            try:
                auc = float(roc_auc_score(y_m, p_m))
                per_auroc[d] = auc
                results.append(check("project_c", f"auroc_{d}", round(auc, 4)))
            except Exception as exc:
                results.append(check("project_c", f"auroc_{d}", None))

        # Macro AUROC
        if per_auroc:
            macro = float(np.mean(list(per_auroc.values())))
            results.append(check("project_c", "macro_auroc", round(macro, 4)))
        else:
            results.append(check("project_c", "macro_auroc", None))

    # -----------------------------------------------------------------------
    # Progression totals
    # -----------------------------------------------------------------------
    def _count_csv(path: Path, metric: str) -> None:
        if not path.exists():
            results.append(check("project_c", metric, None))
        else:
            results.append(check("project_c", metric, len(pd.read_csv(path))))

    _count_csv(d2n_csv,   "disease_to_normal_total")
    _count_csv(n2d_csv,   "normal_to_disease_total")
    _count_csv(fluct_csv, "fluctuating_total")

    # Per-disease D2N and N2D counts
    def _per_disease_counts(path: Path, prefix: str) -> None:
        if not path.exists():
            for d in diseases:
                results.append(check("project_c", f"{prefix}_{d}", None))
            return
        df_prog = pd.read_csv(path)
        vc = df_prog["disease"].value_counts().to_dict()
        for d in diseases:
            results.append(check("project_c", f"{prefix}_{d}", int(vc.get(d, 0))))

    _per_disease_counts(d2n_csv, "d2n")
    _per_disease_counts(n2d_csv, "n2d")

    # -----------------------------------------------------------------------
    # Agreement F1 per disease
    # -----------------------------------------------------------------------
    if not agree_csv.exists():
        for d in diseases:
            results.append(check("project_c", f"agreement_{d}_f1", None))
    else:
        ag = pd.read_csv(agree_csv)
        ag_map = dict(zip(ag["disease"], ag["f1_resolve"]))
        for d in diseases:
            val = ag_map.get(d, None)
            if val is None:
                results.append(check("project_c", f"agreement_{d}_f1", None))
            else:
                results.append(check("project_c", f"agreement_{d}_f1", round(float(val), 3)))

    return results


# ===========================================================================
# Public API
# ===========================================================================

def run_all(
    projects: list[str] | None = None,
    results_dirs: dict[str, Path] | None = None,
) -> list[CheckResult]:
    """
    Run verification for the requested projects.

    Parameters
    ----------
    projects : list of "a", "b", "c"  (default: all three)
    results_dirs : optional dict {"a": Path, "b": Path, "c": Path}
                   pointing to freshly computed output directories.
                   None entries fall back to the original saved-artifact locations.
    """
    if projects is None:
        projects = ["a", "b", "c"]

    results_dirs = results_dirs or {}
    all_results: list[CheckResult] = []

    if "a" in projects:
        all_results.extend(verify_project_a(results_dirs.get("a")))
    if "b" in projects:
        all_results.extend(verify_project_b(results_dirs.get("b")))
    if "c" in projects:
        all_results.extend(verify_project_c(results_dirs.get("c")))

    return all_results


# ===========================================================================
# Formatting helpers (used by run_verification.py)
# ===========================================================================

def _fmt_target(r: CheckResult) -> str:
    if r.target is None:
        return "—"
    if isinstance(r.target, float):
        return f"{r.target:.4f}"
    return str(r.target)


def _fmt_tol(r: CheckResult) -> str:
    if r.tolerance is None or r.tolerance == "exact":
        return str(r.tolerance) if r.tolerance else "—"
    return f"±{r.tolerance}"


def _fmt_actual(r: CheckResult) -> str:
    if r.actual is None:
        return "—"
    if isinstance(r.actual, float):
        return f"{r.actual:.4f}"
    return str(r.actual)


def format_table(results: list[CheckResult]) -> str:
    """Return a Markdown table string grouped by project."""
    lines: list[str] = []
    current_proj = None

    # header
    col_w = [35, 10, 8, 10, 12]
    header = (
        f"| {'Metric':<{col_w[0]}} | {'Target':>{col_w[1]}} | "
        f"{'Tol':>{col_w[2]}} | {'Actual':>{col_w[3]}} | {'Status':<{col_w[4]}} |"
    )
    sep = (
        f"|{'-'*(col_w[0]+2)}|{'-'*(col_w[1]+2)}|"
        f"{'-'*(col_w[2]+2)}|{'-'*(col_w[3]+2)}|{'-'*(col_w[4]+2)}|"
    )

    for r in results:
        if r.project != current_proj:
            current_proj = r.project
            label = {
                "project_a": "PROJECT A — 4-class COVID classifier",
                "project_b": "PROJECT B — Binary Pneumonia + Longitudinal",
                "project_c": "PROJECT C — 8-disease MIMIC-CXR Multi-label (MAIN THESIS)",
            }.get(r.project, r.project.upper())
            lines += ["", f"### {label}", "", header, sep]

        marker = r.marker
        status_str = f"{marker} {r.status}"
        lines.append(
            f"| {r.metric:<{col_w[0]}} | {_fmt_target(r):>{col_w[1]}} | "
            f"{_fmt_tol(r):>{col_w[2]}} | {_fmt_actual(r):>{col_w[3]}} | "
            f"{status_str:<{col_w[4]}} |"
        )

    return "\n".join(lines)


def format_summary(results: list[CheckResult]) -> str:
    """Return the SUMMARY block."""
    counts = {"PASS": 0, "FAIL": 0, "UNVERIFIED": 0, "SKIPPED": 0}
    failures: list[CheckResult] = []
    skipped_required: list[CheckResult] = []

    for r in results:
        counts[r.status] += 1
        if r.status == "FAIL":
            failures.append(r)
        if r.status == "SKIPPED":
            # UNVERIFIED (establish) items are never retrain triggers; SKIPPED are.
            skipped_required.append(r)

    retrain_needed = bool(failures or skipped_required)
    verdict = "YES — see FAIL/SKIPPED items below." if retrain_needed else (
        "NO — all verifiable targets PASS from saved artifacts. "
        "Recompute is sufficient; no retraining required."
    )

    lines = [
        "",
        "## SUMMARY",
        "",
        f"| Status      | Count |",
        f"|-------------|-------|",
        f"| PASS        | {counts['PASS']:5d} |",
        f"| FAIL        | {counts['FAIL']:5d} |",
        f"| UNVERIFIED  | {counts['UNVERIFIED']:5d} |",
        f"| SKIPPED     | {counts['SKIPPED']:5d} |",
        f"| **TOTAL**   | {sum(counts.values()):5d} |",
        "",
        f"**Retrain needed?** {verdict}",
    ]

    if failures:
        lines += ["", "### FAIL items"]
        for r in failures:
            lines.append(
                f"- **{r.project}.{r.metric}**: "
                f"actual={_fmt_actual(r)}, target={_fmt_target(r)} ±{r.tolerance}"
            )
            if r.hint:
                lines.append(f"  > Hint: {r.hint}")

    if skipped_required:
        lines += ["", "### SKIPPED items (missing artifact)"]
        for r in skipped_required:
            lines.append(f"- **{r.project}.{r.metric}**: required file not found.")
            if r.hint:
                lines.append(f"  > Hint: {r.hint}")

    return "\n".join(lines)


def to_csv_rows(results: list[CheckResult]) -> list[dict]:
    return [
        {
            "project":   r.project,
            "metric":    r.metric,
            "target":    r.target,
            "tolerance": r.tolerance,
            "actual":    r.actual,
            "status":    r.status,
            "note":      r.note,
        }
        for r in results
    ]
