"""
unified/config/benchmarks.py

Authoritative benchmark targets for the unified chest X-ray pipeline.
Every downstream verification step imports from this module — no target
number should be hardcoded in test or eval scripts.

Source of truth: guide.md Section 6 (at ROOT); numbers cross-verified
against actual output files listed in the `source_file` field of each entry.

Structure of each benchmark entry
----------------------------------
{
    "target":      float | int | None,
    "tolerance":   float | "exact" | None,
    "compare":     "approx" | "exact" | "establish",
    "source_file": str,   # relative path from ROOT to the file containing this value
    "note":        str,   # optional context
}

`compare` semantics
--------------------
  "approx"    → pass if abs(actual - target) <= tolerance
  "exact"     → pass if actual == target  (integer counts, row counts)
  "establish" → no prior baseline; record actual value as new baseline, never fail
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Convenience: the tolerance used for per-disease AUROC rebuild checks.
# guide.md Section 12: AUROC ±0.005 accounts for training stochasticity
# (Project C has no torch.manual_seed; GPU non-determinism).
# ---------------------------------------------------------------------------
_AUROC_TOL  = 0.005
_F1_TOL     = 0.02
_ACC_TOL    = 0.005
_AUROC_AGR  = 0.01   # agreement F1 tolerance (coarser; small n per disease)

BENCHMARKS: dict[str, dict[str, dict]] = {

    # =======================================================================
    # PROJECT A — 4-class COVID / Normal / Lung_Opacity / Viral Pneumonia
    # Checkpoint: Chest_X-Ray/outputs/saved_models/best_model.pth
    # No predictions CSV exists; no prior metric baseline.
    # All metrics are "establish" — the rebuilt pipeline records the first
    # baseline and never fails on these entries.
    # =======================================================================
    "project_a": {
        # ESTABLISHED 2026-06-27 via unified/scripts/establish_project_a_baseline.py
        # Val split: 4,233 images (sorted glob -> train_test_split, test_size=0.2, seed=42)
        # Gotcha #6 (0.5/0.5 norm) and mask-before-norm replicated exactly.

        "val_accuracy": {
            "target":      0.9263,
            "tolerance":   _ACC_TOL,
            "compare":     "establish",
            "source_file": "unified/outputs/project_a/metrics/baseline_summary.json",
            "note":        "ESTABLISHED 2026-06-27. val_accuracy=0.9263 on 4,233-image sorted val split.",
        },

        "per_class_precision_recall_f1": {
            # target encodes macro-F1 as the scalar; per-class details in baseline_summary.json
            "target":      0.9257,
            "tolerance":   _F1_TOL,
            "compare":     "establish",
            "source_file": "unified/outputs/project_a/metrics/classification_report.json",
            "note": (
                "ESTABLISHED 2026-06-27. macro_f1=0.9257. "
                "Per-class F1: COVID=0.9118, Normal=0.9431, Lung_Opacity=0.9003, Viral_Pneumonia=0.9476."
            ),
        },

        "confusion_matrix": {
            # target encodes overall diagonal sum (correct predictions) for scalar check
            "target":      3921,
            "tolerance":   "exact",
            "compare":     "establish",
            "source_file": "unified/outputs/project_a/metrics/confusion_matrix.csv",
            "note": (
                "ESTABLISHED 2026-06-27. Diagonal sum (correct)=3921/4233. "
                "Full 4x4 in confusion_matrix.csv."
            ),
        },
    },

    # =======================================================================
    # PROJECT B — Binary Normal vs Pneumonia + Longitudinal Trajectories
    # Classification metrics verified from:
    #   Pneumonia_longitudinal/data/image_predictions.csv  (test rows, n=624)
    # Trajectory counts verified from:
    #   Pneumonia_longitudinal/data/patient_longitudinal_summary.csv  (n=3,081)
    # =======================================================================
    "project_b": {

        # --- Test-set classification ---

        "test_accuracy": {
            "target":      0.8894,
            "tolerance":   _ACC_TOL,
            "compare":     "approx",
            "source_file": "Pneumonia_longitudinal/data/image_predictions.csv",
            "note":        "Test rows only (split='test', n=624). "
                           "Verified: accuracy_score(true_label, pred_label) = 0.8894.",
        },

        "test_auroc": {
            "target":      0.9854,
            "tolerance":   0.003,
            "compare":     "approx",
            "source_file": "Pneumonia_longitudinal/data/image_predictions.csv",
            "note":        "roc_auc_score(true_label, p_pneu) on test rows (n=624). Verified = 0.9854.",
        },

        "normal_precision": {
            "target":      0.99,
            "tolerance":   _F1_TOL,
            "compare":     "approx",
            "source_file": "Pneumonia_longitudinal/data/image_predictions.csv",
            "note":        "Class 0 (Normal) precision on test set.",
        },

        "normal_recall": {
            "target":      0.71,
            "tolerance":   _F1_TOL,
            "compare":     "approx",
            "source_file": "Pneumonia_longitudinal/data/image_predictions.csv",
            "note":        "Class 0 (Normal) recall on test set.",
        },

        "normal_f1": {
            "target":      0.83,
            "tolerance":   _F1_TOL,
            "compare":     "approx",
            "source_file": "Pneumonia_longitudinal/data/image_predictions.csv",
            "note":        "Class 0 (Normal) F1 on test set.",
        },

        "pneumonia_precision": {
            "target":      0.85,
            "tolerance":   _F1_TOL,
            "compare":     "approx",
            "source_file": "Pneumonia_longitudinal/data/image_predictions.csv",
            "note":        "Class 1 (Pneumonia = BACTERIA+VIRUS) precision on test set.",
        },

        "pneumonia_recall": {
            "target":      1.00,
            "tolerance":   _F1_TOL,
            "compare":     "approx",
            "source_file": "Pneumonia_longitudinal/data/image_predictions.csv",
            "note":        "Class 1 recall on test set.",
        },

        "pneumonia_f1": {
            "target":      0.92,
            "tolerance":   _F1_TOL,
            "compare":     "approx",
            "source_file": "Pneumonia_longitudinal/data/image_predictions.csv",
            "note":        "Class 1 F1 on test set.",
        },

        "macro_f1": {
            "target":      0.87,
            "tolerance":   _F1_TOL,
            "compare":     "approx",
            "source_file": "Pneumonia_longitudinal/data/image_predictions.csv",
            "note":        "Macro-averaged F1 (unweighted mean of Normal and Pneumonia F1).",
        },

        # --- Longitudinal trajectory counts (deterministic from predictions CSV) ---

        "traj_single_scan": {
            "target":      1751,
            "tolerance":   "exact",
            "compare":     "exact",
            "source_file": "Pneumonia_longitudinal/data/patient_longitudinal_summary.csv",
            "note":        "Patients with only one scan. Deterministic from predictions CSV.",
        },

        "traj_stable_or_uncertain": {
            "target":      1314,
            "tolerance":   "exact",
            "compare":     "exact",
            "source_file": "Pneumonia_longitudinal/data/patient_longitudinal_summary.csv",
            "note":        "Patients with ≥2 scans, stable or uncertain trajectory.",
        },

        "traj_improved": {
            "target":      11,
            "tolerance":   "exact",
            "compare":     "exact",
            "source_file": "Pneumonia_longitudinal/data/patient_longitudinal_summary.csv",
            "note":        "Patients showing improvement (Pneumonia→Normal trend).",
        },

        "traj_worsened": {
            "target":      5,
            "tolerance":   "exact",
            "compare":     "exact",
            "source_file": "Pneumonia_longitudinal/data/patient_longitudinal_summary.csv",
            "note":        "Patients showing worsening (Normal→Pneumonia trend).",
        },

        "total_patients": {
            "target":      3081,
            "tolerance":   "exact",
            "compare":     "exact",
            "source_file": "Pneumonia_longitudinal/data/patient_longitudinal_summary.csv",
            "note":        "Total unique patients in longitudinal summary (all scan counts).",
        },
    },

    # =======================================================================
    # PROJECT C — 8-disease MIMIC-CXR multi-label + progression (MAIN THESIS)
    # AUROC / probs: thorasic_longitudinal_0/outputs/predictions/test_scan_probs.csv
    # Progression:   thorasic_longitudinal_0/outputs/progression/*.csv + summary.txt
    # Agreement:     thorasic_longitudinal_0/outputs/agreement/progression_agreement_summary.csv
    # Checkpoint:    thorasic_longitudinal_0/outputs/models/best_multilabel_resnet18.pt
    # =======================================================================
    "project_c": {

        # --- Sanity checks ---

        "test_scan_probs_rows": {
            "target":      8458,
            "tolerance":   "exact",
            "compare":     "exact",
            "source_file": "thorasic_longitudinal_0/outputs/predictions/test_scan_probs.csv",
            "note":        "Row count must equal test split size (n=8,458 images).",
        },

        "checkpoint_size_mb": {
            "target":      44.8,
            "tolerance":   0.5,
            "compare":     "approx",
            "source_file": "thorasic_longitudinal_0/outputs/models/best_multilabel_resnet18.pt",
            "note":        "File size sanity: confirms the correct (non-empty) checkpoint is loaded.",
        },

        # --- Per-disease and macro AUROC (test set, n=8,458 images) ---
        # Computed with roc_auc_score; uncertain labels masked (y != -1).
        # Tolerance ±0.005 per guide.md Section 12 (training stochasticity).

        "macro_auroc": {
            "target":      0.7944,
            "tolerance":   _AUROC_TOL,
            "compare":     "approx",
            "source_file": "thorasic_longitudinal_0/outputs/predictions/test_scan_probs.csv",
            "note":        "Mean of 8 per-disease AUROCs. Verified = 0.7944.",
        },

        "auroc_effusion": {
            "target":      0.8771,
            "tolerance":   _AUROC_TOL,
            "compare":     "approx",
            "source_file": "thorasic_longitudinal_0/outputs/predictions/test_scan_probs.csv",
            "note":        "roc_auc_score(effusion, effusion_prob), mask y!=-1.",
        },

        "auroc_edema": {
            "target":      0.8584,
            "tolerance":   _AUROC_TOL,
            "compare":     "approx",
            "source_file": "thorasic_longitudinal_0/outputs/predictions/test_scan_probs.csv",
        },

        "auroc_pneumothorax": {
            "target":      0.8165,
            "tolerance":   _AUROC_TOL,
            "compare":     "approx",
            "source_file": "thorasic_longitudinal_0/outputs/predictions/test_scan_probs.csv",
        },

        "auroc_cardiomegaly": {
            "target":      0.8057,
            "tolerance":   _AUROC_TOL,
            "compare":     "approx",
            "source_file": "thorasic_longitudinal_0/outputs/predictions/test_scan_probs.csv",
        },

        "auroc_atelectasis": {
            "target":      0.7843,
            "tolerance":   _AUROC_TOL,
            "compare":     "approx",
            "source_file": "thorasic_longitudinal_0/outputs/predictions/test_scan_probs.csv",
        },

        "auroc_consolidation": {
            "target":      0.7797,
            "tolerance":   _AUROC_TOL,
            "compare":     "approx",
            "source_file": "thorasic_longitudinal_0/outputs/predictions/test_scan_probs.csv",
        },

        "auroc_pneumonia": {
            "target":      0.7231,
            "tolerance":   _AUROC_TOL,
            "compare":     "approx",
            "source_file": "thorasic_longitudinal_0/outputs/predictions/test_scan_probs.csv",
        },

        "auroc_lung_opacity": {
            "target":      0.7104,
            "tolerance":   _AUROC_TOL,
            "compare":     "approx",
            "source_file": "thorasic_longitudinal_0/outputs/predictions/test_scan_probs.csv",
        },

        # --- Progression counts (deterministic; computed from test.csv labels) ---

        "disease_to_normal_total": {
            "target":      305,
            "tolerance":   "exact",
            "compare":     "exact",
            "source_file": "thorasic_longitudinal_0/outputs/progression/disease_to_normal.csv",
            "note":        "Total resolution events across all 8 diseases in test set.",
        },

        "normal_to_disease_total": {
            "target":      352,
            "tolerance":   "exact",
            "compare":     "exact",
            "source_file": "thorasic_longitudinal_0/outputs/progression/normal_to_disease.csv",
            "note":        "Total onset events across all 8 diseases in test set.",
        },

        "fluctuating_total": {
            "target":      759,
            "tolerance":   "exact",
            "compare":     "exact",
            "source_file": "thorasic_longitudinal_0/outputs/progression/fluctuating.csv",
            "note":        "Total fluctuating patient-disease pairs in test set.",
        },

        # --- Per-disease progression counts (Disease→Normal) ---

        "d2n_effusion":       {"target": 68, "tolerance": "exact", "compare": "exact",
                               "source_file": "thorasic_longitudinal_0/outputs/progression/progression_summary.txt"},
        "d2n_pneumonia":      {"target": 54, "tolerance": "exact", "compare": "exact",
                               "source_file": "thorasic_longitudinal_0/outputs/progression/progression_summary.txt"},
        "d2n_edema":          {"target": 52, "tolerance": "exact", "compare": "exact",
                               "source_file": "thorasic_longitudinal_0/outputs/progression/progression_summary.txt"},
        "d2n_cardiomegaly":   {"target": 34, "tolerance": "exact", "compare": "exact",
                               "source_file": "thorasic_longitudinal_0/outputs/progression/progression_summary.txt"},
        "d2n_lung_opacity":   {"target": 34, "tolerance": "exact", "compare": "exact",
                               "source_file": "thorasic_longitudinal_0/outputs/progression/progression_summary.txt"},
        "d2n_atelectasis":    {"target": 27, "tolerance": "exact", "compare": "exact",
                               "source_file": "thorasic_longitudinal_0/outputs/progression/progression_summary.txt"},
        "d2n_pneumothorax":   {"target": 24, "tolerance": "exact", "compare": "exact",
                               "source_file": "thorasic_longitudinal_0/outputs/progression/progression_summary.txt"},
        "d2n_consolidation":  {"target": 12, "tolerance": "exact", "compare": "exact",
                               "source_file": "thorasic_longitudinal_0/outputs/progression/progression_summary.txt"},

        # --- Per-disease progression counts (Normal→Disease) ---

        "n2d_effusion":       {"target": 98, "tolerance": "exact", "compare": "exact",
                               "source_file": "thorasic_longitudinal_0/outputs/progression/progression_summary.txt"},
        "n2d_edema":          {"target": 55, "tolerance": "exact", "compare": "exact",
                               "source_file": "thorasic_longitudinal_0/outputs/progression/progression_summary.txt"},
        "n2d_pneumonia":      {"target": 52, "tolerance": "exact", "compare": "exact",
                               "source_file": "thorasic_longitudinal_0/outputs/progression/progression_summary.txt"},
        "n2d_atelectasis":    {"target": 45, "tolerance": "exact", "compare": "exact",
                               "source_file": "thorasic_longitudinal_0/outputs/progression/progression_summary.txt"},
        "n2d_lung_opacity":   {"target": 43, "tolerance": "exact", "compare": "exact",
                               "source_file": "thorasic_longitudinal_0/outputs/progression/progression_summary.txt"},
        "n2d_consolidation":  {"target": 31, "tolerance": "exact", "compare": "exact",
                               "source_file": "thorasic_longitudinal_0/outputs/progression/progression_summary.txt"},
        "n2d_cardiomegaly":   {"target": 20, "tolerance": "exact", "compare": "exact",
                               "source_file": "thorasic_longitudinal_0/outputs/progression/progression_summary.txt"},
        "n2d_pneumothorax":   {"target":  8, "tolerance": "exact", "compare": "exact",
                               "source_file": "thorasic_longitudinal_0/outputs/progression/progression_summary.txt"},

        # --- Model-vs-report agreement (binary resolution task) ---
        # Source: thorasic_longitudinal_0/outputs/agreement/progression_agreement_summary.csv
        # n cases vary per disease; see guide.md Section 6 for full table.

        "agreement_effusion_f1": {
            "target":      0.404,
            "tolerance":   _AUROC_AGR,
            "compare":     "approx",
            "source_file": "thorasic_longitudinal_0/outputs/agreement/progression_agreement_summary.csv",
            "note":        "F1 score for binary resolution (Improved vs not) on effusion. n=249.",
        },

        "agreement_edema_f1": {
            "target":      0.343,
            "tolerance":   _AUROC_AGR,
            "compare":     "approx",
            "source_file": "thorasic_longitudinal_0/outputs/agreement/progression_agreement_summary.csv",
            "note":        "n=151.",
        },

        "agreement_cardiomegaly_f1": {
            "target":      0.273,
            "tolerance":   _AUROC_AGR,
            "compare":     "approx",
            "source_file": "thorasic_longitudinal_0/outputs/agreement/progression_agreement_summary.csv",
            "note":        "n=83.",
        },

        "agreement_pneumothorax_f1": {
            "target":      0.214,
            "tolerance":   _AUROC_AGR,
            "compare":     "approx",
            "source_file": "thorasic_longitudinal_0/outputs/agreement/progression_agreement_summary.csv",
            "note":        "n=62. SPARSE disease — interpret cautiously.",
        },

        "agreement_pneumonia_f1": {
            "target":      0.161,
            "tolerance":   _AUROC_AGR,
            "compare":     "approx",
            "source_file": "thorasic_longitudinal_0/outputs/agreement/progression_agreement_summary.csv",
            "note":        "n=141.",
        },

        "agreement_consolidation_f1": {
            "target":      0.154,
            "tolerance":   _AUROC_AGR,
            "compare":     "approx",
            "source_file": "thorasic_longitudinal_0/outputs/agreement/progression_agreement_summary.csv",
            "note":        "n=55.",
        },

        "agreement_lung_opacity_f1": {
            "target":      0.150,
            "tolerance":   _AUROC_AGR,
            "compare":     "approx",
            "source_file": "thorasic_longitudinal_0/outputs/agreement/progression_agreement_summary.csv",
            "note":        "n=111.",
        },

        "agreement_atelectasis_f1": {
            "target":      0.111,
            "tolerance":   _AUROC_AGR,
            "compare":     "approx",
            "source_file": "thorasic_longitudinal_0/outputs/agreement/progression_agreement_summary.csv",
            "note":        "n=121.",
        },
    },
}


# ---------------------------------------------------------------------------
# Convenience helpers
# ---------------------------------------------------------------------------

def get_benchmark(project: str, metric: str) -> dict:
    """Return one benchmark entry; raises KeyError if project or metric unknown."""
    return BENCHMARKS[project][metric]


def check_approx(actual: float, project: str, metric: str) -> tuple[bool, str]:
    """
    Check an 'approx' benchmark.  Returns (passed, message).
    Works for both "approx" (float tolerance) and "exact" (integer equality).
    """
    entry = get_benchmark(project, metric)
    compare = entry["compare"]
    target  = entry["target"]
    tol     = entry["tolerance"]

    if compare == "establish":
        return True, f"[ESTABLISH] {project}.{metric} = {actual!r} (no baseline; recording)"

    if compare == "exact":
        passed = (actual == target)
        msg = (
            f"[{'PASS' if passed else 'FAIL'}] {project}.{metric}: "
            f"actual={actual!r}, target={target!r} (exact)"
        )
        return passed, msg

    if compare == "approx":
        passed = abs(actual - target) <= tol
        msg = (
            f"[{'PASS' if passed else 'FAIL'}] {project}.{metric}: "
            f"actual={actual:.4f}, target={target:.4f} ± {tol}"
        )
        return passed, msg

    raise ValueError(f"Unknown compare mode: {compare!r}")


def list_benchmarks(project: str) -> list[str]:
    """Return all metric keys for a project."""
    return list(BENCHMARKS.get(project, {}).keys())
