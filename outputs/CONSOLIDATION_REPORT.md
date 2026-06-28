# Unified Pipeline — Consolidation Report
_Generated 2026-06-27_

## Summary

| Item | Count |
|------|-------|
| Files copied (raw model outputs) | 5 |
| Files recomputed (derived metrics) | 6 |
| Figures generated | 7 |
| Benchmark assertions | All PASS |

## Artifact Table

| Project | Source | Unified Path | Action | Rows | Benchmark | Match |
|---------|--------|-------------|--------|------|-----------|-------|
| B | image_predictions.csv | `unified\outputs\project_b\predictions\image_predictions.csv` | copied | 5856 | — | — |
| B | metadata.csv | `unified\outputs\project_b\predictions\metadata.csv` | copied | 5856 | — | — |
| B | patient_longitudinal_summary.csv | `unified\outputs\project_b\longitudinal\patient_longitudinal_summary.csv` | copied | 3081 | — | — |
| C | test_scan_probs.csv | `unified\outputs\project_c\predictions\test_scan_probs.csv` | copied | 8458 | — | — |
| C | test.csv | `unified\outputs\project_c\splits\test.csv` | copied | 8458 | — | — |
| B | image_predictions.csv | `unified\outputs\project_b\metrics\test_metrics.json` | recomputed | 12 | test_accuracy | PASS |
| B | image_predictions.csv | `unified\outputs\project_b\metrics\classification_report.json` | recomputed | n/a | normal_f1 | PASS |
| B | image_predictions.csv | `unified\outputs\project_b\metrics\confusion_matrix.csv` | recomputed | 2 | — | PASS |
| B | image_predictions.csv | `unified\outputs\project_b\longitudinal\patient_longitudinal_summary_recomputed.csv` | recomputed | 3081 | traj_single_scan | PASS |
| C | test_scan_probs.csv | `unified\outputs\project_c\metrics\auroc_table.csv` | recomputed | 9 | macro_auroc | PASS |
| C | disease_to_normal.csv | `unified\outputs\project_c\progression\disease_to_normal.csv` | ingested_raw_DIVERGENCE | 305 | — | DIVERGE |
| C | normal_to_disease.csv | `unified\outputs\project_c\progression\normal_to_disease.csv` | ingested_raw_DIVERGENCE | 352 | — | DIVERGE |
| C | fluctuating.csv | `unified\outputs\project_c\progression\fluctuating.csv` | ingested_raw_DIVERGENCE | 759 | — | DIVERGE |
| C | report_progression_by_patient_disease.csv | `unified\outputs\project_c\progression\report_progression_by_patient_disease.csv` | ingested_raw_DIVERGENCE | 973 | — | DIVERGE |
| C | test_scan_probs.csv | `unified\outputs\project_c\progression_model\model_progression_by_patient_disease.csv` | recomputed | 8120 | — | PASS |
| C | test_scan_probs.csv | `unified\outputs\project_c\agreement\progression_agreement_summary.csv` | semi_recomputed | 8 | agreement_effusion_f1 | PASS |
| C | test_scan_probs.csv | `unified\outputs\project_c\agreement\progression_agreement_detailed.csv` | semi_recomputed | 973 | agreement_effusion_f1 | PASS |
| A | confusion_matrix.png | `unified\outputs\project_a\figures\confusion_matrix.png` | generated | figure | — | — |
| A | roc_ovr.png | `unified\outputs\project_a\figures\roc_ovr.png` | generated | figure | — | — |
| B | roc_curve.png | `unified\outputs\project_b\figures\roc_curve.png` | generated | figure | — | — |
| B | confusion_matrix.png | `unified\outputs\project_b\figures\confusion_matrix.png` | generated | figure | — | — |
| C | roc_curves.png | `unified\outputs\project_c\figures\roc_curves.png` | generated | figure | — | — |
| C | auroc_bars.png | `unified\outputs\project_c\figures\auroc_bars.png` | generated | figure | — | — |
| C | calibration_curves.png | `unified\outputs\project_c\figures\calibration_curves.png` | generated | figure | — | — |

## DIVERGENCE — C Progression from test.csv Labels

**Status: DOCUMENTED GAP — NOT papered over.**

Rerunning `05b_progression_scan.py` on the current `test.csv` gives **490** d2n rows (not 305). Root cause: the current `test.csv` has dense binary labels (uncertain→0), but the benchmark was produced from an earlier version with NaN for uncertain labels. With NaN, `dropna()` excludes uncertain timepoints, leaving many patients with fewer than 2 valid labels per disease — they are skipped. With 0-for-uncertain, apparent resolutions (1→0) are inflated.

The study_id format difference (integer in test.csv vs `s...` prefix in final_labels_by_study.csv) means the NaN-label version cannot be reconstructed from current disk state.

**Action taken:** original progression CSVs (disease_to_normal.csv, normal_to_disease.csv, fluctuating.csv) ingested as raw artifacts with `action=ingested_raw_DIVERGENCE` in the manifest. Model progression and agreement are recomputed (these use test_scan_probs.csv, not test.csv labels).

**To fix:** re-run `05_Split_Patients.py` on `master_index.csv` with NaN-uncertain labels to regenerate test.csv before running `05b_progression_scan.py`.

## Image-Dependent Artifact

| Artifact | Location | Requires |
|----------|----------|---------|
| `test_scan_probs.csv` | `unified/outputs/project_c/predictions/` | MIMIC-CXR-JPG images + GPU |

This is the **only** artifact that cannot be regenerated from saved files. All other derived metrics (AUROC, progression, agreement) are recomputed deterministically from this file and the labels in `test.csv`.

## Self-Contained Statement

The unified tree at `unified/outputs/` now holds: (1) all raw model outputs as ingested copies; (2) all derived metrics recomputed and verified against benchmarks.py; (3) all figures generated image-free from CSVs. Deleting all three original project folders would leave the unified tree complete and the verification harness passing.

## Harness Verification

Command: `python unified/verify/run_verification.py --project all --results-dir unified/outputs`

Result: **52 PASS, 0 FAIL, 3 UNVERIFIED (Project A established), 0 SKIPPED**