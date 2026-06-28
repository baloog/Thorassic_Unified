r"""
unified/config/master_config.py

Single source of truth for the unified chest X-ray pipeline.
Every path, hyperparameter, disease list, label encoding, split rule, and
gotcha flag is encoded here. No downstream script should hardcode any of these.

Source of truth: guide.md (at ROOT) and report.md (at ROOT).
All values were pulled from guide.md Section 2-10 and cross-checked against
the actual project files and audit results in report.md.

Gotchas encoded (numbered as in guide.md Appendix):
  #2  Windows-absolute F:\... paths in CSVs -> translate_path() helper
  #6  Project A uses non-ImageNet normalization (mean=0.5/std=0.5) -- do NOT change
  #7  Project C has no torch.manual_seed in training -- AUROC tolerance +-0.005
  #12 Project C AdamW weight_decay uses PyTorch default (0.01) -- do NOT override
"""

import os
import platform
from pathlib import Path, PureWindowsPath

# ---------------------------------------------------------------------------
# ROOT — resolved dynamically so the repo is portable.
# unified/config/master_config.py → parents[0]=config, [1]=unified, [2]=ROOT
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# GOTCHA #2 — Windows-absolute path translation
# All image_path values stored in the project CSVs are Windows absolute paths
# of the form  F:\Datasets\...  (backslash, Windows drive letter).
# On a different drive or OS, set WINDOWS_DRIVE_ROOT to the replacement prefix.
# Default: "F:\" — no-op on Windows with images at the original location.
# Override via environment variable UNIFIED_WIN_DRIVE_ROOT, e.g.:
#   export UNIFIED_WIN_DRIVE_ROOT="/mnt/f"      # Linux with F: mounted at /mnt/f
#   set UNIFIED_WIN_DRIVE_ROOT=D:\              # Windows, different drive
# ---------------------------------------------------------------------------
_WIN_DRIVE_ROOT_DEFAULT = r"F:\ ".strip()   # "F:\" — stripped to avoid trailing space
WINDOWS_DRIVE_ROOT: str = os.environ.get("UNIFIED_WIN_DRIVE_ROOT", _WIN_DRIVE_ROOT_DEFAULT)


def translate_path(win_path: str) -> Path:
    """
    Convert a Windows-absolute path from a CSV (e.g. F:\\Datasets\\...)
    to a Path on the current OS / drive.

    On a native Windows machine with images at F:\\, this is a no-op.
    Set the UNIFIED_WIN_DRIVE_ROOT environment variable to remap the drive root.

    Examples
    --------
    UNIFIED_WIN_DRIVE_ROOT not set (Windows, F:\\):
        translate_path(r"F:\\Datasets\\foo\\bar.jpg")
        -> Path("F:/Datasets/foo/bar.jpg")

    UNIFIED_WIN_DRIVE_ROOT="/mnt/f" (Linux):
        translate_path(r"F:\\Datasets\\foo\\bar.jpg")
        -> Path("/mnt/f/Datasets/foo/bar.jpg")
    """
    # Normalise separators — PureWindowsPath handles both / and \
    p = PureWindowsPath(str(win_path))
    # p.parts[0] is the drive root, e.g. "F:\\"
    # p.parts[1:] is the rest of the path components
    rest = Path(*p.parts[1:]) if len(p.parts) > 1 else Path()
    return Path(WINDOWS_DRIVE_ROOT) / rest


# ===========================================================================
# 1. PROJECT SUBFOLDER PATHS
# ===========================================================================

PROJECT_A_DIR = ROOT / "Chest_X-Ray"
PROJECT_B_DIR = ROOT / "Pneumonia_longitudinal"
PROJECT_C_DIR = ROOT / "thorasic_longitudinal_0"

# ---------------------------------------------------------------------------
# 1a. Checkpoints (all ~44.8 MB ResNet18 state dicts)
# ---------------------------------------------------------------------------
CKPT_A = PROJECT_A_DIR / "outputs" / "saved_models" / "best_model.pth"
CKPT_B = PROJECT_B_DIR / "outputs" / "models"       / "best_model.pt"
CKPT_C = PROJECT_C_DIR / "outputs" / "models"       / "best_multilabel_resnet18.pt"
CKPT_C_SIZE_MB_EXPECTED = 44.8   # sanity check tolerance ±0.5 MB (see benchmarks.py)

# ---------------------------------------------------------------------------
# 1b. Dataset roots
# ---------------------------------------------------------------------------

# PROJECT A — ON DISK; 21,165 image+mask pairs confirmed by audit
DATASET_A_ROOT = PROJECT_A_DIR / "data"

# PROJECT B — NOT on disk; configure UNIFIED_WIN_DRIVE_ROOT if available
# Original Windows path: F:\Datasets\pneumonia_longitudinal\chest_xray
DATASET_B_ROOT_WIN = r"F:\Datasets\pneumonia_longitudinal\chest_xray"
DATASET_B_ROOT = translate_path(DATASET_B_ROOT_WIN)

# PROJECT C (MIMIC-CXR) — NOT on disk.
# IMPORTANT: guide.md Gotcha #1 / Appendix #1:
#   dataset_paths.txt says "mimic-cxr-jpg\files" but 06_add_image_paths.py
#   HARDCODES "official_data_iccv_final\files". All saved image_path values in
#   the CSVs use the hardcoded path. Use DATASET_C_IMAGES_ROOT below.
DATASET_C_IMAGES_ROOT_WIN = (
    r"F:\Datasets\mimic_cxr_dataset\mimic-cxr-dataset"
    r"\official_data_iccv_final\files"
)
DATASET_C_REPORTS_ROOT_WIN = (
    r"F:\Datasets\mimic_cxr_dataset\mimic-cxr-dataset"
    r"\mimic-cxr-reports\files"
)
DATASET_C_IMAGES_ROOT  = translate_path(DATASET_C_IMAGES_ROOT_WIN)
DATASET_C_REPORTS_ROOT = translate_path(DATASET_C_REPORTS_ROOT_WIN)

# MIMIC-CXR metadata CSV (PRESENT on disk)
DATASET_C_METADATA_CSV = PROJECT_C_DIR / "data" / "metadata" / "metadata.csv"

# ---------------------------------------------------------------------------
# 1c. Pre-built Project C derived artifacts (all PRESENT on disk)
# ---------------------------------------------------------------------------
C_LABELS_DIR        = PROJECT_C_DIR / "outputs" / "labels"
C_INDEX_DIR         = PROJECT_C_DIR / "outputs" / "index"
C_SPLITS_DIR        = PROJECT_C_DIR / "outputs" / "splits"
C_MODELS_DIR        = PROJECT_C_DIR / "outputs" / "models"
C_PREDICTIONS_DIR   = PROJECT_C_DIR / "outputs" / "predictions"
C_PROGRESSION_DIR   = PROJECT_C_DIR / "outputs" / "progression"
C_PROG_MODEL_DIR    = PROJECT_C_DIR / "outputs" / "progression_model"
C_AGREEMENT_DIR     = PROJECT_C_DIR / "outputs" / "agreement"
C_FIGURES_DIR       = PROJECT_C_DIR / "outputs" / "figures_true_resolution"

C_LABELS_RAW_CSV          = C_LABELS_DIR / "labels_by_study.csv"
C_LABELS_FILTERED_CSV     = C_LABELS_DIR / "final_labels_by_study.csv"
C_LABELS_DENSE_CSV        = C_LABELS_DIR / "final_labels_dense_by_study.csv"
C_DISEASE_FREQ_CSV        = C_LABELS_DIR / "disease_frequency.csv"
C_MASTER_INDEX_CSV        = C_INDEX_DIR  / "master_index.csv"
C_MASTER_INDEX_PATHS_CSV  = C_INDEX_DIR  / "master_index_with_paths.csv"
C_TRAIN_CSV               = C_SPLITS_DIR / "train.csv"
C_VAL_CSV                 = C_SPLITS_DIR / "val.csv"
C_TEST_CSV                = C_SPLITS_DIR / "test.csv"
C_TEST_PROBS_CSV          = C_PREDICTIONS_DIR / "test_scan_probs.csv"
C_PROG_D2N_CSV            = C_PROGRESSION_DIR / "disease_to_normal.csv"
C_PROG_N2D_CSV            = C_PROGRESSION_DIR / "normal_to_disease.csv"
C_PROG_FLUCT_CSV          = C_PROGRESSION_DIR / "fluctuating.csv"
C_PROG_SUMMARY_TXT        = C_PROGRESSION_DIR / "progression_summary.txt"
C_PROG_REPORT_CSV         = C_PROGRESSION_DIR / "report_progression_by_patient_disease.csv"
C_PROG_MODEL_CSV          = C_PROG_MODEL_DIR  / "model_progression_by_patient_disease.csv"
C_AGREEMENT_SUMMARY_CSV   = C_AGREEMENT_DIR   / "progression_agreement_summary.csv"
C_AGREEMENT_DETAILED_CSV  = C_AGREEMENT_DIR   / "progression_agreement_detailed.csv"

C_METADATA_REQUIRED_COLS = [
    "dicom_id", "subject_id", "study_id", "ViewPosition", "StudyDate", "StudyTime",
]

# Project B pre-built artifacts (PRESENT on disk)
B_METADATA_CSV          = PROJECT_B_DIR / "data" / "metadata.csv"
B_PREDICTIONS_CSV       = PROJECT_B_DIR / "data" / "image_predictions.csv"
B_LONGITUDINAL_CSV      = PROJECT_B_DIR / "data" / "patient_longitudinal_summary.csv"

# ---------------------------------------------------------------------------
# 1d. Unified output tree  (under unified/outputs/)
# ---------------------------------------------------------------------------
UNIFIED_DIR     = ROOT / "unified"
OUTPUTS_DIR     = UNIFIED_DIR / "outputs"

OUT_A           = OUTPUTS_DIR / "project_a"
OUT_A_METRICS   = OUT_A / "metrics"
OUT_A_FIGURES   = OUT_A / "figures"
OUT_A_PREDS     = OUT_A / "predictions"

OUT_B           = OUTPUTS_DIR / "project_b"
OUT_B_METRICS   = OUT_B / "metrics"
OUT_B_FIGURES   = OUT_B / "figures"
OUT_B_PREDS     = OUT_B / "predictions"
OUT_B_LONGIT    = OUT_B / "longitudinal"

OUT_C           = OUTPUTS_DIR / "project_c"
OUT_C_METRICS   = OUT_C / "metrics"
OUT_C_FIGURES   = OUT_C / "figures"
OUT_C_PREDS     = OUT_C / "predictions"
OUT_C_PROG      = OUT_C / "progression"
OUT_C_AGREEMENT = OUT_C / "agreement"


def ensure_output_dirs() -> None:
    """Create all unified output directories if they do not exist."""
    for d in [
        OUT_A_METRICS, OUT_A_FIGURES, OUT_A_PREDS,
        OUT_B_METRICS, OUT_B_FIGURES, OUT_B_PREDS, OUT_B_LONGIT,
        OUT_C_METRICS, OUT_C_FIGURES, OUT_C_PREDS, OUT_C_PROG, OUT_C_AGREEMENT,
    ]:
        d.mkdir(parents=True, exist_ok=True)


# ===========================================================================
# 2. DISEASE DEFINITIONS
# ===========================================================================

# ---------------------------------------------------------------------------
# PROJECT C — 8-disease multi-label (MAIN THESIS)
# Source: thorasic_longitudinal_0/configs/diseases.yaml
# Order is significant: index i maps to model output i.
# ---------------------------------------------------------------------------
PROJECT_C_DISEASES = [
    "effusion",
    "atelectasis",
    "lung_opacity",
    "edema",
    "cardiomegaly",
    "pneumonia",
    "consolidation",
    "pneumothorax",
]

# Label encoding
C_LABEL_PRESENT   =  1
C_LABEL_ABSENT    =  0
C_LABEL_UNCERTAIN = -1

# Dense-label rule (07b_make_dense_labels.py): uncertain/NaN → 0 for training
C_DENSE_FILL_VALUE = 0

# Eval-time masking rule: only rows where y != C_LABEL_UNCERTAIN are used for AUROC
# i.e.  mask = (y_true != C_LABEL_UNCERTAIN)
C_EVAL_MASK_UNCERTAIN = True

# ---------------------------------------------------------------------------
# PROJECT A — 4-class multi-class (index = class label for CrossEntropyLoss)
# Source: Chest_X-Ray/utils/helpers.py line 20
# ---------------------------------------------------------------------------
PROJECT_A_CLASSES = ["COVID", "Normal", "Lung_Opacity", "Viral Pneumonia"]
#                     idx 0      idx 1      idx 2            idx 3

# ---------------------------------------------------------------------------
# PROJECT B — binary classification
# Source: Pneumonia_longitudinal/data/metadata.csv  (binary_class column)
# Pneumonia = BACTERIA or VIRUS (both map to binary_class=1)
# ---------------------------------------------------------------------------
PROJECT_B_CLASSES = ["Normal", "Pneumonia"]
#                     idx 0      idx 1
# label_text mapping: NORMAL→0, BACTERIA→1, VIRUS→1


# ===========================================================================
# 3. PER-PROJECT TRAINING CONFIGURATIONS
# ===========================================================================

# Shared ImageNet normalisation (used by B and C)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ---------------------------------------------------------------------------
# PROJECT A
# Source: guide.md Section 4 (Chest_X-Ray/src/train.py, src/dataset.py)
#
# GOTCHA #6: normalization uses mean=0.5, std=0.5 (NOT ImageNet).
# The saved checkpoint was trained with these values. Do NOT substitute
# ImageNet mean/std — inference results will be wrong.
#
# Special feature: lung mask is multiplied into the image BEFORE normalisation:
#   img_masked = img * mask    (mask binarised at threshold 0.5)
# ---------------------------------------------------------------------------
TRAIN_CONFIG_A = {
    # Model
    "backbone":          "resnet18",
    "head":              "Linear(512, 4)",
    "num_classes":       4,
    "pretrained":        True,             # ImageNet pretrained weights at init

    # Loss / optimizer
    "loss":              "CrossEntropyLoss",
    "optimizer":         "Adam",
    "lr":                1e-4,
    "weight_decay":      0.0,              # Adam default; not set in original code
    "batch_size":        16,
    "epochs":            15,

    # Image processing
    "image_size":        256,              # H = W = 256 (NOT 224)
    "norm_mean":         [0.5, 0.5, 0.5], # NON-ImageNet — GOTCHA #6
    "norm_std":          [0.5, 0.5, 0.5], # NON-ImageNet — GOTCHA #6
    "apply_lung_mask":   True,            # multiply img * mask before normalise

    # Augmentation (train only; applied identically to image AND mask)
    "aug_train": {
        "hflip_prob":    0.5,
        "rotate_deg":    5.0,              # uniform random ±5°
    },
    "aug_eval": {},                        # no augmentation at eval time

    # Split
    "split_method":      "train_test_split",
    "split_level":       "image",          # NOT patient-level
    "val_ratio":         0.2,
    "seed":              42,
    "stratify":          "class_label",

    # GOTCHA (Appendix #11): glob() is unsorted — sort samples before splitting
    "sort_samples_before_split": True,
}

# ---------------------------------------------------------------------------
# PROJECT B
# Source: guide.md Section 4 (Pneumonia_longitudinal/src/config.py,
#         src/train_classifier.py, src/transforms.py)
# ---------------------------------------------------------------------------
TRAIN_CONFIG_B = {
    # Model
    "backbone":          "resnet18",
    "head":              "Linear(512, 2)",
    "num_classes":       2,
    "pretrained":        True,             # IMAGENET1K_V1

    # Loss / optimizer
    "loss":              "CrossEntropyLoss",
    "optimizer":         "Adam",
    "lr":                1e-4,
    "weight_decay":      1e-4,
    "batch_size":        32,
    "epochs":            15,

    # Image processing
    "image_size":        224,
    "norm_mean":         IMAGENET_MEAN,
    "norm_std":          IMAGENET_STD,

    # Augmentation
    "aug_train": {
        "hflip_prob":    0.5,              # RandomHorizontalFlip()
        "rotate_deg":    10.0,             # RandomRotation(degrees=10)
    },
    "aug_eval": {},

    # Split — Kaggle pre-defines train vs test in metadata.csv split column.
    # Val is carved from the train split at runtime.
    "split_method":      "train_test_split",
    "split_level":       "image",
    "val_ratio":         0.1,             # 10% of metadata train rows → val
    "seed":              42,
    "stratify":          "binary_class",
    "use_metadata_split_col": True,       # respect the pre-defined split column
}

# ---------------------------------------------------------------------------
# PROJECT C — 8-disease multi-label (MAIN THESIS)
# Source: guide.md Section 4 (thorasic_longitudinal_0/src/08_train_multilabel.py,
#         src/gradcam_bbox_zoom.py, src/11_progression_report_model.py)
#
# GOTCHA #7:  NO torch.manual_seed() in training → results not perfectly
#             deterministic across GPU runs; AUROC tolerance ±0.005 accounts for this.
# GOTCHA #12: AdamW weight_decay defaults to 0.01 in PyTorch; it was NOT set
#             explicitly in the original code. Do NOT pass a different value.
# ---------------------------------------------------------------------------
TRAIN_CONFIG_C = {
    # Model
    "backbone":          "resnet18",
    "head":              "Linear(512, 8)",
    "num_classes":       8,
    "pretrained":        True,             # ResNet18_Weights.DEFAULT (ImageNet) at train time
                                           # weights=None + load state_dict at eval/infer time

    # Loss / optimizer
    "loss":              "BCEWithLogitsLoss",
    "optimizer":         "AdamW",
    "lr":                1e-4,
    "weight_decay":      0.01,            # PyTorch AdamW default — GOTCHA #12, do NOT change
    "batch_size":        32,
    "epochs":            5,

    # Image processing
    "image_size":        224,
    "norm_mean":         IMAGENET_MEAN,
    "norm_std":          IMAGENET_STD,

    # GOTCHA: NO training augmentation — identical transform for train AND eval
    "aug_train": {},
    "aug_eval":  {},

    # Split — PATIENT-LEVEL 70/15/15; existing CSVs are ground truth
    "split_method":      "train_test_split",
    "split_level":       "patient",        # no patient appears in >1 split
    "test_ratio":        0.15,
    "val_ratio":         0.15,            # fraction of FULL dataset (not of trainval)
    # val_frac_of_trainval = 0.15 / (1 - 0.15) ≈ 0.1765
    "seed":              42,
    "stratify":          "any_positive_label",  # binary: patient has ≥1 positive label
    "prefer_existing_splits": True,        # REUSE thorasic_longitudinal_0/outputs/splits/

    # Expected split sizes (confirmed by audit)
    "expected_splits": {
        "train": {"images": 39_000, "patients": 10_267},
        "val":   {"images":  8_518, "patients":  2_201},
        "test":  {"images":  8_458, "patients":  2_201},
        "total": {"images": 55_976, "patients": 14_669},
    },

    # Views included in master index
    "include_views":     ["AP", "PA"],

    # Label encoding (mirrors configs/diseases.yaml)
    "label_present":     C_LABEL_PRESENT,
    "label_absent":      C_LABEL_ABSENT,
    "label_uncertain":   C_LABEL_UNCERTAIN,
    "dense_fill_value":  C_DENSE_FILL_VALUE,

    # Grad-CAM settings (src/gradcam_bbox_zoom.py)
    "gradcam_target_layer":     "layer4[-1]",   # last BasicBlock of ResNet18
    "gradcam_target_class":     "disease_index", # LABELS.index(disease_name)
    "gradcam_bbox_threshold":   0.4,

    # Progression analysis (src/11_progression_report_model.py)
    "progression_delta":        0.15,    # probability change threshold for trend
    "progression_sustained_k":  2,       # average of last k studies for final prob

    # Training seed note
    "torch_manual_seed":        None,    # NOT set in original training — GOTCHA #7
}


# ===========================================================================
# 4. SPLIT RULES SUMMARY (for structural checks and documentation)
# ===========================================================================

SPLIT_RULES = {
    "project_a": {
        "level":      "image",
        "method":     "sklearn.train_test_split",
        "ratio":      {"train": 0.80, "val": 0.20},
        "seed":       42,
        "stratify":   "class_label",
        "saved":      False,        # split recomputed at runtime from data/
        "note":       "No test set in data/; test/ folder has 4 demo images only.",
    },
    "project_b": {
        "level":      "image",
        "method":     "Kaggle pre-split (train/test) + sklearn val carve",
        "ratio":      {"train": "~90% of metadata train", "val": "~10% of metadata train", "test": 624},
        "seed":       42,
        "stratify":   "binary_class",
        "saved":      True,         # metadata.csv encodes split column
        "val_saved":  False,        # val carve recomputed at runtime
        "note":       "Test set fixed by Kaggle; val is deterministic via seed=42.",
    },
    "project_c": {
        "level":      "patient",
        "method":     "Two sequential sklearn.train_test_split calls",
        "ratio":      {"train": 0.70, "val": 0.15, "test": 0.15},
        "seed":       42,
        "stratify":   "any_positive_label (binary per patient)",
        "saved":      True,         # thorasic_longitudinal_0/outputs/splits/*.csv
        "prefer_saved": True,       # reuse existing CSVs over re-splitting
        "no_patient_leakage": True,
        "note": (
            "Existing split CSVs are the ground truth for all benchmark numbers. "
            "Re-splitting from master_index.csv requires identical row order to reproduce "
            "exact patient assignments. Prefer PREFER_EXISTING_SPLITS=True."
        ),
    },
}


# ===========================================================================
# 5. DATASET AVAILABILITY SUMMARY
# ===========================================================================

DATASET_AVAILABILITY = {
    "project_a": {
        "images_on_disk":       True,
        "total_matched_pairs":  21_165,
        "per_class": {
            "COVID":            3_616,
            "Normal":          10_192,
            "Lung_Opacity":     6_012,
            "Viral Pneumonia":  1_345,
        },
        "note": "images/ and masks/ subdirs confirmed present; mask filename == image filename.",
    },
    "project_b": {
        "images_on_disk":       False,   # raw images NOT present
        "metadata_on_disk":     True,    # Pneumonia_longitudinal/data/metadata.csv
        "predictions_on_disk":  True,    # data/image_predictions.csv (5,856 rows)
        "longitudinal_on_disk": True,    # data/patient_longitudinal_summary.csv (3,081 rows)
        "total_records":        5_856,
        "per_split": {
            "train":   5_232,
            "test":    624,
        },
        "note": "Download Kaggle 'Chest X-Ray Images (Pneumonia)' and place at DATASET_B_ROOT.",
    },
    "project_c": {
        "images_on_disk":       False,   # raw MIMIC-CXR-JPG NOT present
        "reports_on_disk":      False,   # raw MIMIC-CXR reports NOT present
        "metadata_on_disk":     True,    # data/metadata/metadata.csv
        "derived_csvs_on_disk": True,    # all labels, index, splits, predictions, progression
        "checkpoint_on_disk":   True,    # outputs/models/best_multilabel_resnet18.pt
        "total_images":         55_976,
        "per_split": {
            "train": {"images": 39_000, "patients": 10_267},
            "val":   {"images":  8_518, "patients":  2_201},
            "test":  {"images":  8_458, "patients":  2_201},
        },
        "note": (
            "Requires PhysioNet credentialing. "
            "Place MIMIC-CXR-JPG at DATASET_C_IMAGES_ROOT (official_data_iccv_final path). "
            "All derived artifacts already present — retraining NOT required to verify benchmarks."
        ),
    },
}


# ===========================================================================
# 6. GOTCHA FLAGS (for runtime checks)
# ===========================================================================
# Each flag can be queried by downstream code to emit warnings or guards.

GOTCHAS = {
    "paths_are_windows_absolute": {
        "description": (
            "All image_path values in the project CSVs use Windows-absolute paths "
            r"(F:\...). Use translate_path() to remap to the current OS."
        ),
        "fix": "translate_path(win_path_str)",
    },
    "project_a_non_imagenet_norm": {
        "description": (
            "Project A normalizes with mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5] — "
            "NOT ImageNet values. The saved checkpoint requires these exact values."
        ),
        "fix": "Use TRAIN_CONFIG_A['norm_mean'] and TRAIN_CONFIG_A['norm_std'].",
    },
    "project_c_no_torch_seed": {
        "description": (
            "src/08_train_multilabel.py does not call torch.manual_seed(). "
            "Results are not perfectly reproducible across GPU runs."
        ),
        "fix": "Allow ±0.005 AUROC tolerance; or add torch.manual_seed(42) before training.",
    },
    "project_c_adamw_weight_decay": {
        "description": (
            "AdamW weight_decay is NOT set explicitly in 08_train_multilabel.py. "
            "PyTorch AdamW default is 0.01. Do NOT pass a different value."
        ),
        "fix": "Use TRAIN_CONFIG_C['weight_decay'] = 0.01 (already encoded).",
    },
    "project_c_image_path_mismatch": {
        "description": (
            "data/raw/dataset_paths.txt says mimic-cxr-jpg\\files but "
            "06_add_image_paths.py hardcodes official_data_iccv_final\\files. "
            "All saved CSV paths use the hardcoded value."
        ),
        "fix": "Use DATASET_C_IMAGES_ROOT (official_data_iccv_final path).",
    },
    "dense_label_uncertain_to_zero": {
        "description": (
            "Uncertain labels (-1) are filled to 0 (absent) in dense labels. "
            "This inflates negative examples and may suppress model sensitivity."
        ),
        "fix": "By design — document as known limitation; do not mask at train time.",
    },
    "project_a_glob_order": {
        "description": (
            "build_samples() in Chest_X-Ray/src/dataset.py uses unsorted glob(). "
            "File discovery order may vary across OSes, breaking split reproducibility."
        ),
        "fix": "Sort image_files before appending; TRAIN_CONFIG_A['sort_samples_before_split']=True.",
    },
    "dense_label_script_has_space": {
        "description": "Script filename '07b_ make_dense_labels.py' has a space in it.",
        "fix": "Run as: python \"src/07b_ make_dense_labels.py\"",
    },
    "project_b_hardcoded_project_root": {
        "description": (
            "Pneumonia_longitudinal/src/config.py line 9 hardcodes "
            r"PROJECT_ROOT = r'F:\PythonProject\Pneumonia_longitudinal'. "
            "Will break on any other machine."
        ),
        "fix": "Replace with Path(__file__).resolve().parents[1] in config.py.",
    },
}
