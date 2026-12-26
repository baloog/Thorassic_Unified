# Unified Thoracic Disease Analysis and Longitudinal Progression Benchmarking

A unified deep learning research framework for chest X-ray classification, multi-label thoracic disease detection, longitudinal disease progression analysis, and automated benchmark verification.

This repository consolidates three independently developed medical imaging research projects into a centralized evaluation framework, enabling consistent metric computation, experimental comparison, artifact management, and reproducibility assessment.

---

## Table of Contents

- [Research Overview](#research-overview)
- [Research Objectives](#research-objectives)
- [Key Results](#key-results)
- [Technology Stack](#technology-stack)
- [System Architecture](#system-architecture)
- [Dataset Overview](#dataset-overview)
- [Project A — Multi-Class Chest X-Ray Classification](#project-a--multi-class-chest-x-ray-classification)
- [Project B — Pneumonia Detection and Longitudinal Analysis](#project-b--pneumonia-detection-and-longitudinal-analysis)
- [Project C — Multi-Label Thoracic Disease Analysis](#project-c--multi-label-thoracic-disease-analysis)
- [Longitudinal Disease Progression](#longitudinal-disease-progression)
- [Model and Radiology Report Agreement](#model-and-radiology-report-agreement)
- [Mathematical Foundations](#mathematical-foundations)
- [Automated Benchmark Verification](#automated-benchmark-verification)
- [Repository Structure](#repository-structure)
- [Installation and Execution](#installation-and-execution)
- [Experimental Artifacts](#experimental-artifacts)
- [Reproducibility and Limitations](#reproducibility-and-limitations)
- [Research Roadmap](#research-roadmap)
- [Author](#author)

---

## Research Overview

Chest X-ray analysis is an important application of deep learning in medical imaging. While conventional classification models estimate disease presence from individual radiographs, longitudinal analysis introduces additional challenges involving temporal relationships, repeated patient observations, disease progression, and agreement with radiology reports.

This research investigates these challenges through three complementary classification and evaluation tasks.

| Project | Research Focus | Learning Paradigm |
|---------|----------------|-------------------|
| Project A | Four-class chest X-ray classification | Multi-class classification |
| Project B | Pneumonia detection and patient trajectories | Binary classification |
| Project C | Eight-disease thoracic disease detection and progression | Multi-label classification |

The unified framework consolidates predictions from previously trained models, recomputes evaluation metrics, analyzes patient-level trajectories, generates research visualizations, and compares results against predefined benchmark targets.

Project C serves as the primary research component for investigating longitudinal thoracic disease progression using the MIMIC-CXR-JPG dataset.

> **Research Status:** Baseline consolidation and benchmark establishment are substantially complete. Model optimization, longitudinal validation, and additional comparative experiments remain under investigation.

---

## Research Objectives

The primary objectives of this research are to:

- Develop a unified evaluation framework for multiple chest X-ray classification tasks.
- Establish reproducible performance baselines for independently trained models.
- Investigate patient-level disease progression across consecutive radiographic studies.
- Evaluate multi-label classification performance across eight thoracic abnormalities.
- Quantify agreement between image-derived predictions and radiology report-derived progression.
- Automate benchmark verification and experimental regression detection.
- Establish a foundation for comparative deep learning and temporal modeling experiments.

### Research Questions

1. How effectively can convolutional neural networks classify different thoracic abnormalities?
2. Can independently developed medical imaging models be evaluated through a consistent benchmarking framework?
3. How accurately do changes in predicted disease probabilities reflect longitudinal disease progression?
4. To what extent do image-derived disease trajectories agree with radiology report-derived trajectories?
5. Can disease-specific thresholds, alternative architectures, and temporal modeling improve progression estimation?

---

## Key Results

### Baseline Performance

| Evaluation Metric | Project A | Project B | Project C |
|-------------------|----------:|----------:|----------:|
| Classification categories | 4 | 2 | 8 |
| Prediction records | 4,233 | 5,856 | 8,458 |
| Evaluation split | Validation | Test | Test |
| Evaluation images | 4,233 | 624 | 8,458 |
| Accuracy | 92.63% | 88.94% | — |
| Macro F1-score | 0.9257 | 0.8732 | — |
| AUROC | — | 0.9854 | — |
| Macro AUROC | — | — | 0.7944 |

### Research and Engineering Summary

| Metric | Value |
|--------|------:|
| Integrated research projects | 3 |
| Combined prediction records | 18,547 |
| Thoracic disease labels in Project C | 8 |
| Project B patient records | 3,081 |
| Model-derived progression records | 8,120 |
| Matched model-report progression pairs | 973 |
| Benchmark checks | 55 |
| Recorded passing checks | 52 |
| Failed checks | 0 |
| Unverified checks | 3 |
| Recorded benchmark pass rate | 94.55% |
| Figures generated during consolidation | 7 |

The three projects address different prediction tasks and datasets. Their performance metrics should be interpreted independently.

---

## Technology Stack

| Category | Technology |
|----------|------------|
| Programming Language | Python |
| Deep Learning | PyTorch, Torchvision |
| Neural Network Architecture | ResNet-18 baseline |
| Numerical Computing | NumPy |
| Data Processing | Pandas |
| Machine Learning Evaluation | Scikit-learn |
| Medical Imaging | Chest X-Ray Radiographs |
| Visualization | Matplotlib |
| Configuration Management | Python configuration modules |
| Artifact Storage | CSV, JSON, PNG |
| Benchmark Verification | Custom Python verification harness |
| Version Control | Git, GitHub |

---

## System Architecture

The framework follows a modular architecture separating model outputs, data processing, metric computation, longitudinal analysis, and automated verification.

Previously trained models provide prediction artifacts that are processed through a centralized evaluation pipeline.

```mermaid
flowchart TD
    A[Chest X-Ray Research Framework]

    A --> B[Project A]
    A --> C[Project B]
    A --> D[Project C]

    B --> E[Four-Class Classification]
    C --> F[Binary Pneumonia Detection]
    D --> G[Multi-Label Thoracic Detection]

    E --> H[Validation Predictions]
    F --> I[Image Predictions]
    G --> J[Disease Probabilities]

    H --> K[Unified Artifact Layer]
    I --> K
    J --> K

    K --> L[Classification Metrics]
    K --> M[Longitudinal Analysis]
    K --> N[Report Agreement]
    K --> O[Visualization]

    L --> P[Benchmark Verification]
    M --> P
    N --> P
    O --> Q[Research Figures]

    P --> R[Consolidated Results]
    Q --> R

    classDef input fill:#164e63,stroke:#22d3ee,color:#ffffff
    classDef model fill:#312e81,stroke:#818cf8,color:#ffffff
    classDef processing fill:#713f12,stroke:#facc15,color:#ffffff
    classDef output fill:#14532d,stroke:#4ade80,color:#ffffff

    class A,B,C,D input
    class E,F,G,H,I,J model
    class K,L,M,N,O processing
    class P,Q,R output
```

### Architectural Components

| Component | Responsibility |
|-----------|----------------|
| Configuration Layer | Defines project paths, model settings, benchmark values and tolerances. |
| Artifact Ingestion | Collects prediction files and associated metadata. |
| Metric Computation | Recomputes classification and regression-independent evaluation metrics. |
| Longitudinal Analysis | Extracts patient-level disease trajectories. |
| Agreement Analysis | Compares model-derived and report-derived progression. |
| Visualization Engine | Generates ROC curves, confusion matrices and calibration plots. |
| Verification Harness | Compares computed metrics against reference benchmarks. |
| Reporting Layer | Produces consolidated research results and verification reports. |

---

## Dataset Overview

The framework integrates three chest X-ray research datasets with different classification objectives.

| Dataset Property | Project A | Project B | Project C |
|------------------|-----------|-----------|-----------|
| Task | Multi-class | Binary | Multi-label |
| Classes | 4 | 2 | 8 |
| Input modality | Chest X-ray | Chest X-ray | Chest X-ray |
| Prediction records | 4,233 | 5,856 | 8,458 |
| Longitudinal analysis | No | Yes | Yes |
| Report agreement analysis | No | No | Yes |

### Project C — MIMIC-CXR-JPG

The primary longitudinal research project uses MIMIC-CXR-JPG, a large-scale chest radiography dataset containing radiographic studies associated with clinical reports.

The underlying research pipeline previously established the following study cohort.

| Dataset Characteristic | Count |
|------------------------|------:|
| Indexed chest X-ray images | 55,976 |
| Unique patients | 14,669 |
| Radiographic studies | 50,272 |
| AP-view images | 33,795 |
| PA-view images | 22,181 |
| Test prediction records | 8,458 |

### Imaging View Distribution

```mermaid
pie showData
    title Chest X-Ray View Distribution
    "Anteroposterior AP" : 33795
    "Posteroanterior PA" : 22181
```

### Dataset Access

MIMIC-CXR-JPG is a credentialed-access dataset.

Researchers must obtain the required authorization through PhysioNet before accessing or processing the underlying medical images.

- [MIMIC-CXR-JPG](https://physionet.org/content/mimic-cxr-jpg/)
- [MIMIC-CXR](https://physionet.org/content/mimic-cxr/)
- [PhysioNet](https://physionet.org/)

---

# Project A — Multi-Class Chest X-Ray Classification

## Objective

Develop a deep learning classification baseline capable of distinguishing between four radiographic categories.

### Classification Categories

| Class | Description |
|------:|-------------|
| 0 | COVID-19 |
| 1 | Normal |
| 2 | Lung Opacity |
| 3 | Viral Pneumonia |

## Classification Pipeline

```mermaid
flowchart LR
    A[Chest X-Ray] --> B[Image Preprocessing]
    B --> C[Trained CNN]
    C --> D[Class Probabilities]
    D --> E[Predicted Class]

    E --> F[COVID-19]
    E --> G[Normal]
    E --> H[Lung Opacity]
    E --> I[Viral Pneumonia]

    classDef input fill:#164e63,stroke:#22d3ee,color:#fff
    classDef processing fill:#312e81,stroke:#818cf8,color:#fff
    classDef output fill:#14532d,stroke:#4ade80,color:#fff

    class A,B input
    class C,D,E processing
    class F,G,H,I output
```

## Baseline Results

| Metric | Value |
|--------|------:|
| Validation samples | 4,233 |
| Correct predictions | 3,921 |
| Incorrect predictions | 312 |
| Validation accuracy | 92.63% |
| Macro precision | 93.66% |
| Macro recall | 91.77% |
| Macro F1-score | 92.57% |

## Per-Class Classification Performance

| Class | Precision | Recall | F1-score | Support |
|-------|----------:|-------:|---------:|--------:|
| COVID | 0.8823 | 0.9433 | 0.9118 | 723 |
| Normal | 0.9230 | 0.9642 | 0.9431 | 2,038 |
| Lung Opacity | 0.9493 | 0.8562 | 0.9003 | 1,203 |
| Viral Pneumonia | 0.9919 | 0.9071 | 0.9476 | 269 |
| **Macro Average** | **0.9366** | **0.9177** | **0.9257** | **4,233** |

## F1-Score Comparison

```mermaid
xychart-beta
    title "Project A - Per-Class F1 Score"
    x-axis ["COVID", "Normal", "Lung Opacity", "Viral Pneumonia"]
    y-axis "F1 Score" 0 --> 1
    bar [0.9118, 0.9431, 0.9003, 0.9476]
```

## Confusion Matrix

Rows represent actual labels and columns represent predicted labels.

| Actual / Predicted | COVID | Normal | Lung Opacity | Viral Pneumonia |
|--------------------|------:|-------:|-------------:|----------------:|
| COVID | **682** | 32 | 8 | 1 |
| Normal | 27 | **1,965** | 45 | 1 |
| Lung Opacity | 64 | 109 | **1,030** | 0 |
| Viral Pneumonia | 0 | 23 | 2 | **244** |

## Observations

- Viral pneumonia achieved the highest class-specific F1-score of 0.9476.
- Normal radiographs achieved a recall of 0.9642.
- Lung opacity produced the lowest recall among the four categories.
- The largest individual misclassification category involved 109 lung opacity images classified as normal.

The reported results establish a validation baseline using the existing model checkpoint. Independent held-out test evaluation remains a future research requirement.

### Related Artifacts

- [Validation Predictions](outputs/project_a/predictions/)
- [Classification Metrics](outputs/project_a/metrics/)
- [Research Figures](outputs/project_a/figures/)
- [Baseline Establishment Script](scripts/establish_project_a_baseline.py)

---

# Project B — Pneumonia Detection and Longitudinal Analysis

## Objective

Evaluate binary pneumonia classification performance and investigate changes in predicted pneumonia probability across patient-level scan sequences.

The project combines image classification with longitudinal trajectory analysis.

## Classification Results

| Metric | Value |
|--------|------:|
| Total prediction records | 5,856 |
| Test images | 624 |
| Test accuracy | 88.94% |
| Test AUROC | 0.9854 |
| Macro F1-score | 0.8732 |

## Per-Class Performance

| Class | Precision | Recall | F1-score |
|-------|----------:|-------:|---------:|
| Normal | 0.9940 | 0.7094 | 0.8279 |
| Pneumonia | 0.8512 | 0.9974 | 0.9185 |

```mermaid
xychart-beta
    title "Project B - Classification Performance"
    x-axis ["Normal Precision", "Normal Recall", "Pneumonia Precision", "Pneumonia Recall"]
    y-axis "Score" 0 --> 1
    bar [0.9940, 0.7094, 0.8512, 0.9974]
```

## Patient-Level Trajectory Analysis

Prediction records are grouped using patient identifiers and ordered according to the available scan-order metadata.

Changes in pneumonia probability are used to categorize patient trajectories.

```mermaid
flowchart TD
    A[Image Prediction Records] --> B[Group by Patient]
    B --> C[Sort by Scan Order]
    C --> D{Multiple Scans Available?}

    D -->|No| E[Single Scan]
    D -->|Yes| F[Calculate Probability Change]

    F --> G{Change Classification}

    G -->|Decrease| H[Improved]
    G -->|Increase| I[Worsened]
    G -->|Within Threshold| J[Stable or Uncertain]

    classDef positive fill:#14532d,stroke:#4ade80,color:#fff
    classDef negative fill:#7f1d1d,stroke:#f87171,color:#fff
    classDef neutral fill:#164e63,stroke:#22d3ee,color:#fff

    class H positive
    class I negative
    class E,J neutral
```

## Trajectory Distribution

| Trajectory | Patients | Percentage |
|------------|---------:|-----------:|
| Single Scan | 1,751 | 56.83% |
| Stable or Uncertain | 1,314 | 42.65% |
| Improved | 11 | 0.36% |
| Worsened | 5 | 0.16% |
| **Total** | **3,081** | **100%** |

```mermaid
pie showData
    title Patient Trajectory Distribution
    "Single Scan" : 1751
    "Stable or Uncertain" : 1314
    "Improved" : 11
    "Worsened" : 5
```

## Research Observations

The model achieved high pneumonia recall and AUROC. However, normal-class recall was substantially lower, demonstrating an opportunity for classification threshold optimization.

Only 16 patients were categorized as improved or worsened under the existing trajectory definition.

Further validation of scan chronology and longitudinal ground truth is necessary before interpreting these categories as confirmed clinical progression.

### Related Artifacts

- [Image Predictions](outputs/project_b/predictions/)
- [Classification Metrics](outputs/project_b/metrics/)
- [Longitudinal Results](outputs/project_b/longitudinal/)
- [Research Figures](outputs/project_b/figures/)
- [Metric Computation](src/recompute/b_metrics.py)
- [Trajectory Computation](src/recompute/b_longitudinal.py)

---

# Project C — Multi-Label Thoracic Disease Analysis

## Objective

Develop and evaluate a multi-label deep learning framework capable of detecting multiple thoracic abnormalities within an individual chest radiograph and analyzing disease progression across longitudinal patient studies.

This project represents the primary research direction of the unified framework.

## Model Configuration

| Parameter | Configuration |
|-----------|---------------|
| Dataset | MIMIC-CXR-JPG |
| Architecture | ResNet-18 |
| Classification type | Multi-label |
| Output categories | 8 |
| Test prediction records | 8,458 |
| Reported checkpoint size | 44.8 MB |
| Evaluation metric | AUROC |
| Longitudinal threshold | 0.15 |

## Disease Categories

| Index | Disease |
|------:|---------|
| 1 | Pleural Effusion |
| 2 | Atelectasis |
| 3 | Lung Opacity |
| 4 | Edema |
| 5 | Cardiomegaly |
| 6 | Pneumonia |
| 7 | Consolidation |
| 8 | Pneumothorax |

## Neural Network Architecture

The baseline architecture uses ResNet-18 as the feature extraction backbone with an eight-output classification head.

Each output represents an individual thoracic abnormality, allowing multiple abnormalities to be predicted simultaneously.

```mermaid
flowchart TD
    A[Chest X-Ray Image] --> B[Image Preprocessing]

    B --> C[Initial Convolution]
    C --> D[Residual Block Group 1]
    D --> E[Residual Block Group 2]
    E --> F[Residual Block Group 3]
    F --> G[Residual Block Group 4]

    G --> H[Global Average Pooling]
    H --> I[512-Dimensional Feature Vector]
    I --> J[Fully Connected Layer]
    J --> K[8 Disease Logits]
    K --> L[Sigmoid Activation]

    L --> M[Disease Probability Vector]
    M --> N[Classification Evaluation]
    M --> O[Longitudinal Analysis]

    classDef input fill:#164e63,stroke:#22d3ee,color:#ffffff
    classDef backbone fill:#312e81,stroke:#818cf8,color:#ffffff
    classDef head fill:#713f12,stroke:#facc15,color:#ffffff
    classDef output fill:#14532d,stroke:#4ade80,color:#ffffff

    class A,B input
    class C,D,E,F,G backbone
    class H,I,J,K,L head
    class M,N,O output
```

## Multi-Label Classification Performance

| Rank | Disease | Test AUROC | Benchmark Status |
|-----:|---------|-----------:|------------------|
| 1 | Pleural Effusion | 0.8771 | PASS |
| 2 | Edema | 0.8584 | PASS |
| 3 | Pneumothorax | 0.8165 | PASS |
| 4 | Cardiomegaly | 0.8057 | PASS |
| 5 | Atelectasis | 0.7843 | PASS |
| 6 | Consolidation | 0.7797 | PASS |
| 7 | Pneumonia | 0.7231 | PASS |
| 8 | Lung Opacity | 0.7104 | PASS |
| | **Macro AUROC** | **0.7944** | **PASS** |

## Disease-Level AUROC Comparison

```mermaid
xychart-beta
    title "ResNet-18 Multi-Label Classification Performance"
    x-axis ["Effusion", "Edema", "Pneumothorax", "Cardiomegaly", "Atelectasis", "Consolidation", "Pneumonia", "Opacity"]
    y-axis "AUROC" 0 --> 1
    bar [0.8771, 0.8584, 0.8165, 0.8057, 0.7843, 0.7797, 0.7231, 0.7104]
```

## Performance Interpretation

Four disease categories achieved an AUROC greater than 0.80.

Pleural effusion and edema demonstrated the strongest classification performance, while pneumonia and lung opacity represent important targets for further optimization.

The resulting macro AUROC of 0.7944 establishes the primary reference benchmark for future architectural and training experiments.

### Related Artifacts

- [Test Predictions](outputs/project_c/predictions/)
- [AUROC Metrics](outputs/project_c/metrics/)
- [Research Figures](outputs/project_c/figures/)
- [AUROC Computation](src/recompute/c_auroc.py)

---

# Longitudinal Disease Progression

## Research Motivation

Cross-sectional classification estimates disease presence at a specific observation time.

Longitudinal analysis investigates how predicted disease severity changes across multiple radiographic studies belonging to the same patient.

The framework evaluates two complementary representations.

- Disease progression derived from study-level labels.
- Disease progression derived from model probabilities.

## Longitudinal Processing Architecture

```mermaid
flowchart TD
    A[Patient Radiographic Studies] --> B[Patient Identifier Grouping]
    B --> C[Chronological Study Ordering]
    C --> D[Study-Level Aggregation]

    D --> E[Label-Based Progression]
    D --> F[Model-Based Progression]

    E --> G[Initial Disease Label]
    E --> H[Follow-Up Disease Label]

    F --> I[Initial Disease Probability]
    F --> J[Recent Average Probability]

    G --> K[Label Transition Analysis]
    H --> K

    I --> L[Probability Change Analysis]
    J --> L

    K --> M[Reference Trajectories]
    L --> N[Predicted Trajectories]

    M --> O[Agreement Evaluation]
    N --> O

    O --> P[Precision Recall and F1]

    classDef input fill:#164e63,stroke:#22d3ee,color:#fff
    classDef reference fill:#312e81,stroke:#818cf8,color:#fff
    classDef prediction fill:#713f12,stroke:#facc15,color:#fff
    classDef results fill:#14532d,stroke:#4ade80,color:#fff

    class A,B,C,D input
    class E,G,H,K,M reference
    class F,I,J,L,N prediction
    class O,P results
```

## Reference Progression Categories

| Category | Interpretation |
|----------|----------------|
| Disease to Normal | Positive initial observation followed by a negative observation |
| Normal to Disease | Negative initial observation followed by a positive observation |
| Fluctuating | Multiple changes in observed disease status |

## Historical Progression Benchmarks

| Progression Category | Records |
|----------------------|--------:|
| Disease to Normal | 305 |
| Normal to Disease | 352 |
| Fluctuating | 759 |

```mermaid
xychart-beta
    title "Historical Disease Progression Distribution"
    x-axis ["Disease to Normal", "Normal to Disease", "Fluctuating"]
    y-axis "Progression Records" 0 --> 800
    bar [305, 352, 759]
```

These counts represent historical progression records and may include multiple disease observations belonging to the same patient.

## Disease-Specific Progression

| Disease | Disease to Normal | Normal to Disease |
|---------|------------------:|------------------:|
| Pleural Effusion | 68 | 98 |
| Atelectasis | 27 | 45 |
| Lung Opacity | 34 | 43 |
| Edema | 52 | 55 |
| Cardiomegaly | 34 | 20 |
| Pneumonia | 54 | 52 |
| Consolidation | 12 | 31 |
| Pneumothorax | 24 | 8 |
| **Total** | **305** | **352** |

```mermaid
xychart-beta
    title "Disease Resolution and Development"
    x-axis ["Effusion", "Atelectasis", "Opacity", "Edema", "Cardiomegaly", "Pneumonia", "Consolidation", "Pneumothorax"]
    y-axis "Records" 0 --> 110
    bar [68, 27, 34, 52, 34, 54, 12, 24]
    line [98, 45, 43, 55, 20, 52, 31, 8]
```

**Bars:** Disease to Normal  
**Line:** Normal to Disease

## Model-Based Progression Algorithm

The model-based progression module aggregates disease probabilities at the study level and compares an initial probability against the average of recent observations.

The current baseline uses a probability change threshold of 0.15.

```mermaid
flowchart TD
    A[Patient Disease Sequence] --> B[Initial Probability]
    A --> C[Recent Average Probability]

    B --> D[Calculate Probability Difference]
    C --> D

    D --> E{Probability Change}

    E -->|Decrease of at least 0.15| F[Improved]
    E -->|Increase of at least 0.15| G[Worsened]
    E -->|Absolute change below 0.15| H[Stable]

    classDef improved fill:#14532d,stroke:#4ade80,color:#ffffff
    classDef worsened fill:#7f1d1d,stroke:#f87171,color:#ffffff
    classDef stable fill:#164e63,stroke:#22d3ee,color:#ffffff

    class F improved
    class G worsened
    class H stable
```

| Model Progression Characteristic | Value |
|---------------------------------|------:|
| Disease categories | 8 |
| Model-derived progression records | 8,120 |
| Probability change threshold | 0.15 |
| Matched model-report pairs | 973 |

### Implementation

- [Reference Progression Computation](src/recompute/c_progression.py)
- [Model Progression Computation](src/recompute/c_model_progression.py)
- [Reference Progression Outputs](outputs/project_c/progression/)
- [Model Progression Outputs](outputs/project_c/progression_model/)

---

# Model and Radiology Report Agreement

## Objective

Evaluate whether predicted changes in disease probability correspond with disease resolution identified through report-derived progression labels.

This analysis investigates a separate research task from conventional image classification.

A model may successfully identify disease presence while exhibiting limited agreement when estimating changes across consecutive studies.

## Agreement Evaluation Pipeline

```mermaid
flowchart TD
    A[Model-Derived Trajectories] --> C[Patient and Disease Matching]
    B[Report-Derived Trajectories] --> C

    C --> D[973 Matched Pairs]

    D --> E[Model Resolution Labels]
    D --> F[Report Resolution Labels]

    E --> G[Binary Agreement Evaluation]
    F --> G

    G --> H[Precision]
    G --> I[Recall]
    G --> J[F1 Score]

    H --> K[Disease-Level Agreement]
    I --> K
    J --> K

    classDef input fill:#164e63,stroke:#22d3ee,color:#fff
    classDef process fill:#312e81,stroke:#818cf8,color:#fff
    classDef output fill:#14532d,stroke:#4ade80,color:#fff

    class A,B input
    class C,D,E,F,G process
    class H,I,J,K output
```

## Disease Resolution Agreement Results

| Rank | Disease | Agreement F1-score |
|-----:|---------|-------------------:|
| 1 | Pleural Effusion | 0.4040 |
| 2 | Edema | 0.3429 |
| 3 | Cardiomegaly | 0.2727 |
| 4 | Pneumothorax | 0.2143 |
| 5 | Pneumonia | 0.1613 |
| 6 | Consolidation | 0.1538 |
| 7 | Lung Opacity | 0.1500 |
| 8 | Atelectasis | 0.1111 |
| | **Mean F1-score** | **0.2263** |

```mermaid
xychart-beta
    title "Disease Resolution Agreement F1 Score"
    x-axis ["Effusion", "Edema", "Cardiomegaly", "Pneumothorax", "Pneumonia", "Consolidation", "Opacity", "Atelectasis"]
    y-axis "F1 Score" 0 --> 1
    bar [0.4040, 0.3429, 0.2727, 0.2143, 0.1613, 0.1538, 0.1500, 0.1111]
```

## Research Interpretation

The results demonstrate a substantial opportunity for improving longitudinal disease resolution estimation.

The current model achieves a macro AUROC of 0.7944 for disease classification, while the mean disease resolution agreement F1-score is approximately 0.2263.

These metrics evaluate different tasks and cannot be directly compared.

Potential factors affecting agreement include:

- Disease-specific probability distributions.
- Fixed progression thresholds.
- Variable time intervals between studies.
- Uncertain radiology report labels.
- Multiple radiographic views per study.
- Limited positive progression examples.
- Differences between image-derived and report-derived representations.

The current analysis provides a baseline for investigating learned temporal representations and disease-specific progression estimation.

### Related Artifacts

- [Agreement Computation](src/recompute/c_agreement.py)
- [Agreement Results](outputs/project_c/agreement/)
- [Agreement Summary](outputs/project_c/agreement/progression_agreement_summary.csv)

---

# Mathematical Foundations

## 1. Multi-Class Classification

For an input radiograph $x$, a multi-class classifier produces a vector of logits:

$$
z = f_{\theta}(x)
$$

Class probabilities are obtained using the softmax function:

$$
P(y=k \mid x) =
\frac{e^{z_k}}{\sum_{j=1}^{K}e^{z_j}}
$$

The predicted class is:

$$
\hat{y} = \arg\max_k P(y=k \mid x)
$$

Where $K$ represents the number of mutually exclusive classification categories.

---

## 2. Multi-Label Classification

For multi-label thoracic disease detection, each disease category receives an independent probability through sigmoid activation.

$$
p_k = \sigma(z_k) =
\frac{1}{1+e^{-z_k}}
$$

The resulting probability vector is:

$$
P(x) = [p_1,p_2,\ldots,p_8]
$$

This representation allows multiple abnormalities to be predicted simultaneously.

---

## 3. Macro AUROC

Disease-specific AUROC values are calculated independently and averaged across the evaluated disease categories.

$$
AUROC_{macro} =
\frac{1}{K}\sum_{k=1}^{K}AUROC_k
$$

For the current eight-disease baseline:

$$
AUROC_{macro} = 0.7944
$$

---

## 4. Study-Level Probability Aggregation

For a radiographic study containing multiple images, disease probabilities are aggregated using their mean.

$$
P_{s,d} =
\frac{1}{N_s}
\sum_{i=1}^{N_s}p_{i,d}
$$

Where:

- $s$ represents a radiographic study.
- $d$ represents a disease category.
- $N_s$ represents the number of images within the study.
- $p_{i,d}$ represents the predicted probability for image $i$ and disease $d$.

---

## 5. Temporal Probability Change

Disease progression is estimated by comparing the initial probability with the average probability of recent studies.

$$
\Delta P_d =
\overline{P}_{recent,d} - P_{initial,d}
$$

The progression classification rule is:

$$
Trajectory_d =
\begin{cases}
Improved & \Delta P_d \leq -\delta \\
Worsened & \Delta P_d \geq \delta \\
Stable & |\Delta P_d| < \delta
\end{cases}
$$

The current baseline uses:

$$
\delta = 0.15
$$

Future experiments will investigate disease-specific thresholds and learned temporal decision boundaries.

---

## 6. Precision

$$
Precision = \frac{TP}{TP+FP}
$$

## 7. Recall

$$
Recall = \frac{TP}{TP+FN}
$$

## 8. F1-Score

$$
F1 =
2 \times
\frac{Precision \times Recall}
{Precision + Recall}
$$

These metrics are used to evaluate classification performance and binary disease resolution agreement.

---

# Automated Benchmark Verification

## Overview

The repository includes a custom verification framework designed to detect unexpected changes in model evaluation results.

Reference values and acceptable tolerances are maintained in a centralized benchmark configuration.

### Verification Architecture

```mermaid
flowchart TD
    A[Saved Prediction Artifacts] --> B[Metric Computation]
    B --> C[Computed Metrics]

    D[Benchmark Configuration] --> E[Target Values]
    D --> F[Allowed Tolerances]

    C --> G[Verification Harness]
    E --> G
    F --> G

    G --> H{Verification Outcome}

    H --> I[PASS]
    H --> J[FAIL]
    H --> K[UNVERIFIED]
    H --> L[SKIPPED]

    I --> M[Verification Report]
    J --> M
    K --> M
    L --> M

    classDef passed fill:#14532d,stroke:#4ade80,color:#fff
    classDef failed fill:#7f1d1d,stroke:#f87171,color:#fff
    classDef unknown fill:#713f12,stroke:#facc15,color:#fff

    class I passed
    class J failed
    class K,L unknown
```

## Verification Status Definitions

| Status | Description |
|--------|-------------|
| PASS | Computed value satisfies the configured benchmark. |
| FAIL | Computed value falls outside the accepted tolerance. |
| UNVERIFIED | Value is recorded without enforcing a comparison. |
| SKIPPED | Required input artifacts are unavailable. |

## Recorded Verification Results

| Status | Count | Percentage |
|--------|------:|-----------:|
| PASS | 52 | 94.55% |
| FAIL | 0 | 0.00% |
| UNVERIFIED | 3 | 5.45% |
| SKIPPED | 0 | 0.00% |
| **Total** | **55** | **100%** |

```mermaid
pie showData
    title Benchmark Verification Results
    "Passed" : 52
    "Unverified" : 3
```

## Example Benchmark Targets

| Metric | Reference Value | Tolerance |
|--------|----------------:|----------:|
| Project A validation accuracy | 0.9263 | ±0.005 |
| Project A macro F1 | 0.9257 | ±0.020 |
| Project B test accuracy | 0.8894 | ±0.005 |
| Project B test AUROC | 0.9854 | ±0.003 |
| Project C effusion AUROC | 0.8771 | ±0.005 |
| Project C edema AUROC | 0.8584 | ±0.005 |
| Project C disease-to-normal records | 305 | Exact |
| Project C normal-to-disease records | 352 | Exact |
| Project C fluctuating records | 759 | Exact |

Project A currently uses baseline establishment mode. Its recorded targets have not yet been activated as enforced verification checks.

## Approximate Benchmark Comparison

A numerical result satisfies an approximate benchmark when:

$$
|M_{actual}-M_{target}| \leq \epsilon
$$

Where $\epsilon$ represents the configured tolerance.

For exact-count benchmarks:

$$
M_{actual}=M_{target}
$$

Benchmark verification measures consistency with reference artifacts. It does not independently establish clinical validity, model superiority, or complete end-to-end reproducibility.

### Verification Components

- [Benchmark Definitions](config/benchmarks.py)
- [Master Configuration](config/master_config.py)
- [Verification Harness](verify/harness.py)
- [Verification Runner](verify/run_verification.py)
- [Verification Report](outputs/verification_report.md)
- [Verification Results CSV](outputs/verification_report.csv)

---

# Repository Structure

## Configuration

| File | Responsibility |
|------|----------------|
| [config/master_config.py](config/master_config.py) | Centralized project configuration, file paths and model parameters |
| [config/benchmarks.py](config/benchmarks.py) | Reference metrics, benchmark targets and comparison tolerances |

## Execution Scripts

| File | Responsibility |
|------|----------------|
| [scripts/consolidate.py](scripts/consolidate.py) | Artifact ingestion, consolidation, metric computation and reporting |
| [scripts/establish_project_a_baseline.py](scripts/establish_project_a_baseline.py) | Project A checkpoint inference and validation baseline establishment |

## Metric Recomputation

| File | Responsibility |
|------|----------------|
| [b_metrics.py](src/recompute/b_metrics.py) | Binary classification evaluation |
| [b_longitudinal.py](src/recompute/b_longitudinal.py) | Pneumonia trajectory computation |
| [c_auroc.py](src/recompute/c_auroc.py) | Multi-label AUROC evaluation |
| [c_progression.py](src/recompute/c_progression.py) | Reference disease progression |
| [c_model_progression.py](src/recompute/c_model_progression.py) | Probability-based disease progression |
| [c_agreement.py](src/recompute/c_agreement.py) | Model and report agreement |
| [figures.py](src/recompute/figures.py) | Research visualization generation |

## Verification

| File | Responsibility |
|------|----------------|
| [verify/harness.py](verify/harness.py) | Benchmark evaluation and diagnostic reporting |
| [verify/run_verification.py](verify/run_verification.py) | Command-line verification interface |

## Output Directories

| Directory | Contents |
|-----------|----------|
| [outputs/project_a/](outputs/project_a/) | Four-class classification results |
| [outputs/project_b/](outputs/project_b/) | Binary classification and longitudinal results |
| [outputs/project_c/](outputs/project_c/) | Multi-label classification and progression results |

---

# Installation and Execution

## Prerequisites

- Python 3.10 or newer recommended
- Git
- PyTorch and Torchvision
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Access to relevant model checkpoints for inference
- Authorized dataset access for image-dependent experiments

## 1. Clone the Repository

The current implementation uses `unified` as its Python package name. Clone the repository into a directory named `unified` to match the existing imports.

```bash
git clone https://github.com/baloog/Thorassic_Unified.git unified
```

Run the following commands from the parent directory containing `unified`.

## 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### Windows PowerShell

```powershell
.\.venv\Scripts\Activate.ps1
```

### Windows Command Prompt

```cmd
.venv\Scripts\activate.bat
```

### Linux and macOS

```bash
source .venv/bin/activate
```

## 3. Install Core Dependencies

```bash
python -m pip install --upgrade pip
```

```bash
python -m pip install numpy pandas scikit-learn matplotlib pillow
```

```bash
python -m pip install torch torchvision
```

For GPU-enabled experiments, install a PyTorch build compatible with the available CUDA environment.

See the [PyTorch Installation Guide](https://pytorch.org/get-started/locally/).

These commands provide a starting environment. Exact dependency versions have not yet been pinned.

## 4. Configure Project Paths

Review the centralized configuration before executing the pipeline.

[config/master_config.py](config/master_config.py)

The configuration references original research project directories, model checkpoints, datasets, and output locations.

Some operations require these external resources to be available.

## 5. Run Benchmark Verification

Verify all available projects against the consolidated output directory.

```bash
python unified/verify/run_verification.py --project all --results-dir unified/outputs
```

### Verify Project A

```bash
python unified/verify/run_verification.py --project a --results-dir unified/outputs
```

### Verify Project B

```bash
python unified/verify/run_verification.py --project b --results-dir unified/outputs
```

### Verify Project C

```bash
python unified/verify/run_verification.py --project c --results-dir unified/outputs
```

### Historical Verification Summary

```text
Status           Count
----------------------
PASS                52
FAIL                 0
UNVERIFIED           3
SKIPPED              0
----------------------
TOTAL               55
```

Results may differ when original model checkpoints or externally referenced artifacts are unavailable.

## 6. Establish Project A Baseline

```bash
python unified/scripts/establish_project_a_baseline.py
```

This operation requires access to the original trained checkpoint and corresponding validation dataset.

## 7. Run Consolidation

```bash
python unified/scripts/consolidate.py
```

The consolidation script processes existing research artifacts and generates unified evaluation outputs.

Full consolidation requires the original project resources referenced in the configuration.

---

# Experimental Artifacts

## Consolidated Reports

| Artifact | Description |
|----------|-------------|
| [ALL_RESULTS.csv](outputs/ALL_RESULTS.csv) | Consolidated evaluation metrics |
| [CONSOLIDATION_MANIFEST.csv](outputs/CONSOLIDATION_MANIFEST.csv) | Artifact provenance and processing history |
| [CONSOLIDATION_REPORT.md](outputs/CONSOLIDATION_REPORT.md) | Consolidation procedure and identified divergences |
| [REPRODUCTION_REPORT.md](outputs/REPRODUCTION_REPORT.md) | Baseline reproduction summary |
| [verification_report.md](outputs/verification_report.md) | Benchmark verification results |
| [verification_report.csv](outputs/verification_report.csv) | Machine-readable verification results |

## Artifact Generation Summary

| Artifact Category | Count |
|-------------------|------:|
| Raw artifacts consolidated | 5 |
| Derived artifacts recomputed | 6 |
| Research figures generated | 7 |
| Benchmark checks recorded | 55 |

## Research Visualizations

The unified pipeline supports visualization of model performance through the following artifacts.

| Visualization | Project | Location |
|---------------|---------|----------|
| Multi-class ROC curves | A | [Figures](outputs/project_a/figures/) |
| Multi-class confusion matrix | A | [Figures](outputs/project_a/figures/) |
| Binary ROC curve | B | [Figures](outputs/project_b/figures/) |
| Binary confusion matrix | B | [Figures](outputs/project_b/figures/) |
| Multi-label ROC curves | C | [Figures](outputs/project_c/figures/) |
| Disease-specific AUROC comparison | C | [Figures](outputs/project_c/figures/) |
| Probability calibration analysis | C | [Figures](outputs/project_c/figures/) |

---

# Reproducibility and Limitations

## 1. Uncertain Label Representation

A reproducibility discrepancy was identified during the recomputation of Project C reference progression labels.

The historical progression pipeline preserved uncertain labels as missing observations, while the currently available test split contains dense binary labels.

This changes how uncertain observations contribute to disease transition calculations.

```mermaid
flowchart TD
    A[Uncertain Disease Observation]

    A --> B[Historical Representation]
    A --> C[Current Representation]

    B --> D[Missing Value]
    C --> E[Binary Zero]

    D --> F[Exclude Uncertain Timepoint]
    E --> G[Treat as Negative Observation]

    F --> H[305 Disease Resolution Records]
    G --> I[490 Disease Resolution Records]

    classDef historical fill:#164e63,stroke:#22d3ee,color:#fff
    classDef current fill:#713f12,stroke:#facc15,color:#fff
    classDef divergence fill:#7f1d1d,stroke:#f87171,color:#fff

    class B,D,F,H historical
    class C,E,G current
    class I divergence
```

| Metric | Historical Benchmark | Current Recalculation |
|--------|---------------------:|----------------------:|
| Disease-to-normal records | 305 | 490 |
| Absolute difference | — | +185 |
| Relative difference | — | +60.66% |

The historical progression artifacts were retained during consolidation and marked as divergent in the artifact provenance records.

Consequently, the recorded benchmark results reproduce the historical counts through retained artifacts. Complete regeneration of those counts from the current test split remains unresolved.

## 2. Project A Validation Baseline

Project A performance was established using the existing validation pool associated with model development.

An independent held-out test dataset is required for stronger generalization claims.

## 3. External Dependencies

The current implementation contains references to original project directories and external model checkpoints.

Although prediction-based analyses can be performed using available artifacts, complete regeneration of all model predictions requires access to the corresponding datasets, trained models, and compatible execution environments.

## 4. Benchmark Enforcement

Three Project A benchmark entries currently operate in baseline establishment mode.

The verification runner also distinguishes missing inputs from failed numerical comparisons.

Future revisions will introduce stricter enforcement of required artifacts and established benchmark targets.

## 5. Fixed Progression Threshold

The current model progression algorithm applies a shared probability change threshold across eight diseases.

Different thoracic abnormalities may require different thresholds due to variation in prevalence, calibration, disease characteristics, and prediction distributions.

## 6. Limited Longitudinal Agreement

The observed mean resolution agreement F1-score of approximately 0.2263 indicates substantial room for improvement.

Further investigation is required before drawing conclusions regarding reliable automated disease progression assessment.

## 7. Temporal and Clinical Validation

Additional validation is required to establish:

- Reliability of chronological scan ordering.
- Robustness to irregular follow-up intervals.
- Patient-level independence across evaluation splits.
- Consistency of uncertain-label handling.
- Generalization across external datasets.
- Agreement with independently reviewed clinical annotations.

---

# Research Roadmap

## Phase 1 — Baseline Consolidation

- [x] Integrate three existing chest X-ray research projects.
- [x] Centralize benchmark definitions.
- [x] Establish Project A validation baseline.
- [x] Recompute Project B classification metrics.
- [x] Recompute Project C disease-specific AUROC.
- [x] Consolidate model prediction artifacts.
- [x] Generate research visualization artifacts.
- [x] Implement automated benchmark verification.
- [x] Document progression recomputation divergence.

## Phase 2 — Reproducibility Improvements

- [ ] Restore uncertainty-preserving disease labels.
- [ ] Regenerate reference progression artifacts.
- [ ] Resolve study identifier inconsistencies.
- [ ] Activate enforced Project A benchmark comparisons.
- [ ] Implement strict verification for missing artifacts.
- [ ] Remove unnecessary original-project dependencies.
- [ ] Introduce version-controlled dependency specifications.
- [ ] Validate execution from a clean repository clone.
- [ ] Add automated regression tests.

## Phase 3 — Model Optimization

- [ ] Train DenseNet-121 classification baseline.
- [ ] Evaluate EfficientNet-B0.
- [ ] Investigate weighted binary cross-entropy.
- [ ] Evaluate focal loss.
- [ ] Optimize AdamW hyperparameters.
- [ ] Implement disease-specific decision thresholds.
- [ ] Evaluate probability calibration methods.
- [ ] Conduct controlled architecture comparisons.

### Planned Experimental Matrix

| Experiment | Architecture | Loss Function | Objective |
|------------|--------------|---------------|-----------|
| E1 | ResNet-18 | Existing baseline | Reference performance |
| E2 | DenseNet-121 | BCE | Backbone comparison |
| E3 | DenseNet-121 | Weighted BCE | Class imbalance evaluation |
| E4 | DenseNet-121 | Focal Loss | Difficult-sample optimization |
| E5 | DenseNet-121 | Selected loss | Optimizer comparison |
| E6 | EfficientNet-B0 | Selected loss | Alternative architecture evaluation |

All proposed experiments should preserve consistent patient-level evaluation splits and use validation data for model selection.

## Phase 4 — Advanced Longitudinal Modeling

- [ ] Disease-specific progression thresholds.
- [ ] Temporal probability smoothing.
- [ ] First-versus-last study comparison.
- [ ] Variable observation-window analysis.
- [ ] Long Short-Term Memory networks.
- [ ] Gated Recurrent Units.
- [ ] Temporal attention mechanisms.
- [ ] Transformer-based longitudinal modeling.
- [ ] Time-aware disease progression estimation.

### Proposed Temporal Learning Architecture

```mermaid
flowchart TD
    A[Patient Radiographic History]

    A --> B[Study at Time 1]
    A --> C[Study at Time 2]
    A --> D[Study at Time N]

    B --> E[Shared CNN Encoder]
    C --> E
    D --> E

    E --> F[Temporal Feature Sequence]

    G[Time Interval Information] --> H[Temporal Learning Module]
    F --> H

    H --> I[Temporal Attention]
    I --> J[Patient Representation]

    J --> K[Disease Classification]
    J --> L[Progression Classification]
    J --> M[Resolution Prediction]

    classDef input fill:#164e63,stroke:#22d3ee,color:#fff
    classDef spatial fill:#312e81,stroke:#818cf8,color:#fff
    classDef temporal fill:#713f12,stroke:#facc15,color:#fff
    classDef output fill:#14532d,stroke:#4ade80,color:#fff

    class A,B,C,D,G input
    class E,F spatial
    class H,I,J temporal
    class K,L,M output
```

This architecture represents a proposed research extension and has not yet been implemented in the unified repository.

## Phase 5 — Explainable Artificial Intelligence

- [ ] Grad-CAM disease localization.
- [ ] Disease-specific activation maps.
- [ ] Longitudinal activation comparison.
- [ ] Region-of-interest extraction.
- [ ] Prediction confidence analysis.
- [ ] False-positive and false-negative case studies.
- [ ] Temporal explanation consistency.

## Phase 6 — Statistical Validation

- [ ] Patient-level bootstrap confidence intervals.
- [ ] Precision-recall curve analysis.
- [ ] Average precision evaluation.
- [ ] Calibration error measurement.
- [ ] Paired statistical model comparisons.
- [ ] Model ablation studies.
- [ ] Independent external validation.
- [ ] Subgroup performance analysis.

## Phase 7 — Research Publication

- [ ] Finalize experimental comparisons.
- [ ] Generate publication-quality figures.
- [ ] Complete reproducibility documentation.
- [ ] Prepare research methodology.
- [ ] Document experimental limitations.
- [ ] Prepare IEEE-format manuscript.
- [ ] Publish reproducible research artifacts where permitted.

---

# Research Contributions

The current framework provides the following research and engineering contributions.

1. **Unified Medical Imaging Benchmarking**

   A centralized framework integrating three independently developed chest X-ray classification projects.

2. **Multi-Task Evaluation Infrastructure**

   Support for binary, multi-class, and multi-label classification evaluation within a shared repository.

3. **Patient-Level Longitudinal Analysis**

   Implementation of chronological disease trajectory analysis using study-level predictions and probability changes.

4. **Model and Report Agreement Evaluation**

   Quantitative assessment of disease resolution agreement across 973 matched patient-disease pairs.

5. **Automated Benchmark Verification**

   A configurable verification harness supporting numerical tolerances, exact-count checks, and baseline establishment.

6. **Experimental Artifact Management**

   Centralized organization of prediction files, derived metrics, research figures, and artifact provenance.

7. **Investigation of Label Representation Sensitivity**

   Identification of substantial variation in longitudinal disease resolution counts caused by uncertain-label handling.

---

# Data Privacy and Ethical Considerations

This repository involves medical imaging research and potentially sensitive patient-derived information.

Researchers are responsible for ensuring compliance with applicable dataset agreements and institutional requirements.

- Obtain appropriate authorization before accessing restricted datasets.
- Preserve patient confidentiality throughout experimentation.
- Review derived artifacts for redistribution restrictions.
- Avoid publishing restricted medical images or patient-level records without authorization.
- Evaluate model performance across relevant patient subgroups.
- Document potential sources of bias and uncertainty.
- Maintain transparent reporting of experimental limitations.

The models and evaluation results presented in this repository are intended for academic research and methodological investigation.

They have not been validated for autonomous clinical diagnosis, treatment selection, or patient management.

---

# References and Resources

## Datasets

- [MIMIC-CXR-JPG — PhysioNet](https://physionet.org/content/mimic-cxr-jpg/)
- [MIMIC-CXR — PhysioNet](https://physionet.org/content/mimic-cxr/)

## Research Literature

- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- [Densely Connected Convolutional Networks](https://arxiv.org/abs/1608.06993)
- [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002)
- [Grad-CAM: Visual Explanations from Deep Networks](https://arxiv.org/abs/1610.02391)
- [CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels](https://arxiv.org/abs/1901.07031)
- [CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays](https://arxiv.org/abs/1711.05225)

## Technical Documentation

- [PyTorch](https://pytorch.org/)
- [Torchvision](https://pytorch.org/vision/stable/)
- [Scikit-learn](https://scikit-learn.org/)
- [Pandas](https://pandas.pydata.org/)
- [NumPy](https://numpy.org/)
- [Matplotlib](https://matplotlib.org/)

---

# Author

**Vignesh Balaji Ravichandran**

Master of Science in Computer Science  
Quinnipiac University

### Research Interests

- Artificial Intelligence
- Deep Learning
- Computer Vision
- Medical Image Analysis
- Explainable Artificial Intelligence
- Longitudinal Disease Modeling
- Clinical Machine Learning
- Reproducible Machine Learning Research

**GitHub:** [baloog](https://github.com/baloog)

**Repository:** [Thorassic_Unified](https://github.com/baloog/Thorassic_Unified)

---

## Research Status

**Current Phase:** Baseline Benchmarking and Reproducibility Validation

**Next Phase:** Model Optimization and Advanced Longitudinal Disease Modeling

**Long-Term Objective:** Develop an interpretable, reproducible deep learning framework for multi-label thoracic disease classification and longitudinal progression assessment using chest radiographic studies.

---

*This repository is part of an ongoing research effort investigating deep learning, temporal disease modeling, and reproducible evaluation in medical image analysis.*
