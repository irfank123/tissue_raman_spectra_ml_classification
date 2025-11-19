# Tissue Classification with Raman Spectral Data

This repository contains the full workflow used to differentiate bovine tissues
(bone, bone marrow, fat, muscle) from their Raman spectra.

## About

- **Goal**: provide a reproducible pipeline that starts with raw spectra from a
  fiber-optic Raman probe and ends with interpretable tissue classification
  models suitable for publication-grade analysis.
- **Dataset**: curated spectra from healthy ex vivo bovine tissues, organized by
  tissue type and sample, with preprocessing scripts to recreate the cleaned
  dataset under `data/processed/`.
- **Methods**: combines robust preprocessing (smoothing, baseline correction,
  normalization) with classical ML (logistic regression, SVM, random forest) and
  modern deep learning (1D CNN) workflows.
- **Interpretability**: emphasizes feature-importance exports, coefficient maps,
  and confusion-matrix summaries so the Raman shifts driving predictions remain
  transparent.
- **Reproducibility**: ships conda environment specs, configurable path blocks,
  and documentation describing how to rerun each stage end-to-end.

---
## 1. Data Preparation Pipeline

The raw exports from the fiber-optic Raman probe pass through three stages.

1. **Pre-baseline processing (`preprocessing/pipelines/data_preprocess_before_baseline.py`)**
   - Organizes spectra by tissue/sample.
   - Applies smoothing (Savitzky–Golay, LOWESS, Gaussian, or mean filtering from `preprocessing/smoothing/`).
   - Handles cosmic-ray removal and wavelength alignment.

2. **Baseline correction (`preprocessing/baseline/Raman_baseline_correction.py`)**
   - Uses a BubbleFill-inspired algorithm to remove fluorescence background.
   - Truncates spectra to the fingerprint region (≈350–1900 cm⁻¹).

3. **Post-baseline processing (`preprocessing/pipelines/data_process_afterbaseline.py`)**
   - Normalizes the corrected spectra.
   - Renames files with a consistent schema (`<tissue>_<sample>_<spectrum>.csv`).
   - Exports the clean dataset directly to `data/processed/<Tissue>/Sample N/`.

Everything under `data/processed/` (the tissue folders) is ready for model
training. If you have fresh raw spectra, rerun the scripts in this order.

---
## 2. Modeling Workflows

The directory structure separates exploratory experiments from the
publication-ready pipelines:

```
models/
├── initial_experiments/      # logistic regression, RF, early CNN/SVM trials
└── advanced_workflows/       # final CNN + SVM implementations
```

### 2.1 CNN (models/advanced_workflows/cnn_kfold_pipeline.py)

| Component            | Details                                                                 |
|----------------------|-------------------------------------------------------------------------|
| Architecture         | 3 Conv1D blocks (kernel size 7) + BatchNorm + MaxPool, GAP, Dense(64).  |
| Loss & Optimizer     | Categorical focal loss (γ=2.0), Adam (lr=1e-4, clipnorm=1.0).           |
| Splitting strategy   | Sample-dependent split: 5 train + 1 test sample per tissue, repeated 30 iterations. |
| Inner validation     | StratifiedKFold on training spectra with EarlyStopping/ModelCheckpoint. |
| Outputs              | Iteration-wise metrics, aggregated confusion matrices, gradient-based feature importance CSV/plots. |

### 2.2 SVM (models/advanced_workflows/svm_kfold_pipeline.py)

| Component            | Details                                                                 |
|----------------------|-------------------------------------------------------------------------|
| Pipeline             | StandardScaler + linear SVC (probability=True).                         |
| Hyperparameter search| GridSearchCV over C / kernel using GroupKFold (grouped by sample IDs).  |
| Outer evaluation     | Same 5-train / 1-test sample split, repeated 30 iterations.             |
| Interpretability     | Coefficient-based importance per class (OvR/OvO) + CSV exports.         |
| Reporting            | Mean ± SD for accuracy, sensitivity, specificity, per-class metrics.    |

**Running either workflow**
1. Create the environment:
   - `conda env create -f environment.yml  &&  conda activate raman-ml` (streamlined stack).
   - or `conda env create -f dl_tt_env.yml && conda activate dl_tt` to recreate the exact lab
     environment (`dl_tt_env.yml` is the original config used for the published experiments).
2. Open the script you want to run and update the `CONFIG['paths']` block:
   ```python
   "paths": {
       "data": "data/processed",
       "results_base": "/absolute/path/where/outputs/should/go"
   }
   ```
   Results are intentionally written outside the repo (large models, plots, JSON logs).
3. Execute: `python models/advanced_workflows/cnn_kfold_pipeline.py`
   (or swap in `svm_kfold_pipeline.py`).
4. Inspect the generated `iteration_xx/` folders, `final_results.json`, and
   visualization assets in your chosen output directory.

---
## 3. Citation

If this workflow helps your research, please cite:

> Soha Yousuf, Mohamed Irfan Karukappadath, Azhar Zam.  
> _Differentiation of Healthy Ex Vivo Bovine Tissues Using Raman Spectroscopy and Interpretable Machine Learning._  
> *Lasers in Surgery and Medicine*, 2025; 57:517–527. DOI: 10.1002/lsm.70031.