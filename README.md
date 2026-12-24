# Hybrid Radiomic and Deep Learning Approaches for MRI-Based Glioma Grading

Code, results, and figures for the paper:

> Lee A, Chang S, Gu X, Lam F, Kalra N, Zagzoog N, Park DJ, Chang SD. **Exploratory Comparison of Hybrid Radiomic and Deep Learning Approaches for Multi-Modal MRI-Based Glioma Grading.** *Cureus* (under review).

The study is a retrospective comparison of seven models for binary glioma grading — **lower-grade glioma (WHO CNS grades 2–3) vs. grade 4 glioma** — on the public [UCSF-PDGM](https://doi.org/10.7937/tcia.bdgf-8v37) dataset (495 patients; T1c, T2, FLAIR, ADC, and expert tumor segmentations). All models use the same stratified 70/15/15 patient-level split (seed 229) and are trained on the same 346 training patients.

## Results (held-out test set, n = 75: 60 grade 4, 15 lower-grade)

| Model | AUROC (95% CI) | Accuracy | Macro F1 | Sensitivity (grade 4) | Specificity (lower-grade) | DeLong p vs. pretrained SliceFormer |
|---|---|---|---|---|---|---|
| Logistic regression | 0.866 (0.707–0.974) | 0.867 | 0.792 | 0.917 | 0.667 | 0.18 |
| Random forest | 0.956 (0.904–0.990) | 0.907 | 0.850 | 0.950 | 0.733 | 1.00 |
| 3D ResNet | 0.894 (0.777–0.991) | 0.920 | 0.860 | 0.983 | 0.667 | 0.17 |
| 2D CNN + slice pooling | 0.930 (0.857–0.984) | 0.920 | 0.868 | 0.967 | 0.733 | 0.40 |
| SliceFormer (from scratch) | 0.924 (0.839–0.988) | 0.920 | 0.868 | 0.967 | 0.733 | 0.38 |
| SliceFormer (ImageNet-pretrained) | 0.956 (0.901–0.991) | 0.920 | 0.868 | 0.967 | 0.733 | reference |
| Fusion Mixture-of-Experts | 0.926 (0.847–0.982) | 0.907 | 0.850 | 0.950 | 0.733 | 0.34 |

Confidence intervals come from 2,000 class-stratified patient-level bootstrap resamples of the test set. AUROCs are compared with DeLong's test (exploratory; Holm-adjusted p = 1.00 for all six comparisons). Calibration (Brier score, intercept, slope) is in [`results/revision/calibration.csv`](results/revision/calibration.csv). This is an exploratory internal benchmark on one public cohort, and non-significant differences do not demonstrate equivalence. Full metrics with CIs for every model are in [`results/revision/test_metrics_bootstrap_delong.csv`](results/revision/test_metrics_bootstrap_delong.csv).

## Repository layout

```
.
├── train_logistic_regression_ucsf.py     # radiomic feature extraction + logistic regression
├── train_random_forest_ucsf.py           # random forest on the radiomic features
├── train_resnet_ucsf.py                  # 3D ResNet on 5-channel 96³ volumes
├── train_slice_pooling_cnn_ucsf.py       # 2D CNN + mean/max slice pooling (32 axial slices)
├── train_slice_transformer_ucsf.py       # SliceFormer trained from scratch
├── train_pretrained_slice_transformer_ucsf.py  # SliceFormer with ImageNet-pretrained ResNet18 encoder
├── train_mixture_of_experts_ucsf.py      # FusionMoE (radiomic MLP + CNN–Transformer imaging expert + gate)
├── interpret_*.py                        # slice-occlusion and random-forest feature-importance analyses
├── revision_stats.py                     # bootstrap CIs, DeLong tests, per-class metrics (Tables 1–2)
├── revision2_stats.py                    # Holm adjustment, calibration, FusionMoE gate distribution (Table 6, Figure 5)
├── occlusion_cohort_summary.py           # cohort-level summary of slice occlusion (all 75 test patients)
├── make_revision_figures.py              # Figures 1–4
├── requirements_analysis_lock.txt        # pinned environment for all CPU analyses
├── *.sbatch, submit_*.sh, run_*.sh       # Slurm job and submission scripts (Stanford FarmShare)
├── requirements_*.txt                    # Python dependencies per model family
├── results/
│   ├── radiomic_features.csv             # 195 handcrafted features for all 495 patients
│   ├── original/<model>/                 # metrics, test predictions, splits, training histories
│   ├── revision/                         # train-only (no-refit) classical models, refit comparison, statistics
│   └── interpretability/                 # slice-occlusion summary and example panels
└── figures/                              # manuscript figures
```

## Data

The MRI data are **not** included. Download UCSF-PDGM (version 5) from The Cancer Imaging Archive:

> Calabrese E, Villanueva-Meyer J, Rudie J, et al. The University of California San Francisco Preoperative Diffuse Glioma MRI (UCSF-PDGM). *The Cancer Imaging Archive.* 2022. doi:10.7937/tcia.bdgf-8v37

Place the scans and metadata in the repository root so the default paths resolve:

```
UCSF-PDGM-v5/UCSF-PDGM-XXXX_nifti/...
UCSF-PDGM-metadata_v5.csv
```

Six follow-up scans in the metadata (`*_FU*`) are not matched to image folders, which leaves 495 baseline patients.

`results/radiomic_features.csv` contains the derived radiomic features. It is enough to reproduce the logistic-regression and random-forest results without downloading the imaging data.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements_logreg.txt          # classical models + statistics
pip install -r requirements_resnet.txt          # deep learning models (adds PyTorch)
pip install matplotlib                          # figures
```

For an exact environment for the CPU analyses (classical models, statistics, calibration, occlusion summary, figures), use the lock file:

```bash
pip install -r requirements_analysis_lock.txt   # Python 3.13
```

The classical-model predictions and all statistics are identical under this lock file and under the earlier environment (scikit-learn 1.10.0, SciPy 1.16, NumPy 2.3, pandas 2.3). The deep learning models were trained on Stanford FarmShare with PyTorch ≥ 2.6 and Python 3.14 on a single NVIDIA GPU; that environment's exact package versions were not recorded.

**Determinism.** All scripts seed Python, NumPy, and PyTorch with 229, and PyTorch derives each data-loader worker's seed from this state. cuDNN benchmark mode and mixed precision are enabled for the deep learning models, so GPU retraining is not bit-for-bit deterministic and may give slightly different predictions. The saved test predictions in `results/` reproduce every number in the paper exactly.

## Reproducing the results

### Classical models (no imaging data needed)

```bash
# Logistic regression and random forest, trained on the training set only (as reported in the paper)
python train_logistic_regression_ucsf.py --cache-features results/radiomic_features.csv \
    --out-dir outputs/logreg_baseline --no-refit
python train_random_forest_ucsf.py --feature-csv results/radiomic_features.csv \
    --out-dir outputs/random_forest_baseline --no-refit
```

Without `--no-refit`, the selected model is refit on training + validation data before testing. That was the protocol in the original submission; both versions are compared in Table 5 of the paper. To re-extract features from the images instead, omit the feature-table argument and pass `--data-dir UCSF-PDGM-v5 --label-csv UCSF-PDGM-metadata_v5.csv --id-col ID --grade-col "WHO CNS Grade"`.

### Deep learning models (GPU and imaging data required)

Each model has a Slurm job script and a submission helper, for example:

```bash
bash submit_pretrained_slice_transformer_farmshare.sh   # or: sbatch pretrained_slice_transformer_job.sbatch
```

The scripts can also be run directly, e.g. `python train_pretrained_slice_transformer_ucsf.py --help`. All models use AdamW with cosine scheduling, balanced sampling, class-weighted cross-entropy, at most 60 epochs, and early stopping after 15 epochs without improvement in validation balanced accuracy. Preprocessed slice stacks are cached on first use. By default the pretrained SliceFormer reuses the SlicePool cache (`outputs/slice_pooling_cnn/slice_cache`), so running SlicePool first avoids preprocessing twice.

### Statistics and figures

```bash
python revision_stats.py          # writes results/revision/test_metrics_bootstrap_delong.csv
python revision2_stats.py         # Holm-adjusted p-values, calibration, gate weights; figures/fig5_calibration_gating.png
python occlusion_cohort_summary.py  # cohort-level occlusion summary (needs the tumor masks from the imaging data)
python make_revision_figures.py   # writes figures/ (Figure 1 needs the imaging data)
```

`revision_stats.py` and `revision2_stats.py` read the saved test predictions in `results/`, so they reproduce Tables 1, 2, and 6 and Figure 5 without retraining anything.

## Version used for the paper

The results in the paper correspond to release **v2.0** of this repository. Later commits, if any, will not change that release.

## Citation

If you use this code, please cite the paper above and the UCSF-PDGM dataset.
