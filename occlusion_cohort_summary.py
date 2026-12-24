"""Cohort-level summary of the slice-occlusion analysis for the pretrained SliceFormer (all 75 test patients).
Uses the per-patient occlusion output of interpret_pretrained_transformer_ucsf.py (subject_occlusion_summary.csv)
and the cached 32-slice stacks (last channel = tumor mask). For patients whose stacks are not cached, the tumor content of
each selected slice is recovered from the mask with the same crop and slice-selection rules used for training. No model inference is performed here.
Measures (defined after the occlusion run, i.e. post hoc):
  top_slice_has_tumor : the most important slice contains >= 1 tumor-mask pixel
  concentration       : top-slice importance / sum of slice importances (requires per-slice importances; here
                        approximated as top_slice_importance / (32 * mean_slice_importance))
Usage: python occlusion_cohort_summary.py"""
from pathlib import Path
import joblib, numpy as np, pandas as pd
from scipy import ndimage
import train_resnet_ucsf as R
import train_slice_pooling_cnn_ucsf as SP
# The training scripts import torch; inject the numpy/scipy helpers so the preprocessing runs without it.
for _n in ("crop_bounds", "find_modality_file", "load_nifti", "robust_normalize"):
    setattr(SP, _n, getattr(R, _n))
import nibabel as nib
SP.np, SP.ndimage = np, ndimage
R.np, R.nib, R.ndimage = np, nib, ndimage
find_subject_dirs, SubjectCase, preprocess_case_to_slices = R.find_subject_dirs, R.SubjectCase, SP.preprocess_case_to_slices

SUMMARY = Path("results/interpretability/pretrained_slice_transformer/subject_occlusion_summary.csv")
CACHE = Path("outputs/slice_pooling_cnn/slice_cache")
DATA = Path("UCSF-PDGM-v5"); OUT = Path("results/revision")
MODS = ["T1c_bias", "T2_bias", "FLAIR_bias", "ADC"]

df = pd.read_csv(SUMMARY)
dirs = find_subject_dirs(DATA)
rows = []
for r in df.itertuples():
    path = CACHE / f"{r.subject_id}_{'-'.join(MODS)}_32s_160px.joblib"
    if path.exists():
        tumor_per_slice = joblib.load(path)[:, -1].reshape(32, -1).sum(1)
    else:
        # Slice selection depends only on the tumor mask, so only the mask is needed to recover which
        # of the 32 selected slices contain tumor (same crop_bounds / select_slice_indices as training).
        mask = R.load_nifti(R.find_modality_file(dirs[r.subject_id], r.subject_id, "tumor_segmentation")) > 0
        crop = mask[R.crop_bounds(mask, 16, mask.shape)]
        z = SP.select_slice_indices(crop.astype(np.float32), 32)
        tumor_per_slice = crop[:, :, z].reshape(-1, 32).sum(0)
    total = 32 * r.mean_slice_importance
    rows.append(dict(subject_id=r.subject_id, true_label=r.true_label, pred_label=r.pred_label,
                     correct=int(r.true_label == r.pred_label), top_slice=r.top_slice,
                     top_slice_importance=r.top_slice_importance,
                     top_slice_has_tumor=int(tumor_per_slice[r.top_slice] > 0),
                     n_tumor_slices=int((tumor_per_slice > 0).sum()),
                     concentration=(r.top_slice_importance / total) if total > 0 else np.nan))
res = pd.DataFrame(rows); res.to_csv(OUT / "occlusion_cohort_per_patient.csv", index=False)

def summ(d, label):
    return dict(Group=label, n=len(d), top_slice_has_tumor=d.top_slice_has_tumor.mean(),
                tumor_slice_fraction=(d.n_tumor_slices / 32).mean(),
                median_top_importance=d.top_slice_importance.median(),
                iqr_top_importance=f"{d.top_slice_importance.quantile(.25):.3f}-{d.top_slice_importance.quantile(.75):.3f}",
                median_concentration=d.concentration.median())
s = pd.DataFrame([summ(res, "All test patients"), summ(res[res.correct == 1], "Correctly classified"),
                  summ(res[res.correct == 0], "Misclassified"),
                  summ(res[res.true_label == 1], "Grade 4"), summ(res[res.true_label == 0], "Grades 2-3")])
s.to_csv(OUT / "occlusion_cohort_summary.csv", index=False)
print(s.round(3).to_string(index=False))
print(res[res.correct == 0].round(3).to_string(index=False))
