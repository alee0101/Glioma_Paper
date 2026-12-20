"""Revision statistics: point metrics, stratified bootstrap 95% CIs, and DeLong tests
on the held-out test set (n=75) for every model. Usage: python revision_stats.py"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, accuracy_score, precision_recall_fscore_support

OUT = Path("results/original"); REV = Path("results/revision")
MODELS = {
    "Logistic Regression (train+val refit, original)": OUT / "logreg_baseline",
    "Random Forest (train+val refit, original)": OUT / "random_forest_baseline",
    "Logistic Regression": REV / "lr_norefit",
    "Random Forest": REV / "rf_norefit",
    "3D ResNet": OUT / "resnet_baseline",
    "2D CNN + Slice Pooling": OUT / "slice_pooling_cnn",
    "Scratch SliceFormer": OUT / "slice_transformer_results",
    "Pretrained SliceFormer": OUT / "pretrained_slice_transformer_results",
    "Fusion Mixture-of-Experts": OUT / "mixture_of_experts_results",
}
REF = "Pretrained SliceFormer"; B = 2000; rng = np.random.default_rng(229)

def point(y, p, yhat):
    pr, rc, f1, _ = precision_recall_fscore_support(y, yhat, average="macro", zero_division=0)
    return dict(AUROC=roc_auc_score(y, p), Accuracy=accuracy_score(y, yhat), MacroPrecision=pr,
                MacroRecall=rc, MacroF1=f1, Sensitivity=np.mean(yhat[y == 1] == 1),
                Specificity=np.mean(yhat[y == 0] == 0))

def delong(y, p1, p2):
    pos, neg = y == 1, y == 0
    def comps(p):
        X, Y = p[pos], p[neg]
        psi = (X[:, None] > Y[None, :]) + 0.5 * (X[:, None] == Y[None, :])
        return psi.mean(), psi.mean(1), psi.mean(0)
    a1, v10_1, v01_1 = comps(p1); a2, v10_2, v01_2 = comps(p2)
    S10 = np.cov(np.vstack([v10_1, v10_2])); S01 = np.cov(np.vstack([v01_1, v01_2]))
    S = S10 / pos.sum() + S01 / neg.sum()
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    if var <= 0: return a1 - a2, 1.0
    z = (a1 - a2) / np.sqrt(var); return a1 - a2, 2 * stats.norm.sf(abs(z))

preds = {k: pd.read_csv(v / "test_predictions.csv").sort_values("subject_id").reset_index(drop=True)
         for k, v in MODELS.items()}
ids = preds[REF]["subject_id"].to_numpy(); y = preds[REF]["true_label"].to_numpy()
for k, d in preds.items():
    assert (d["subject_id"].to_numpy() == ids).all() and (d["true_label"].to_numpy() == y).all(), k
pos_i, neg_i = np.where(y == 1)[0], np.where(y == 0)[0]
boot_idx = [np.r_[rng.choice(pos_i, len(pos_i)), rng.choice(neg_i, len(neg_i))] for _ in range(B)]

rows = []
for k, d in preds.items():
    p, yhat = d["prob_high_grade"].to_numpy(), d["pred_label"].to_numpy()
    pt = point(y, p, yhat)
    bs = pd.DataFrame([point(y[i], p[i], yhat[i]) for i in boot_idx])
    row = {"Model": k}
    for m, v in pt.items():
        lo, hi = np.percentile(bs[m], [2.5, 97.5]); row[m] = v; row[m + "_lo"] = lo; row[m + "_hi"] = hi
    if k != REF:
        diff, pval = delong(y, preds[REF]["prob_high_grade"].to_numpy(), p)
        row["AUROC_diff_vs_SliceFormer"] = diff; row["DeLong_p_vs_SliceFormer"] = pval
    row["TP"] = int(((yhat == 1) & (y == 1)).sum()); row["FN"] = int(((yhat == 0) & (y == 1)).sum())
    row["TN"] = int(((yhat == 0) & (y == 0)).sum()); row["FP"] = int(((yhat == 1) & (y == 0)).sum())
    rows.append(row)
res = pd.DataFrame(rows); REV.mkdir(exist_ok=True)
res.to_csv(REV / "test_metrics_bootstrap_delong.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
print(res[["Model", "AUROC", "AUROC_lo", "AUROC_hi", "Accuracy", "MacroPrecision", "MacroRecall", "MacroF1",
           "Sensitivity", "Specificity", "DeLong_p_vs_SliceFormer", "TP", "FN", "TN", "FP"]].round(3).to_string())
