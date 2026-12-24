"""Round-2 revision analyses on the fixed held-out test predictions (n=75):
(1) Holm-adjusted DeLong p-values for the six comparisons against the pretrained SliceFormer,
(2) calibration (Brier score, calibration intercept and slope, binned reliability curves),
(3) distribution of the FusionMoE tabular (radiomic) gate weight.
Usage: python revision2_stats.py   (run after revision_stats.py)"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

OUT = Path("results/original"); REV = Path("results/revision")
FIG = Path("figures"); FIG.mkdir(parents=True, exist_ok=True)
MODELS = {
    "Logistic Regression": REV / "lr_norefit",
    "Random Forest": REV / "rf_norefit",
    "3D ResNet": OUT / "resnet_baseline",
    "2D CNN + Slice Pooling": OUT / "slice_pooling_cnn",
    "Scratch SliceFormer": OUT / "slice_transformer_results",
    "Pretrained SliceFormer": OUT / "pretrained_slice_transformer_results",
    "Fusion Mixture-of-Experts": OUT / "mixture_of_experts_results",
}

# (1) Holm adjustment of the six DeLong tests (prespecified family: all comparisons vs. reference)
st = pd.read_csv(REV / "test_metrics_bootstrap_delong.csv")
fam = st[st.Model.isin(MODELS) & st.DeLong_p_vs_SliceFormer.notna()][["Model", "DeLong_p_vs_SliceFormer"]].copy()
fam = fam.sort_values("DeLong_p_vs_SliceFormer").reset_index(drop=True)
m = len(fam); adj = []; running = 0.0
for i, p in enumerate(fam.DeLong_p_vs_SliceFormer):
    running = max(running, min(1.0, (m - i) * p)); adj.append(running)
fam["Holm_p"] = adj
fam.to_csv(REV / "delong_holm.csv", index=False)
print(fam.to_string(index=False))


# (2) Calibration
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

def nll(beta, x, y, offset=False):
    eta = beta[0] + (x if offset else beta[1] * x)
    return np.sum(np.logaddexp(0, eta) - y * eta)

rows = []; curves = {}
for name, d in MODELS.items():
    df = pd.read_csv(d / "test_predictions.csv")
    y = df.true_label.to_numpy(); p = df.prob_high_grade.to_numpy(); lp = logit(p)
    brier = np.mean((p - y) ** 2)
    slope_fit = minimize(nll, [0.0, 1.0], args=(lp, y), method="BFGS")
    citl = minimize(lambda b: nll([b[0]], lp, y, offset=True), [0.0], method="BFGS")
    q = np.quantile(p, np.linspace(0, 1, 6)); bins = np.clip(np.searchsorted(q[1:-1], p, side="right"), 0, 4)
    curves[name] = [(p[bins == b].mean(), y[bins == b].mean()) for b in range(5) if np.any(bins == b)]
    rows.append(dict(Model=name, Brier=brier, Brier_prevalence_only=np.mean((y.mean() - y) ** 2),
                     Calibration_intercept=citl.x[0], Calibration_slope=slope_fit.x[1],
                     Mean_predicted=p.mean(), Observed_prevalence=y.mean()))
cal = pd.DataFrame(rows); cal.to_csv(REV / "calibration.csv", index=False)
print(cal.round(3).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
ax = axes[0]; ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1, label="Perfect calibration")
for name, pts in curves.items():
    xs, ys = zip(*pts); ax.plot(xs, ys, marker="o", ms=4, lw=1.3, label=name)
ax.set_xlabel("Mean predicted probability of grade 4 (quintile bins)"); ax.set_ylabel("Observed fraction grade 4")
ax.set_title("(a) Reliability curves, test set (n = 75)", fontsize=10); ax.legend(fontsize=7, loc="lower right")
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)

# (3) FusionMoE gating distribution
moe = pd.read_csv(MODELS["Fusion Mixture-of-Experts"] / "test_predictions.csv")
g = moe.tabular_gate_weight
def summ(s, label):
    return dict(Group=label, n=len(s), mean=s.mean(), median=s.median(), q1=s.quantile(.25), q3=s.quantile(.75),
                min=s.min(), max=s.max(), frac_above_0_5=(s > 0.5).mean())
moe["correct"] = moe.pred_label == moe.true_label
gs = pd.DataFrame([summ(g, "All test patients"), summ(g[moe.true_label == 1], "Grade 4"),
                   summ(g[moe.true_label == 0], "Grades 2-3"), summ(g[moe.correct], "Correctly classified"),
                   summ(g[~moe.correct], "Misclassified")])
gs.to_csv(REV / "moe_gate_distribution.csv", index=False)
print(gs.round(3).to_string(index=False))

ax = axes[1]
data = [g[moe.true_label == 0], g[moe.true_label == 1]]
ax.boxplot(data, widths=0.5, showfliers=False)
rng = np.random.default_rng(229)
for i, s in enumerate(data, start=1):
    ax.scatter(i + rng.uniform(-0.12, 0.12, len(s)), s, s=12, alpha=0.6, c="#1f77b4")
ax.set_xticks([1, 2], [f"Grades 2-3 (n = {len(data[0])})", f"Grade 4 (n = {len(data[1])})"])
ax.axhline(0.5, ls="--", c="grey", lw=1)
ax.set_ylabel("Tabular (radiomic) expert gate weight"); ax.set_ylim(0, 1)
ax.set_title("(b) FusionMoE gate weights, test set", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fig5_calibration_gating.png", dpi=200)
print("wrote", FIG / "fig5_calibration_gating.png")
