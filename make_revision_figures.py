"""Regenerate manuscript figures for the revision. Usage: python make_revision_figures.py"""
from pathlib import Path
import numpy as np, pandas as pd, nibabel as nib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, confusion_matrix

OUT = Path("results/original"); REV = Path("results/revision"); FIG = Path("figures"); FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"})

# ---------- Figure 1: representative cases with labelled columns and scale bar ----------
def load(sid, name):
    img = nib.load(f"UCSF-PDGM-v5/{sid}_nifti/{sid}_{name}.nii.gz")
    return np.asarray(img.dataobj, dtype=np.float32), img.header.get_zooms()

cases = [("UCSF-PDGM-0236", "Lower-grade glioma\n(WHO CNS grade 2)"), ("UCSF-PDGM-0004", "Grade 4 glioma\n(WHO CNS grade 4)")]
mods = [("tumor_segmentation", "Tumor mask"), ("ADC", "ADC"), ("FLAIR_bias", "FLAIR"), ("T1c_bias", "T1c"), ("T2_bias", "T2")]
fig, axes = plt.subplots(2, 5, figsize=(15, 6.6))
for r, (sid, label) in enumerate(cases):
    mask, zooms = load(sid, "tumor_segmentation")
    z = int(np.argmax((mask > 0).sum(axis=(0, 1))))
    brain, _ = load(sid, "brain_segmentation")
    ys, xs = np.where(brain[:, :, z] > 0); pad = 6
    y0, y1, x0, x1 = max(ys.min() - pad, 0), ys.max() + pad, max(xs.min() - pad, 0), xs.max() + pad
    for c, (m, title) in enumerate(mods):
        vol, _ = load(sid, m); sl = vol[:, :, z]
        ax = axes[r, c]
        if m == "tumor_segmentation":
            ax.imshow(np.rot90((sl > 0)[y0:y1, x0:x1].astype(float)), cmap="gray", vmin=0, vmax=1)
        else:
            lo, hi = np.percentile(sl[brain[:, :, z] > 0], [1, 99])
            ax.imshow(np.rot90(np.clip(sl, lo, hi)[y0:y1, x0:x1]), cmap="gray")
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0: ax.set_title(title, fontsize=14, fontweight="bold")
        if c == 0: ax.set_ylabel(label, fontsize=12)
        h = x1 - x0; bar = 50 / zooms[1]  # 5 cm
        ax.plot([6, 6 + bar], [h - 8, h - 8], color="yellow", lw=3)
        ax.text(6 + bar / 2, h - 12, "5 cm", color="yellow", ha="center", va="bottom", fontsize=9)
        ax.text(4, 10, f"axial z={z}", color="white", fontsize=8, va="top")
plt.tight_layout(); plt.savefig(FIG / "fig1_cases.png", dpi=200); plt.close()

# ---------- Figure 2: ROC curves (enlarged, AUROC with 95% CI in legend) ----------
stats = pd.read_csv(REV / "test_metrics_bootstrap_delong.csv").set_index("Model")
roc_models = {"Logistic Regression": REV / "lr_norefit", "Random Forest": REV / "rf_norefit",
              "3D ResNet": OUT / "resnet_baseline", "2D CNN + Slice Pooling": OUT / "slice_pooling_cnn",
              "Scratch SliceFormer": OUT / "slice_transformer_results",
              "Pretrained SliceFormer": OUT / "pretrained_slice_transformer_results",
              "Fusion Mixture-of-Experts": OUT / "mixture_of_experts_results"}
colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#000000", "#8c564b"]
styles = ["-", "-", "--", "--", "-.", "-", ":"]
fig, ax = plt.subplots(figsize=(8, 7.5))
for (name, d), col, ls in zip(roc_models.items(), colors, styles):
    t = pd.read_csv(d / "test_predictions.csv")
    fpr, tpr, _ = roc_curve(t.true_label, t.prob_high_grade)
    s = stats.loc[name]
    ax.plot(fpr, tpr, color=col, ls=ls, lw=2.4 if name in ("Pretrained SliceFormer", "Random Forest") else 1.7,
            label=f"{name}: {s.AUROC:.3f} ({s.AUROC_lo:.3f}–{s.AUROC_hi:.3f})")
ax.plot([0, 1], [0, 1], color="gray", lw=1)
ax.set_xlabel("False positive rate (1 − specificity)", fontsize=13); ax.set_ylabel("True positive rate (sensitivity)", fontsize=13)
ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.01); ax.grid(alpha=0.3)
ax.legend(loc="lower right", fontsize=10, title="Model: AUROC (95% bootstrap CI)", title_fontsize=10, framealpha=0.95)
plt.tight_layout(); plt.savefig(FIG / "fig2_roc.png", dpi=200); plt.close()

# ---------- Figure 3: SliceFormer loss curves + confusion matrix ----------
h = pd.read_csv(OUT / "pretrained_slice_transformer_results" / "training_history.csv")
t = pd.read_csv(OUT / "pretrained_slice_transformer_results" / "test_predictions.csv")
cm = confusion_matrix(t.true_label, t.pred_label, labels=[0, 1])
fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.35, 1]})
a.plot(h.epoch, h.train_loss, lw=2, label="Training"); a.plot(h.epoch, h.val_loss, lw=2, label="Validation")
best = int(h.loc[h.val_balanced_accuracy.idxmax(), "epoch"])
a.axvline(best, color="gray", ls="--", lw=1); a.text(best + 0.4, a.get_ylim()[1] * 0.93, "selected\ncheckpoint", fontsize=9, color="gray", va="top")
a.set_xlabel("Epoch", fontsize=12); a.set_ylabel("Class-weighted cross-entropy loss", fontsize=12)
a.set_title("(a) Pretrained SliceFormer loss", fontsize=13); a.legend(fontsize=11); a.grid(alpha=0.3)
pct = cm / cm.sum(1, keepdims=True) * 100
b.imshow(pct, cmap="Blues", vmin=0, vmax=100)
for i in range(2):
    for j in range(2):
        b.text(j, i, f"{cm[i, j]}\n({pct[i, j]:.1f}%)", ha="center", va="center", fontsize=14,
               color="white" if pct[i, j] > 50 else "black")
ticks = ["Lower-grade\n(2–3)", "Grade 4"]
b.set_xticks([0, 1], ticks); b.set_yticks([0, 1], ticks)
b.set_xlabel("Predicted", fontsize=12); b.set_ylabel("True (histopathology)", fontsize=12)
b.set_title("(b) Test confusion matrix (n = 75)", fontsize=13)
plt.tight_layout(); plt.savefig(FIG / "fig3_training_confusion.png", dpi=200); plt.close()
print("best epoch", best)

# ---------- Figure 4: occlusion examples ----------
I = Path("results/interpretability/pretrained_slice_transformer")
fig, axes = plt.subplots(2, 1, figsize=(11, 11.5))
for ax, (sid, title) in zip(axes, [("UCSF-PDGM-0146", "(a) Correctly classified grade 4 patient (predicted P(grade 4) = 0.99)"),
                                   ("UCSF-PDGM-0537", "(b) Misclassified grade 4 patient (predicted P(grade 4) = 0.04)")]):
    ax.imshow(plt.imread(I / f"{sid}_top_slices.png")); ax.axis("off"); ax.set_title(title, fontsize=13, loc="left")
plt.tight_layout(); plt.savefig(FIG / "fig4_occlusion.png", dpi=170); plt.close()
