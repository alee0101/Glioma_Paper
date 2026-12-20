#!/usr/bin/env python3
"""
Logistic regression baseline for UCSF-PDGM glioma grade classification.

The script builds patient-level handcrafted MRI features, performs a stratified
70/15/15 train/validation/test split, tunes logistic regression hyperparameters
on validation data, and reports final test metrics.

Expected label CSV columns:
  - a subject/patient id column, e.g. "subject_id" with values like UCSF-PDGM-0001
  - a grade/label column containing low/high grade labels or WHO grades

For this CS229 project, WHO CNS grades 2 and 3 are encoded as low grade (0),
and WHO CNS grade 4 is encoded as high grade (1).

If no label CSV is available, run with --make-label-template to create one.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import joblib
    import nibabel as nib
    import numpy as np
    import pandas as pd
    from scipy import ndimage
    from sklearn.decomposition import PCA
    from sklearn.feature_selection import SelectKBest, f_classif
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_recall_curve,
        roc_auc_score,
    )
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    MISSING_DEPENDENCY = None
except ModuleNotFoundError as exc:
    MISSING_DEPENDENCY = exc.name


SUBJECT_RE = re.compile(r"UCSF-PDGM-(\d{3,4})")
DEFAULT_MODALITIES = ("T1c_bias", "T2_bias", "FLAIR_bias", "ADC")
LOW_GRADE_VALUES = {
    "low",
    "low grade",
    "low-grade",
    "lg",
    "lgg",
    "grade 2",
    "grade ii",
    "ii",
    "2",
    "grade 3",
    "grade iii",
    "iii",
    "3",
}
HIGH_GRADE_VALUES = {
    "high",
    "high grade",
    "high-grade",
    "hg",
    "hgg",
    "grade 4",
    "grade iv",
    "iv",
    "4",
}


@dataclass(frozen=True)
class SubjectCase:
    subject_id: str
    case_dir: Path
    label: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a logistic-regression glioma grade baseline on UCSF-PDGM NIfTI data."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("UCSF-PDGM-v5"))
    parser.add_argument("--label-csv", type=Path, default=None)
    parser.add_argument("--id-col", default=None, help="Subject id column in label CSV.")
    parser.add_argument("--grade-col", default=None, help="Grade/label column in label CSV.")
    parser.add_argument(
        "--modalities",
        nargs="+",
        default=list(DEFAULT_MODALITIES),
        help="Modalities to use. Names are matched against files like *_T1c_bias.nii.gz.",
    )
    parser.add_argument("--mask-name", default="tumor_segmentation")
    parser.add_argument("--seed", type=int, default=229)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/logreg_baseline"))
    parser.add_argument("--cache-features", type=Path, default=None)
    parser.add_argument("--force-rebuild-cache", action="store_true")
    parser.add_argument(
        "--no-refit",
        action="store_true",
        help="Evaluate the train-only model on test (no refit on train+validation), matching the deep learning protocol.",
    )
    parser.add_argument("--make-label-template", type=Path, default=None)
    parser.add_argument("--threshold-metric", choices=("f1", "balanced_accuracy"), default="f1")
    parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Optional small run for debugging the pipeline.",
    )
    return parser.parse_args()


def subject_id_from_path(path: Path) -> str | None:
    match = SUBJECT_RE.search(path.name)
    if not match:
        return None
    return f"UCSF-PDGM-{int(match.group(1)):04d}"


def find_subject_dirs(data_dir: Path) -> dict[str, Path]:
    subject_dirs: dict[str, Path] = {}
    for path in sorted(data_dir.glob("*_nifti")):
        subject_id = subject_id_from_path(path)
        if subject_id is None:
            continue
        if "_FU" in path.name:
            continue
        subject_dirs.setdefault(subject_id, path)
    return subject_dirs


def write_label_template(data_dir: Path, output_csv: Path) -> None:
    subject_dirs = find_subject_dirs(data_dir)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["subject_id", "grade"])
        writer.writeheader()
        for subject_id in sorted(subject_dirs):
            writer.writerow({"subject_id": subject_id, "grade": ""})
    print(f"Wrote label template for {len(subject_dirs)} subjects: {output_csv}")


def autodetect_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    normalized = {col.lower().strip().replace(" ", "_"): col for col in columns}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    for col in columns:
        name = col.lower()
        if any(candidate in name for candidate in candidates):
            return col
    return None


def normalize_subject_id(value: Any) -> str:
    text = str(value).strip()
    match = SUBJECT_RE.search(text)
    if match:
        return f"UCSF-PDGM-{int(match.group(1)):04d}"
    digits = re.sub(r"\D", "", text)
    if digits:
        return f"UCSF-PDGM-{int(digits):04d}"
    return text


def grade_to_binary(value: Any) -> int | None:
    if pd.isna(value):
        return None
    text = str(value).strip().lower()
    text = re.sub(r"\s+", " ", text)
    if text in LOW_GRADE_VALUES:
        return 0
    if text in HIGH_GRADE_VALUES:
        return 1
    number_match = re.search(r"\b([234])\b", text)
    if number_match:
        grade = int(number_match.group(1))
        return 0 if grade in (2, 3) else 1
    if "low" in text or "lgg" in text:
        return 0
    if "high" in text or "hgg" in text or "glioblastoma" in text:
        return 1
    return None


def load_labels(label_csv: Path, id_col: str | None, grade_col: str | None) -> dict[str, int]:
    labels_df = pd.read_csv(label_csv)
    if id_col is None:
        id_col = autodetect_column(
            list(labels_df.columns),
            ("subject_id", "patient_id", "case_id", "participant_id", "id"),
        )
    if grade_col is None:
        grade_col = autodetect_column(
            list(labels_df.columns),
            ("grade", "who_grade", "tumor_grade", "glioma_grade", "label", "class"),
        )
    if id_col is None or grade_col is None:
        raise ValueError(
            "Could not detect label CSV columns. Pass --id-col and --grade-col explicitly. "
            f"Available columns: {list(labels_df.columns)}"
        )

    labels: dict[str, int] = {}
    skipped = 0
    for _, row in labels_df.iterrows():
        subject_id = normalize_subject_id(row[id_col])
        label = grade_to_binary(row[grade_col])
        if label is None:
            skipped += 1
            continue
        labels[subject_id] = label
    if not labels:
        raise ValueError(f"No usable low/high grade labels found in {label_csv}.")
    if skipped:
        print(f"Skipped {skipped} rows with missing or unrecognized grade labels.")
    return labels


def build_cases(data_dir: Path, labels: dict[str, int], max_cases: int | None) -> list[SubjectCase]:
    subject_dirs = find_subject_dirs(data_dir)
    cases = [
        SubjectCase(subject_id=subject_id, case_dir=case_dir, label=labels[subject_id])
        for subject_id, case_dir in subject_dirs.items()
        if subject_id in labels
    ]
    cases = sorted(cases, key=lambda case: case.subject_id)
    if max_cases is not None:
        cases = cases[:max_cases]
    missing = len(set(labels) - set(subject_dirs))
    print(f"Matched {len(cases)} labeled baseline scans. Labels without images: {missing}.")
    if len(cases) < 10:
        raise ValueError("Too few matched cases to train. Check --data-dir and --label-csv.")
    return cases


def find_modality_file(case_dir: Path, subject_id: str, modality: str) -> Path | None:
    exact = case_dir / f"{subject_id}_{modality}.nii.gz"
    if exact.exists():
        return exact
    matches = sorted(case_dir.glob(f"*_{modality}.nii.gz"))
    return matches[0] if matches else None


def load_nifti(path: Path) -> np.ndarray:
    image = nib.load(str(path))
    data = np.asarray(image.get_fdata(dtype=np.float32))
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    return data


def robust_scale(volume: np.ndarray, brain_mask: np.ndarray | None) -> np.ndarray:
    if brain_mask is not None and np.any(brain_mask):
        values = volume[brain_mask]
    else:
        values = volume[volume != 0]
    if values.size < 20:
        return np.zeros_like(volume, dtype=np.float32)
    lo, hi = np.percentile(values, [1, 99])
    clipped = np.clip(volume, lo, hi)
    median = np.median(values)
    iqr = np.percentile(values, 75) - np.percentile(values, 25)
    if iqr <= 1e-6:
        iqr = np.std(values) + 1e-6
    return ((clipped - median) / iqr).astype(np.float32)


def summarize_region(values: np.ndarray, prefix: str) -> dict[str, float]:
    if values.size == 0:
        stats = {
            "mean": np.nan,
            "std": np.nan,
            "median": np.nan,
            "min": np.nan,
            "max": np.nan,
            "p10": np.nan,
            "p25": np.nan,
            "p75": np.nan,
            "p90": np.nan,
            "iqr": np.nan,
        }
    else:
        percentiles = np.percentile(values, [10, 25, 50, 75, 90])
        stats = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "median": float(percentiles[2]),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "p10": float(percentiles[0]),
            "p25": float(percentiles[1]),
            "p75": float(percentiles[3]),
            "p90": float(percentiles[4]),
            "iqr": float(percentiles[3] - percentiles[1]),
        }
    return {f"{prefix}_{name}": value for name, value in stats.items()}


def histogram_features(values: np.ndarray, prefix: str, bins: int = 16) -> dict[str, float]:
    if values.size == 0:
        return {f"{prefix}_hist_{idx:02d}": np.nan for idx in range(bins)}
    counts, _ = np.histogram(values, bins=bins, range=(-3.0, 3.0), density=False)
    total = max(float(counts.sum()), 1.0)
    return {f"{prefix}_hist_{idx:02d}": float(count / total) for idx, count in enumerate(counts)}


def mask_geometry(mask: np.ndarray) -> dict[str, float]:
    if not np.any(mask):
        return {
            "tumor_voxels": 0.0,
            "tumor_bbox_x": 0.0,
            "tumor_bbox_y": 0.0,
            "tumor_bbox_z": 0.0,
            "tumor_centroid_x": np.nan,
            "tumor_centroid_y": np.nan,
            "tumor_centroid_z": np.nan,
        }
    coords = np.argwhere(mask)
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    centroid = coords.mean(axis=0)
    return {
        "tumor_voxels": float(mask.sum()),
        "tumor_bbox_x": float(maxs[0] - mins[0] + 1),
        "tumor_bbox_y": float(maxs[1] - mins[1] + 1),
        "tumor_bbox_z": float(maxs[2] - mins[2] + 1),
        "tumor_centroid_x": float(centroid[0] / max(mask.shape[0], 1)),
        "tumor_centroid_y": float(centroid[1] / max(mask.shape[1], 1)),
        "tumor_centroid_z": float(centroid[2] / max(mask.shape[2], 1)),
    }


def extract_case_features(case: SubjectCase, modalities: list[str], mask_name: str) -> dict[str, float | str | int]:
    features: dict[str, float | str | int] = {
        "subject_id": case.subject_id,
        "label": case.label,
    }

    mask_path = find_modality_file(case.case_dir, case.subject_id, mask_name)
    tumor_mask = None
    if mask_path is not None:
        tumor_mask = load_nifti(mask_path) > 0
    else:
        tumor_mask = None

    brain_mask = None
    brain_mask_path = find_modality_file(case.case_dir, case.subject_id, "brain_parenchyma_segmentation")
    if brain_mask_path is not None:
        brain_mask = load_nifti(brain_mask_path) > 0

    if tumor_mask is not None:
        features.update(mask_geometry(tumor_mask))

    for modality in modalities:
        image_path = find_modality_file(case.case_dir, case.subject_id, modality)
        features[f"{modality}_present"] = float(image_path is not None)
        if image_path is None:
            continue
        volume = robust_scale(load_nifti(image_path), brain_mask)
        if brain_mask is None:
            image_brain_mask = volume != 0
        else:
            image_brain_mask = brain_mask
        if tumor_mask is not None and np.any(tumor_mask):
            tumor_values = volume[tumor_mask]
            features.update(summarize_region(tumor_values, f"{modality}_tumor"))
            features.update(histogram_features(tumor_values, f"{modality}_tumor"))
            dilated = ndimage.binary_dilation(tumor_mask, iterations=3)
            ring = np.logical_and(dilated, np.logical_not(tumor_mask))
            if image_brain_mask is not None:
                ring = np.logical_and(ring, image_brain_mask)
            features.update(summarize_region(volume[ring], f"{modality}_peritumor_ring"))
        features.update(summarize_region(volume[image_brain_mask], f"{modality}_brain"))

    return features


def build_feature_table(cases: list[SubjectCase], modalities: list[str], mask_name: str) -> pd.DataFrame:
    rows = []
    for idx, case in enumerate(cases, start=1):
        if idx % 25 == 0 or idx == 1 or idx == len(cases):
            print(f"Extracting features {idx}/{len(cases)}: {case.subject_id}")
        rows.append(extract_case_features(case, modalities, mask_name))
    return pd.DataFrame(rows)


def stratified_three_way_split(
    labels: np.ndarray,
    seed: int,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []

    for cls in np.unique(labels):
        cls_idx = np.flatnonzero(labels == cls)
        rng.shuffle(cls_idx)
        n = len(cls_idx)
        n_train = int(round(train_frac * n))
        n_val = int(round(val_frac * n))
        if n - n_train - n_val <= 0:
            n_train = max(1, n_train - 1)
        train_idx.extend(cls_idx[:n_train])
        val_idx.extend(cls_idx[n_train : n_train + n_val])
        test_idx.extend(cls_idx[n_train + n_val :])

    return (
        np.array(sorted(train_idx), dtype=int),
        np.array(sorted(val_idx), dtype=int),
        np.array(sorted(test_idx), dtype=int),
    )


def class_counts(labels: np.ndarray) -> dict[str, int]:
    return {"low_grade": int(np.sum(labels == 0)), "high_grade": int(np.sum(labels == 1))}


def make_pipeline(strategy: str, c_value: float, k_best: int | None = None, pca_components: float | None = None) -> Pipeline:
    steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
    if strategy == "select_k":
        if k_best is None:
            raise ValueError("k_best is required for select_k strategy.")
        steps.append(("select", SelectKBest(score_func=f_classif, k=k_best)))
    elif strategy == "pca":
        if pca_components is None:
            raise ValueError("pca_components is required for pca strategy.")
        steps.append(("pca", PCA(n_components=pca_components, random_state=0)))
    elif strategy != "all_features":
        raise ValueError(f"Unknown strategy: {strategy}")

    steps.append(
        (
            "model",
            LogisticRegression(
                C=c_value,
                class_weight="balanced",
                max_iter=5000,
                solver="liblinear",
                random_state=0,
            ),
        )
    )
    return Pipeline(steps)


def tune_model(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
) -> tuple[Pipeline, dict[str, Any], pd.DataFrame]:
    n_features = x_train.shape[1]
    candidate_configs: list[dict[str, Any]] = []
    for c_value in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0):
        candidate_configs.append({"strategy": "all_features", "C": c_value})
        for k in (20, 40, 80, 120):
            if k < n_features:
                candidate_configs.append({"strategy": "select_k", "C": c_value, "k_best": k})
        candidate_configs.append({"strategy": "pca", "C": c_value, "pca_components": 0.90})
        candidate_configs.append({"strategy": "pca", "C": c_value, "pca_components": 0.95})

    results = []
    best_score = -math.inf
    best_pipe: Pipeline | None = None
    best_config: dict[str, Any] | None = None
    for config in candidate_configs:
        pipe = make_pipeline(
            config["strategy"],
            config["C"],
            k_best=config.get("k_best"),
            pca_components=config.get("pca_components"),
        )
        pipe.fit(x_train, y_train)
        val_prob = pipe.predict_proba(x_val)[:, 1]
        val_pred = (val_prob >= 0.5).astype(int)
        try:
            val_auc = roc_auc_score(y_val, val_prob)
        except ValueError:
            val_auc = np.nan
        row = {
            **config,
            "val_balanced_accuracy": balanced_accuracy_score(y_val, val_pred),
            "val_f1_high_grade": f1_score(y_val, val_pred, pos_label=1, zero_division=0),
            "val_auroc": val_auc,
            "val_average_precision": average_precision_score(y_val, val_prob),
        }
        results.append(row)
        score = row["val_balanced_accuracy"]
        if score > best_score:
            best_score = score
            best_pipe = pipe
            best_config = config

    assert best_pipe is not None and best_config is not None
    return best_pipe, best_config, pd.DataFrame(results).sort_values(
        ["val_balanced_accuracy", "val_auroc", "val_f1_high_grade"],
        ascending=False,
    )


def choose_threshold(y_true: np.ndarray, prob: np.ndarray, metric: str) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, prob)
    candidates = np.r_[thresholds, 0.5]
    best_threshold = 0.5
    best_score = -math.inf
    for threshold in candidates:
        pred = (prob >= threshold).astype(int)
        if metric == "f1":
            score = f1_score(y_true, pred, pos_label=1, zero_division=0)
        else:
            score = balanced_accuracy_score(y_true, pred)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold, best_score


def evaluate_split(name: str, y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict[str, Any]:
    pred = (prob >= threshold).astype(int)
    metrics = {
        "split": name,
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "f1_high_grade": f1_score(y_true, pred, pos_label=1, zero_division=0),
        "average_precision": average_precision_score(y_true, prob),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_true,
            pred,
            labels=[0, 1],
            target_names=["low_grade", "high_grade"],
            zero_division=0,
            output_dict=True,
        ),
    }
    try:
        metrics["auroc"] = roc_auc_score(y_true, prob)
    except ValueError:
        metrics["auroc"] = None
    return metrics


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.make_label_template is not None:
        write_label_template(args.data_dir, args.make_label_template)
        if args.label_csv is None:
            return

    if MISSING_DEPENDENCY is not None:
        raise SystemExit(
            f"Missing Python dependency: {MISSING_DEPENDENCY}. Install dependencies with:\n"
            "  python -m pip install -r requirements_logreg.txt"
        )

    cached = args.cache_features
    if cached is not None and cached.exists() and not args.force_rebuild_cache:
        # Reuse an existing radiomic feature table; imaging data and labels CSV are not needed.
        features_df = pd.read_csv(cached)
        print(f"Loaded cached features: {cached}")
    else:
        features_df = None

    if features_df is None and args.label_csv is None:
        candidates = sorted(Path(".").glob("*label*.csv")) + sorted(Path(".").glob("*clinical*.csv"))
        if candidates:
            args.label_csv = candidates[0]
            print(f"Using detected label CSV: {args.label_csv}")
        else:
            raise FileNotFoundError(
                "No --label-csv was provided and no local label/clinical CSV was found. "
                "Run with --make-label-template labels_template.csv, fill the grade column, "
                "then rerun with --label-csv labels_template.csv."
            )

    cache_path = args.cache_features or args.out_dir / "features.csv"
    if features_df is not None:
        pass
    elif cache_path.exists() and not args.force_rebuild_cache:
        features_df = pd.read_csv(cache_path)
        print(f"Loaded cached features: {cache_path}")
    else:
        labels = load_labels(args.label_csv, args.id_col, args.grade_col)
        cases = build_cases(args.data_dir, labels, args.max_cases)
        features_df = build_feature_table(cases, args.modalities, args.mask_name)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        features_df.to_csv(cache_path, index=False)
        print(f"Saved features: {cache_path}")

    y = features_df["label"].to_numpy(dtype=int)
    subject_ids = features_df["subject_id"].astype(str).to_numpy()
    x = features_df.drop(columns=["subject_id", "label"])
    x = x.apply(pd.to_numeric, errors="coerce")

    train_idx, val_idx, test_idx = stratified_three_way_split(y, args.seed)
    split_summary = {
        "all": class_counts(y),
        "train": class_counts(y[train_idx]),
        "validation": class_counts(y[val_idx]),
        "test": class_counts(y[test_idx]),
        "n_features": int(x.shape[1]),
        "modalities": args.modalities,
    }
    print(json.dumps(split_summary, indent=2))

    split_df = pd.DataFrame({"subject_id": subject_ids, "label": y, "split": "unused"})
    split_df.loc[train_idx, "split"] = "train"
    split_df.loc[val_idx, "split"] = "validation"
    split_df.loc[test_idx, "split"] = "test"
    split_df.to_csv(args.out_dir / "splits.csv", index=False)

    best_pipe, best_config, tune_results = tune_model(
        x.iloc[train_idx],
        y[train_idx],
        x.iloc[val_idx],
        y[val_idx],
    )
    tune_results.to_csv(args.out_dir / "validation_tuning_results.csv", index=False)
    print(f"Best validation config: {best_config}")

    val_prob = best_pipe.predict_proba(x.iloc[val_idx])[:, 1]
    threshold, threshold_score = choose_threshold(y[val_idx], val_prob, args.threshold_metric)
    print(f"Chosen threshold by validation {args.threshold_metric}: {threshold:.3f} ({threshold_score:.3f})")

    # Refit the chosen preprocessing/model on train+validation before final test evaluation.
    final_pipe = make_pipeline(
        best_config["strategy"],
        best_config["C"],
        k_best=best_config.get("k_best"),
        pca_components=best_config.get("pca_components"),
    )
    train_val_idx = np.r_[train_idx, val_idx]
    if args.no_refit:
        final_pipe = best_pipe
    else:
        final_pipe.fit(x.iloc[train_val_idx], y[train_val_idx])

    metrics = {
        "split_summary": split_summary,
        "best_validation_config": best_config,
        "chosen_threshold": threshold,
        "validation_before_refit": evaluate_split("validation", y[val_idx], val_prob, threshold),
    }
    for split_name, idx in (("train_val", train_val_idx), ("test", test_idx)):
        prob = final_pipe.predict_proba(x.iloc[idx])[:, 1]
        metrics[split_name] = evaluate_split(split_name, y[idx], prob, threshold)

    with (args.out_dir / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)

    prediction_df = pd.DataFrame(
        {
            "subject_id": subject_ids[test_idx],
            "true_label": y[test_idx],
            "prob_high_grade": final_pipe.predict_proba(x.iloc[test_idx])[:, 1],
        }
    )
    prediction_df["pred_label"] = (prediction_df["prob_high_grade"] >= threshold).astype(int)
    prediction_df.to_csv(args.out_dir / "test_predictions.csv", index=False)

    joblib.dump(
        {
            "pipeline": final_pipe,
            "feature_columns": list(x.columns),
            "threshold": threshold,
            "args": vars(args),
            "label_encoding": {"low_grade": 0, "high_grade": 1},
        },
        args.out_dir / "logreg_model.joblib",
    )

    print("\nFinal test metrics")
    print(json.dumps(metrics["test"], indent=2))
    print(f"\nArtifacts written to: {args.out_dir}")


if __name__ == "__main__":
    main()
