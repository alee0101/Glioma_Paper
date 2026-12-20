#!/usr/bin/env python3
"""
Random Forest baseline for UCSF-PDGM glioma grade classification.

Uses the same label definition, handcrafted MRI features, and stratified
70/15/15 split as the logistic-regression baseline.

Label definition:
  - low grade  = WHO CNS grade 2 or 3, encoded as 0
  - high grade = WHO CNS grade 4, encoded as 1
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

try:
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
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

    from train_logistic_regression_ucsf import (
        build_cases,
        build_feature_table,
        class_counts,
        load_labels,
        stratified_three_way_split,
    )

    MISSING_DEPENDENCY = None
except ModuleNotFoundError as exc:
    MISSING_DEPENDENCY = exc.name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Random Forest baseline on UCSF-PDGM features.")
    parser.add_argument("--data-dir", type=Path, default=Path("UCSF-PDGM-v5"))
    parser.add_argument("--label-csv", type=Path, default=Path("UCSF-PDGM-metadata_v5.csv"))
    parser.add_argument("--id-col", default="ID")
    parser.add_argument("--grade-col", default="WHO CNS Grade")
    parser.add_argument("--modalities", nargs="+", default=["T1c_bias", "T2_bias", "FLAIR_bias", "ADC"])
    parser.add_argument("--mask-name", default="tumor_segmentation")
    parser.add_argument("--seed", type=int, default=229)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/random_forest_baseline"))
    parser.add_argument(
        "--feature-csv",
        type=Path,
        default=Path("outputs/logreg_baseline/features.csv"),
        help="Existing feature table to reuse. If absent, it will be created.",
    )
    parser.add_argument("--force-rebuild-features", action="store_true")
    parser.add_argument(
        "--no-refit",
        action="store_true",
        help="Evaluate the train-only model on test (no refit on train+validation), matching the deep learning protocol.",
    )
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--threshold-metric", choices=("f1", "balanced_accuracy"), default="balanced_accuracy")
    return parser.parse_args()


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


def make_pipeline(config: dict[str, Any], seed: int) -> Pipeline:
    model = RandomForestClassifier(
        n_estimators=config["n_estimators"],
        max_depth=config["max_depth"],
        min_samples_leaf=config["min_samples_leaf"],
        max_features=config["max_features"],
        class_weight="balanced_subsample",
        bootstrap=True,
        n_jobs=-1,
        random_state=seed,
    )
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("model", model),
        ]
    )


def tune_model(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    seed: int,
) -> tuple[Pipeline, dict[str, Any], pd.DataFrame]:
    configs: list[dict[str, Any]] = []
    for n_estimators in (300, 600, 1000):
        for max_depth in (None, 6, 10, 16):
            for min_samples_leaf in (1, 2, 4, 8):
                for max_features in ("sqrt", "log2", 0.5):
                    configs.append(
                        {
                            "n_estimators": n_estimators,
                            "max_depth": max_depth,
                            "min_samples_leaf": min_samples_leaf,
                            "max_features": max_features,
                        }
                    )

    best_score = -math.inf
    best_pipe: Pipeline | None = None
    best_config: dict[str, Any] | None = None
    rows = []

    for idx, config in enumerate(configs, start=1):
        pipe = make_pipeline(config, seed)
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
        rows.append(row)
        score = row["val_balanced_accuracy"]
        if score > best_score:
            best_score = score
            best_pipe = pipe
            best_config = config
        if idx % 20 == 0 or idx == len(configs):
            print(f"Tuned {idx}/{len(configs)} configs; current best balanced accuracy={best_score:.4f}", flush=True)

    assert best_pipe is not None and best_config is not None
    results = pd.DataFrame(rows).sort_values(
        ["val_balanced_accuracy", "val_auroc", "val_f1_high_grade"],
        ascending=False,
    )
    return best_pipe, best_config, results


def load_or_build_features(args: argparse.Namespace) -> pd.DataFrame:
    if args.feature_csv.exists() and not args.force_rebuild_features:
        # Reuse an existing radiomic feature table; imaging data and labels CSV are not needed.
        features_df = pd.read_csv(args.feature_csv)
        print(f"Loaded existing features: {args.feature_csv}", flush=True)
    else:
        labels = load_labels(args.label_csv, args.id_col, args.grade_col)
        cases = build_cases(args.data_dir, labels, args.max_cases)
        features_df = build_feature_table(cases, args.modalities, args.mask_name)
        args.feature_csv.parent.mkdir(parents=True, exist_ok=True)
        features_df.to_csv(args.feature_csv, index=False)
        print(f"Saved features: {args.feature_csv}", flush=True)

    return features_df


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if MISSING_DEPENDENCY is not None:
        raise SystemExit(
            f"Missing Python dependency: {MISSING_DEPENDENCY}. Install dependencies with:\n"
            "  python -m pip install -r requirements_logreg.txt"
        )

    features_df = load_or_build_features(args)
    y = features_df["label"].to_numpy(dtype=int)
    subject_ids = features_df["subject_id"].astype(str).to_numpy()
    x = features_df.drop(columns=["subject_id", "label"]).apply(pd.to_numeric, errors="coerce")

    train_idx, val_idx, test_idx = stratified_three_way_split(y, args.seed)
    split_summary = {
        "all": class_counts(y),
        "train": class_counts(y[train_idx]),
        "validation": class_counts(y[val_idx]),
        "test": class_counts(y[test_idx]),
        "n_features": int(x.shape[1]),
        "modalities": args.modalities,
    }
    print(json.dumps(split_summary, indent=2), flush=True)

    split_df = pd.DataFrame({"subject_id": subject_ids, "label": y, "split": "unused"})
    split_df.loc[train_idx, "split"] = "train"
    split_df.loc[val_idx, "split"] = "validation"
    split_df.loc[test_idx, "split"] = "test"
    split_df.to_csv(args.out_dir / "splits.csv", index=False)

    best_pipe, best_config, tuning_results = tune_model(
        x.iloc[train_idx],
        y[train_idx],
        x.iloc[val_idx],
        y[val_idx],
        args.seed,
    )
    tuning_results.to_csv(args.out_dir / "validation_tuning_results.csv", index=False)
    print(f"Best validation config: {best_config}", flush=True)

    val_prob = best_pipe.predict_proba(x.iloc[val_idx])[:, 1]
    threshold, threshold_score = choose_threshold(y[val_idx], val_prob, args.threshold_metric)
    print(
        f"Chosen threshold by validation {args.threshold_metric}: {threshold:.3f} ({threshold_score:.3f})",
        flush=True,
    )

    final_pipe = make_pipeline(best_config, args.seed)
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

    test_prob = final_pipe.predict_proba(x.iloc[test_idx])[:, 1]
    prediction_df = pd.DataFrame(
        {
            "subject_id": subject_ids[test_idx],
            "true_label": y[test_idx],
            "prob_high_grade": test_prob,
            "pred_label": (test_prob >= threshold).astype(int),
        }
    )
    prediction_df.to_csv(args.out_dir / "test_predictions.csv", index=False)

    feature_names = list(x.columns)
    importances = final_pipe.named_steps["model"].feature_importances_
    pd.DataFrame({"feature": feature_names, "importance": importances}).sort_values(
        "importance", ascending=False
    ).to_csv(args.out_dir / "feature_importances.csv", index=False)

    joblib.dump(
        {
            "pipeline": final_pipe,
            "feature_columns": feature_names,
            "threshold": threshold,
            "args": vars(args),
            "label_encoding": {"low_grade": 0, "high_grade": 1},
        },
        args.out_dir / "random_forest_model.joblib",
    )

    print("\nFinal test metrics", flush=True)
    print(json.dumps(metrics["test"], indent=2), flush=True)
    print(f"\nArtifacts written to: {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
