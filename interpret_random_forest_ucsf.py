#!/usr/bin/env python3
"""Interpretability for the Random Forest baseline."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score, make_scorer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create Random Forest interpretability artifacts.")
    parser.add_argument("--features-csv", type=Path, default=Path("outputs/logreg_baseline/features.csv"))
    parser.add_argument("--splits-csv", type=Path, default=Path("outputs/random_forest_baseline/splits.csv"))
    parser.add_argument("--model-path", type=Path, default=Path("outputs/random_forest_baseline/random_forest_model.joblib"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/interpretability/random_forest"))
    parser.add_argument("--top-k", type=int, default=25)
    parser.add_argument("--n-repeats", type=int, default=30)
    parser.add_argument("--seed", type=int, default=229)
    return parser.parse_args()


def save_barplot(df: pd.DataFrame, value_col: str, title: str, output_path: Path) -> None:
    plot_df = df.iloc[::-1]
    plt.figure(figsize=(10, max(5, 0.35 * len(plot_df))))
    plt.barh(plot_df["feature"], plot_df[value_col])
    plt.xlabel(value_col.replace("_", " "))
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    bundle = joblib.load(args.model_path)
    pipeline = bundle["pipeline"]
    feature_columns = bundle["feature_columns"]

    features = pd.read_csv(args.features_csv)
    splits = pd.read_csv(args.splits_csv)[["subject_id", "split"]]
    data = features.merge(splits, on="subject_id", how="inner")
    test = data[data["split"] == "test"].copy()
    x_test = test[feature_columns].apply(pd.to_numeric, errors="coerce")
    y_test = test["label"].astype(int)

    model = pipeline.named_steps["model"]
    builtin = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    builtin.to_csv(args.out_dir / "rf_builtin_feature_importances.csv", index=False)
    top_builtin = builtin.head(args.top_k)
    top_builtin.to_csv(args.out_dir / f"rf_top_{args.top_k}_builtin_features.csv", index=False)
    save_barplot(
        top_builtin,
        "importance",
        f"Random Forest Top {args.top_k} Built-in Feature Importances",
        args.out_dir / "rf_builtin_feature_importances.png",
    )

    scorer = make_scorer(balanced_accuracy_score)
    perm = permutation_importance(
        pipeline,
        x_test,
        y_test,
        scoring=scorer,
        n_repeats=args.n_repeats,
        random_state=args.seed,
        n_jobs=-1,
    )
    perm_df = pd.DataFrame(
        {
            "feature": feature_columns,
            "permutation_importance_mean": perm.importances_mean,
            "permutation_importance_std": perm.importances_std,
        }
    ).sort_values("permutation_importance_mean", ascending=False)
    perm_df.to_csv(args.out_dir / "rf_permutation_importances_test.csv", index=False)
    top_perm = perm_df.head(args.top_k)
    top_perm.to_csv(args.out_dir / f"rf_top_{args.top_k}_permutation_features.csv", index=False)
    save_barplot(
        top_perm,
        "permutation_importance_mean",
        f"Random Forest Top {args.top_k} Test Permutation Importances",
        args.out_dir / "rf_permutation_importances_test.png",
    )

    print(f"Saved Random Forest interpretability artifacts to {args.out_dir}")


if __name__ == "__main__":
    main()
