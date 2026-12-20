#!/usr/bin/env python3
"""
Mixture-of-Experts final model for UCSF-PDGM glioma grade classification.

Experts:
  1. Tabular expert over handcrafted MRI features.
  2. Slice-image expert over axial MRI slices using CNN + Transformer context.

A learned gating network combines the two expert logits per patient.

Label definition:
  - low grade  = WHO CNS grade 2 or 3, encoded as 0
  - high grade = WHO CNS grade 4, encoded as 1
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

try:
    import joblib
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        roc_auc_score,
    )
    from sklearn.preprocessing import StandardScaler
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

    from train_logistic_regression_ucsf import (
        build_cases,
        build_feature_table,
        class_counts,
        load_labels,
        stratified_three_way_split,
    )
    from train_slice_transformer_ucsf import SliceDataset, SliceTransformer

    MISSING_DEPENDENCY = None
except ModuleNotFoundError as exc:
    MISSING_DEPENDENCY = exc.name
    Dataset = object
    class _MissingNN:
        Module = object

    nn = _MissingNN()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a tabular + image Mixture-of-Experts model.")
    parser.add_argument("--data-dir", type=Path, default=Path("UCSF-PDGM-v5"))
    parser.add_argument("--label-csv", type=Path, default=Path("UCSF-PDGM-metadata_v5.csv"))
    parser.add_argument("--id-col", default="ID")
    parser.add_argument("--grade-col", default="WHO CNS Grade")
    parser.add_argument("--modalities", nargs="+", default=["T1c_bias", "T2_bias", "FLAIR_bias", "ADC"])
    parser.add_argument("--mask-name", default="tumor_segmentation")
    parser.add_argument("--feature-csv", type=Path, default=Path("outputs/logreg_baseline/features.csv"))
    parser.add_argument("--force-rebuild-features", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/mixture_of_experts"))
    parser.add_argument("--slice-cache-dir", type=Path, default=Path("outputs/slice_pooling_cnn/slice_cache"))
    parser.add_argument("--force-rebuild-slice-cache", action="store_true")
    parser.add_argument("--seed", type=int, default=229)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--num-slices", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--crop-margin", type=int, default=16)
    parser.add_argument("--image-base-channels", type=int, default=32)
    parser.add_argument("--image-embed-dim", type=int, default=256)
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--transformer-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--max-cases", type=int, default=None)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def load_or_build_feature_table(args: argparse.Namespace) -> tuple[pd.DataFrame, list[Any]]:
    labels = load_labels(args.label_csv, args.id_col, args.grade_col)
    cases = build_cases(args.data_dir, labels, args.max_cases)
    if args.feature_csv.exists() and not args.force_rebuild_features:
        features_df = pd.read_csv(args.feature_csv)
        print(f"Loaded handcrafted features: {args.feature_csv}", flush=True)
    else:
        features_df = build_feature_table(cases, args.modalities, args.mask_name)
        args.feature_csv.parent.mkdir(parents=True, exist_ok=True)
        features_df.to_csv(args.feature_csv, index=False)
        print(f"Saved handcrafted features: {args.feature_csv}", flush=True)
    return features_df, cases


class TabularSliceDataset(Dataset):
    def __init__(
        self,
        cases: list[Any],
        tabular: np.ndarray,
        modalities: list[str],
        mask_name: str,
        num_slices: int,
        image_size: int,
        crop_margin: int,
        slice_cache_dir: Path,
        force_rebuild_slice_cache: bool,
        augment: bool,
    ) -> None:
        self.cases = cases
        self.tabular = tabular.astype(np.float32)
        self.slice_dataset = SliceDataset(
            cases=cases,
            modalities=modalities,
            mask_name=mask_name,
            num_slices=num_slices,
            image_size=image_size,
            crop_margin=crop_margin,
            cache_dir=slice_cache_dir,
            force_rebuild_cache=force_rebuild_slice_cache,
            augment=augment,
        )

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, index: int) -> tuple[Any, Any, Any]:
        slices, label = self.slice_dataset[index]
        tabular = torch.from_numpy(self.tabular[index])
        return slices, tabular, label


class TabularExpert(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int = 128, dropout: float = 0.3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(hidden_dim, 2)

    def forward(self, x: Any) -> tuple[Any, Any]:
        hidden = self.net(x)
        return self.classifier(hidden), hidden


class MixtureOfExperts(nn.Module):
    def __init__(
        self,
        tabular_features: int,
        image_channels: int,
        image_base_channels: int,
        image_embed_dim: int,
        num_slices: int,
        transformer_layers: int,
        transformer_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.tabular_expert = TabularExpert(tabular_features, hidden_dim=128, dropout=dropout)
        self.image_expert = SliceTransformer(
            in_channels=image_channels,
            base_channels=image_base_channels,
            embed_dim=image_embed_dim,
            num_slices=num_slices,
            num_layers=transformer_layers,
            num_heads=transformer_heads,
            mlp_ratio=4.0,
            dropout=dropout,
        )
        self.gate = nn.Sequential(
            nn.Linear(128 + 2, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2),
        )

    def forward(self, slices: Any, tabular: Any) -> tuple[Any, Any, Any]:
        tab_logits, tab_hidden = self.tabular_expert(tabular)
        img_logits = self.image_expert(slices)
        gate_logits = self.gate(torch.cat([tab_hidden, img_logits], dim=1))
        weights = torch.softmax(gate_logits, dim=1)
        combined_logits = weights[:, 0:1] * tab_logits + weights[:, 1:2] * img_logits
        expert_logits = torch.stack([tab_logits, img_logits], dim=1)
        return combined_logits, weights, expert_logits


def make_loader(
    cases: list[Any],
    tabular: np.ndarray,
    args: argparse.Namespace,
    augment: bool,
    sampler: Any = None,
) -> Any:
    dataset = TabularSliceDataset(
        cases=cases,
        tabular=tabular,
        modalities=args.modalities,
        mask_name=args.mask_name,
        num_slices=args.num_slices,
        image_size=args.image_size,
        crop_margin=args.crop_margin,
        slice_cache_dir=args.slice_cache_dir,
        force_rebuild_slice_cache=args.force_rebuild_slice_cache,
        augment=augment,
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False if sampler is not None else augment,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def run_epoch(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    device: Any,
    optimizer: Any | None = None,
    scaler: Any | None = None,
    use_amp: bool = False,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    all_labels: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    all_weights: list[np.ndarray] = []

    for slices, tabular, labels in loader:
        slices = slices.to(device, non_blocking=True)
        tabular = tabular.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(device_type="cuda", enabled=use_amp):
                logits, weights, _ = model(slices, tabular)
                loss = criterion(logits, labels)
            if training:
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        total_loss += float(loss.item()) * labels.size(0)
        probs = torch.softmax(logits.detach(), dim=1)[:, 1]
        all_labels.append(labels.detach().cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        all_weights.append(weights.detach().cpu().numpy())

    return (
        total_loss / len(loader.dataset),
        np.concatenate(all_labels),
        np.concatenate(all_probs),
        np.concatenate(all_weights),
    )


def evaluate_predictions(y_true: np.ndarray, prob_high: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    pred = (prob_high >= threshold).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "f1_high_grade": f1_score(y_true, pred, pos_label=1, zero_division=0),
        "average_precision": average_precision_score(y_true, prob_high),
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
        metrics["auroc"] = roc_auc_score(y_true, prob_high)
    except ValueError:
        metrics["auroc"] = None
    return metrics


def choose_threshold(y_true: np.ndarray, prob_high: np.ndarray) -> tuple[float, float]:
    best_threshold = 0.5
    best_score = -math.inf
    for threshold in np.linspace(0.05, 0.95, 181):
        score = balanced_accuracy_score(y_true, (prob_high >= threshold).astype(int))
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold, best_score


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if MISSING_DEPENDENCY is not None:
        raise SystemExit(f"Missing Python dependency: {MISSING_DEPENDENCY}.")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    features_df, cases = load_or_build_feature_table(args)
    feature_by_subject = features_df.set_index("subject_id")
    cases = [case for case in cases if case.subject_id in feature_by_subject.index]
    y = np.array([case.label for case in cases], dtype=int)
    raw_x = feature_by_subject.loc[[case.subject_id for case in cases]].drop(columns=["label"]).apply(
        pd.to_numeric, errors="coerce"
    )

    train_idx, val_idx, test_idx = stratified_three_way_split(y, args.seed)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x_train = scaler.fit_transform(imputer.fit_transform(raw_x.iloc[train_idx]))
    x_all = scaler.transform(imputer.transform(raw_x))

    train_cases = [cases[i] for i in train_idx]
    val_cases = [cases[i] for i in val_idx]
    test_cases = [cases[i] for i in test_idx]
    split_summary = {
        "all": class_counts(y),
        "train": class_counts(y[train_idx]),
        "validation": class_counts(y[val_idx]),
        "test": class_counts(y[test_idx]),
        "n_tabular_features": int(raw_x.shape[1]),
        "modalities": args.modalities,
        "num_slices": args.num_slices,
        "image_size": args.image_size,
        "model": "tabular_expert_plus_slice_transformer_expert",
    }
    print(json.dumps(split_summary, indent=2), flush=True)
    train_set, val_set = set(train_idx), set(val_idx)
    pd.DataFrame(
        {
            "subject_id": [case.subject_id for case in cases],
            "label": y,
            "split": [
                "train" if i in train_set else "validation" if i in val_set else "test"
                for i in range(len(cases))
            ],
        }
    ).to_csv(args.out_dir / "splits.csv", index=False)

    train_labels = y[train_idx]
    class_sample_counts = np.bincount(train_labels, minlength=2)
    sample_weights = 1.0 / np.maximum(class_sample_counts[train_labels], 1)
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )

    train_loader = make_loader(train_cases, x_all[train_idx], args, augment=True, sampler=sampler)
    val_loader = make_loader(val_cases, x_all[val_idx], args, augment=False)
    test_loader = make_loader(test_cases, x_all[test_idx], args, augment=False)

    model = MixtureOfExperts(
        tabular_features=raw_x.shape[1],
        image_channels=len(args.modalities) + 1,
        image_base_channels=args.image_base_channels,
        image_embed_dim=args.image_embed_dim,
        num_slices=args.num_slices,
        transformer_layers=args.transformer_layers,
        transformer_heads=args.transformer_heads,
        dropout=args.dropout,
    ).to(device)
    class_weights = len(train_labels) / (2.0 * np.maximum(class_sample_counts, 1))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler_amp = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    best_score = -math.inf
    best_epoch = 0
    history = []
    checkpoint_path = args.out_dir / "best_mixture_of_experts.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss, train_y, train_prob, train_weights = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            scaler=scaler_amp,
            use_amp=args.amp and device.type == "cuda",
        )
        val_loss, val_y, val_prob, val_weights = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        train_metrics = evaluate_predictions(train_y, train_prob)
        val_metrics = evaluate_predictions(val_y, val_prob)
        val_score = val_metrics["balanced_accuracy"]
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_balanced_accuracy": train_metrics["balanced_accuracy"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "val_auroc": val_metrics["auroc"],
            "val_f1_high_grade": val_metrics["f1_high_grade"],
            "mean_val_tabular_gate_weight": float(val_weights[:, 0].mean()),
            "mean_val_image_gate_weight": float(val_weights[:, 1].mean()),
            "lr": scheduler.get_last_lr()[0],
        }
        history.append(row)
        print(json.dumps(row), flush=True)

        if val_score > best_score:
            best_score = val_score
            best_epoch = epoch
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "args": vars(args),
                    "split_summary": split_summary,
                    "feature_columns": list(raw_x.columns),
                    "imputer": imputer,
                    "scaler": scaler,
                    "best_epoch": best_epoch,
                    "best_val_balanced_accuracy": best_score,
                },
                checkpoint_path,
            )
            print(f"Saved new best checkpoint: epoch {epoch}", flush=True)

        if epoch - best_epoch >= args.patience:
            print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}.", flush=True)
            break

    pd.DataFrame(history).to_csv(args.out_dir / "training_history.csv", index=False)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    val_loss, val_y, val_prob, val_weights = run_epoch(model, val_loader, criterion, device)
    threshold, threshold_score = choose_threshold(val_y, val_prob)
    test_loss, test_y, test_prob, test_weights = run_epoch(model, test_loader, criterion, device)

    metrics = {
        "split_summary": split_summary,
        "best_epoch": best_epoch,
        "best_val_balanced_accuracy": best_score,
        "chosen_threshold": threshold,
        "threshold_val_balanced_accuracy": threshold_score,
        "validation": evaluate_predictions(val_y, val_prob, threshold=threshold),
        "test": evaluate_predictions(test_y, test_prob, threshold=threshold),
        "mean_test_tabular_gate_weight": float(test_weights[:, 0].mean()),
        "mean_test_image_gate_weight": float(test_weights[:, 1].mean()),
    }
    with (args.out_dir / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)

    pd.DataFrame(
        {
            "subject_id": [case.subject_id for case in test_cases],
            "true_label": test_y,
            "prob_high_grade": test_prob,
            "pred_label": (test_prob >= threshold).astype(int),
            "tabular_gate_weight": test_weights[:, 0],
            "image_gate_weight": test_weights[:, 1],
        }
    ).to_csv(args.out_dir / "test_predictions.csv", index=False)

    joblib.dump(
        {
            "feature_columns": list(raw_x.columns),
            "imputer": imputer,
            "scaler": scaler,
            "threshold": threshold,
        },
        args.out_dir / "tabular_preprocessing.joblib",
    )

    print("Final test metrics", flush=True)
    print(json.dumps(metrics["test"], indent=2), flush=True)
    print(f"Artifacts written to: {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
