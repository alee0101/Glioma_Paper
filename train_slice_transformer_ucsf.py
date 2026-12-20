#!/usr/bin/env python3
"""
Slice-attention Transformer for UCSF-PDGM glioma grade classification.

Patient-level label definition:
  - low grade  = WHO CNS grade 2 or 3, encoded as 0
  - high grade = WHO CNS grade 4, encoded as 1

This model turns each MRI volume into a fixed number of axial 2D slices. A
shared CNN extracts a feature embedding from each slice, then a Transformer
encoder learns inter-slice context before a patient-level classifier.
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
    from scipy import ndimage
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        roc_auc_score,
    )
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

    from train_resnet_ucsf import (
        build_cases,
        class_counts,
        crop_bounds,
        find_modality_file,
        load_labels,
        load_nifti,
        robust_normalize,
        stratified_three_way_split,
    )

    MISSING_DEPENDENCY = None
except ModuleNotFoundError as exc:
    MISSING_DEPENDENCY = exc.name
    Dataset = object
    class _MissingNN:
        Module = object

    nn = _MissingNN()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a CNN + Transformer over MRI slices.")
    parser.add_argument("--data-dir", type=Path, default=Path("UCSF-PDGM-v5"))
    parser.add_argument("--label-csv", type=Path, default=Path("UCSF-PDGM-metadata_v5.csv"))
    parser.add_argument("--id-col", default="ID")
    parser.add_argument("--grade-col", default="WHO CNS Grade")
    parser.add_argument("--modalities", nargs="+", default=["T1c_bias", "T2_bias", "FLAIR_bias", "ADC"])
    parser.add_argument("--mask-name", default="tumor_segmentation")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/slice_transformer"))
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--force-rebuild-cache", action="store_true")
    parser.add_argument("--seed", type=int, default=229)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--num-slices", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--crop-margin", type=int, default=16)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--transformer-layers", type=int, default=3)
    parser.add_argument("--transformer-heads", type=int, default=4)
    parser.add_argument("--transformer-mlp-ratio", type=float, default=4.0)
    parser.add_argument("--dropout", type=float, default=0.2)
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


def resize_2d(image: np.ndarray, size: int, order: int) -> np.ndarray:
    zoom = [size / max(image.shape[0], 1), size / max(image.shape[1], 1)]
    resized = ndimage.zoom(image, zoom=zoom, order=order)
    output = np.zeros((size, size), dtype=np.float32)
    common = tuple(slice(0, min(a, b)) for a, b in zip(output.shape, resized.shape))
    output[common] = resized[common]
    return output


def select_slice_indices(mask_crop: np.ndarray, num_slices: int) -> np.ndarray:
    tumor_per_z = mask_crop.sum(axis=(0, 1))
    if np.any(tumor_per_z > 0):
        z_nonzero = np.flatnonzero(tumor_per_z > 0)
        z_min, z_max = int(z_nonzero.min()), int(z_nonzero.max())
        center = int(round((z_min + z_max) / 2))
        span = max(z_max - z_min + 1, num_slices)
        start = center - span // 2
        end = center + span // 2
        indices = np.linspace(start, end, num_slices)
    else:
        indices = np.linspace(0, mask_crop.shape[2] - 1, num_slices)
    return np.clip(np.rint(indices).astype(int), 0, mask_crop.shape[2] - 1)


def preprocess_case_to_slices(
    case: Any,
    modalities: list[str],
    mask_name: str,
    num_slices: int,
    image_size: int,
    crop_margin: int,
) -> np.ndarray:
    mask_path = find_modality_file(case.case_dir, case.subject_id, mask_name)
    tumor_mask = load_nifti(mask_path) > 0 if mask_path is not None else None

    brain_path = find_modality_file(case.case_dir, case.subject_id, "brain_parenchyma_segmentation")
    brain_mask = load_nifti(brain_path) > 0 if brain_path is not None else None

    reference_path = find_modality_file(case.case_dir, case.subject_id, modalities[0])
    if reference_path is None:
        raise FileNotFoundError(f"Missing reference modality {modalities[0]} for {case.subject_id}")
    reference_shape = load_nifti(reference_path).shape
    if tumor_mask is None:
        tumor_mask = np.zeros(reference_shape, dtype=bool)

    bounds = crop_bounds(tumor_mask, crop_margin, reference_shape)
    mask_crop = tumor_mask[bounds].astype(np.float32)
    z_indices = select_slice_indices(mask_crop, num_slices)

    modality_crops = []
    for modality in modalities:
        image_path = find_modality_file(case.case_dir, case.subject_id, modality)
        if image_path is None:
            volume = np.zeros(reference_shape, dtype=np.float32)
        else:
            volume = robust_normalize(load_nifti(image_path), brain_mask)
        modality_crops.append(volume[bounds])

    slices = []
    for z in z_indices:
        channels = [resize_2d(volume[:, :, z], image_size, order=1) for volume in modality_crops]
        channels.append(resize_2d(mask_crop[:, :, z], image_size, order=0))
        slices.append(np.stack(channels, axis=0))
    return np.stack(slices, axis=0).astype(np.float32)


class SliceDataset(Dataset):
    def __init__(
        self,
        cases: list[Any],
        modalities: list[str],
        mask_name: str,
        num_slices: int,
        image_size: int,
        crop_margin: int,
        cache_dir: Path,
        force_rebuild_cache: bool,
        augment: bool,
    ) -> None:
        self.cases = cases
        self.modalities = modalities
        self.mask_name = mask_name
        self.num_slices = num_slices
        self.image_size = image_size
        self.crop_margin = crop_margin
        self.cache_dir = cache_dir
        self.force_rebuild_cache = force_rebuild_cache
        self.augment = augment
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self.cases)

    def cache_path(self, case: Any) -> Path:
        modalities = "-".join(self.modalities)
        return self.cache_dir / f"{case.subject_id}_{modalities}_{self.num_slices}s_{self.image_size}px.joblib"

    def load_or_build(self, case: Any) -> np.ndarray:
        cache_path = self.cache_path(case)
        if cache_path.exists() and not self.force_rebuild_cache:
            try:
                return joblib.load(cache_path)
            except Exception as exc:
                print(f"Rebuilding corrupt cache for {case.subject_id}: {exc}", flush=True)

        slices = preprocess_case_to_slices(
            case,
            self.modalities,
            self.mask_name,
            self.num_slices,
            self.image_size,
            self.crop_margin,
        )
        tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
        joblib.dump(slices, tmp_path, compress=3)
        tmp_path.replace(cache_path)
        return slices

    def __getitem__(self, index: int) -> tuple[Any, Any]:
        case = self.cases[index]
        slices = self.load_or_build(case)

        if self.augment:
            if random.random() < 0.5:
                slices = np.flip(slices, axis=2).copy()
            if random.random() < 0.5:
                slices = np.flip(slices, axis=3).copy()
            if random.random() < 0.5:
                noise = np.random.normal(0.0, 0.03, size=slices[:, :-1].shape).astype(np.float32)
                slices = slices.copy()
                slices[:, :-1] += noise

        return torch.from_numpy(slices), torch.tensor(case.label, dtype=torch.long)


class ResidualBlock2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.downsample = nn.Identity()

    def forward(self, x: Any) -> Any:
        identity = self.downsample(x)
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + identity, inplace=True)


class SliceCNNEncoder(nn.Module):
    def __init__(self, in_channels: int, base_channels: int, embed_dim: int) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.layer1 = nn.Sequential(
            ResidualBlock2D(base_channels, base_channels),
            ResidualBlock2D(base_channels, base_channels),
        )
        self.layer2 = nn.Sequential(
            ResidualBlock2D(base_channels, base_channels * 2, stride=2),
            ResidualBlock2D(base_channels * 2, base_channels * 2),
        )
        self.layer3 = nn.Sequential(
            ResidualBlock2D(base_channels * 2, base_channels * 4, stride=2),
            ResidualBlock2D(base_channels * 4, base_channels * 4),
        )
        self.layer4 = nn.Sequential(
            ResidualBlock2D(base_channels * 4, base_channels * 8, stride=2),
            ResidualBlock2D(base_channels * 8, base_channels * 8),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(base_channels * 8, embed_dim)

    def forward(self, x: Any) -> Any:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x).flatten(1)
        return self.proj(x)


class SliceTransformer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        base_channels: int,
        embed_dim: int,
        num_slices: int,
        num_layers: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
    ) -> None:
        super().__init__()
        self.num_slices = num_slices
        self.encoder = SliceCNNEncoder(in_channels, base_channels, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_slices + 1, embed_dim))
        transformer_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(transformer_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, 2),
        )
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: Any) -> Any:
        batch, slices, channels, height, width = x.shape
        x = x.reshape(batch * slices, channels, height, width)
        slice_embeddings = self.encoder(x).reshape(batch, slices, -1)
        cls_tokens = self.cls_token.expand(batch, -1, -1)
        tokens = torch.cat([cls_tokens, slice_embeddings], dim=1)
        tokens = tokens + self.pos_embed[:, : tokens.size(1), :]
        tokens = self.transformer(tokens)
        patient_embedding = self.norm(tokens[:, 0])
        return self.classifier(patient_embedding)


def make_loader(
    cases: list[Any],
    args: argparse.Namespace,
    cache_dir: Path,
    augment: bool,
    sampler: Any = None,
) -> Any:
    dataset = SliceDataset(
        cases=cases,
        modalities=args.modalities,
        mask_name=args.mask_name,
        num_slices=args.num_slices,
        image_size=args.image_size,
        crop_margin=args.crop_margin,
        cache_dir=cache_dir,
        force_rebuild_cache=args.force_rebuild_cache,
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
) -> tuple[float, np.ndarray, np.ndarray]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    all_labels: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(device_type="cuda", enabled=use_amp):
                logits = model(images)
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

    return total_loss / len(loader.dataset), np.concatenate(all_labels), np.concatenate(all_probs)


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

    labels = load_labels(args.label_csv, args.id_col, args.grade_col)
    cases = build_cases(args.data_dir, labels, args.max_cases)
    y = np.array([case.label for case in cases], dtype=int)
    train_idx, val_idx, test_idx = stratified_three_way_split(y, args.seed)
    train_cases = [cases[i] for i in train_idx]
    val_cases = [cases[i] for i in val_idx]
    test_cases = [cases[i] for i in test_idx]

    split_summary = {
        "all": class_counts(y),
        "train": class_counts(y[train_idx]),
        "validation": class_counts(y[val_idx]),
        "test": class_counts(y[test_idx]),
        "modalities": args.modalities,
        "num_slices": args.num_slices,
        "image_size": args.image_size,
        "model": "cnn_slice_encoder_plus_transformer",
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

    cache_dir = args.cache_dir or args.out_dir / "slice_cache"
    train_labels = np.array([case.label for case in train_cases], dtype=int)
    class_sample_counts = np.bincount(train_labels, minlength=2)
    sample_weights = 1.0 / np.maximum(class_sample_counts[train_labels], 1)
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )

    train_loader = make_loader(train_cases, args, cache_dir, augment=True, sampler=sampler)
    val_loader = make_loader(val_cases, args, cache_dir, augment=False)
    test_loader = make_loader(test_cases, args, cache_dir, augment=False)

    model = SliceTransformer(
        in_channels=len(args.modalities) + 1,
        base_channels=args.base_channels,
        embed_dim=args.embed_dim,
        num_slices=args.num_slices,
        num_layers=args.transformer_layers,
        num_heads=args.transformer_heads,
        mlp_ratio=args.transformer_mlp_ratio,
        dropout=args.dropout,
    ).to(device)
    class_weights = len(train_labels) / (2.0 * np.maximum(class_sample_counts, 1))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    best_score = -math.inf
    best_epoch = 0
    history = []
    checkpoint_path = args.out_dir / "best_slice_transformer.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss, train_y, train_prob = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            scaler=scaler,
            use_amp=args.amp and device.type == "cuda",
        )
        val_loss, val_y, val_prob = run_epoch(model, val_loader, criterion, device)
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
    val_loss, val_y, val_prob = run_epoch(model, val_loader, criterion, device)
    threshold, threshold_score = choose_threshold(val_y, val_prob)
    test_loss, test_y, test_prob = run_epoch(model, test_loader, criterion, device)
    metrics = {
        "split_summary": split_summary,
        "best_epoch": best_epoch,
        "best_val_balanced_accuracy": best_score,
        "chosen_threshold": threshold,
        "threshold_val_balanced_accuracy": threshold_score,
        "validation": evaluate_predictions(val_y, val_prob, threshold=threshold),
        "test": evaluate_predictions(test_y, test_prob, threshold=threshold),
    }
    with (args.out_dir / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)

    pd.DataFrame(
        {
            "subject_id": [case.subject_id for case in test_cases],
            "true_label": test_y,
            "prob_high_grade": test_prob,
            "pred_label": (test_prob >= threshold).astype(int),
        }
    ).to_csv(args.out_dir / "test_predictions.csv", index=False)

    print("Final test metrics", flush=True)
    print(json.dumps(metrics["test"], indent=2), flush=True)
    print(f"Artifacts written to: {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
