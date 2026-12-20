#!/usr/bin/env python3
"""
3D ResNet for UCSF-PDGM glioma grade classification.

Label definition for this project:
  - low grade  = WHO CNS grade 2 or 3, encoded as 0
  - high grade = WHO CNS grade 4, encoded as 1

The script uses the same patient-level 70/15/15 stratified split as the
logistic-regression baseline, crops each MRI around the tumor mask, resamples
to a fixed 3D shape, trains a compact 3D ResNet, and evaluates on the test set.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import joblib
    import nibabel as nib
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

    MISSING_DEPENDENCY = None
except ModuleNotFoundError as exc:
    MISSING_DEPENDENCY = exc.name
    Dataset = object
    class _MissingNN:
        Module = object

    nn = _MissingNN()


SUBJECT_RE = re.compile(r"UCSF-PDGM-(\d{3,4})")
DEFAULT_MODALITIES = ("T1c_bias", "T2_bias", "FLAIR_bias", "ADC")


@dataclass(frozen=True)
class SubjectCase:
    subject_id: str
    case_dir: Path
    label: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a compact 3D ResNet on UCSF-PDGM.")
    parser.add_argument("--data-dir", type=Path, default=Path("UCSF-PDGM-v5"))
    parser.add_argument("--label-csv", type=Path, default=Path("UCSF-PDGM-metadata_v5.csv"))
    parser.add_argument("--id-col", default="ID")
    parser.add_argument("--grade-col", default="WHO CNS Grade")
    parser.add_argument("--modalities", nargs="+", default=list(DEFAULT_MODALITIES))
    parser.add_argument("--mask-name", default="tumor_segmentation")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/resnet_baseline"))
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--force-rebuild-cache", action="store_true")
    parser.add_argument("--seed", type=int, default=229)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--crop-size", type=int, nargs=3, default=(96, 96, 96))
    parser.add_argument("--crop-margin", type=int, default=16)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--amp", action="store_true", help="Use mixed precision on CUDA.")
    parser.add_argument("--max-cases", type=int, default=None)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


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
    number_match = re.search(r"\b([234])\b", text)
    if number_match:
        grade = int(number_match.group(1))
        return 0 if grade in (2, 3) else 1
    if "low" in text or "lgg" in text:
        return 0
    if "high" in text or "hgg" in text or "glioblastoma" in text:
        return 1
    return None


def subject_id_from_path(path: Path) -> str | None:
    match = SUBJECT_RE.search(path.name)
    if not match:
        return None
    return f"UCSF-PDGM-{int(match.group(1)):04d}"


def find_subject_dirs(data_dir: Path) -> dict[str, Path]:
    subject_dirs: dict[str, Path] = {}
    for path in sorted(data_dir.glob("*_nifti")):
        subject_id = subject_id_from_path(path)
        if subject_id is None or "_FU" in path.name:
            continue
        subject_dirs.setdefault(subject_id, path)
    return subject_dirs


def load_labels(label_csv: Path, id_col: str, grade_col: str) -> dict[str, int]:
    labels_df = pd.read_csv(label_csv)
    labels: dict[str, int] = {}
    for _, row in labels_df.iterrows():
        label = grade_to_binary(row[grade_col])
        if label is not None:
            labels[normalize_subject_id(row[id_col])] = label
    if not labels:
        raise ValueError(f"No usable labels found in {label_csv}.")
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
    print(f"Matched {len(cases)} labeled baseline scans. Labels without images: {len(set(labels) - set(subject_dirs))}.")
    if len(cases) < 10:
        raise ValueError("Too few matched cases to train.")
    return cases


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


def find_modality_file(case_dir: Path, subject_id: str, modality: str) -> Path | None:
    exact = case_dir / f"{subject_id}_{modality}.nii.gz"
    if exact.exists():
        return exact
    matches = sorted(case_dir.glob(f"*_{modality}.nii.gz"))
    return matches[0] if matches else None


def load_nifti(path: Path) -> np.ndarray:
    data = np.asarray(nib.load(str(path)).get_fdata(dtype=np.float32))
    return np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)


def robust_normalize(volume: np.ndarray, brain_mask: np.ndarray | None) -> np.ndarray:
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
    scale = iqr if iqr > 1e-6 else np.std(values) + 1e-6
    return ((clipped - median) / scale).astype(np.float32)


def crop_bounds(mask: np.ndarray, margin: int, shape: tuple[int, int, int]) -> tuple[slice, slice, slice]:
    if np.any(mask):
        coords = np.argwhere(mask)
        mins = np.maximum(coords.min(axis=0) - margin, 0)
        maxs = np.minimum(coords.max(axis=0) + margin + 1, np.array(shape))
    else:
        center = np.array(shape) // 2
        half = np.array(shape) // 4
        mins = np.maximum(center - half, 0)
        maxs = np.minimum(center + half, np.array(shape))
    return tuple(slice(int(lo), int(hi)) for lo, hi in zip(mins, maxs))


def resize_volume(volume: np.ndarray, target_shape: tuple[int, int, int], order: int) -> np.ndarray:
    zoom = [target / max(src, 1) for target, src in zip(target_shape, volume.shape)]
    resized = ndimage.zoom(volume, zoom=zoom, order=order)
    output = np.zeros(target_shape, dtype=np.float32)
    common = tuple(slice(0, min(a, b)) for a, b in zip(target_shape, resized.shape))
    output[common] = resized[common]
    return output


def preprocess_case(
    case: SubjectCase,
    modalities: list[str],
    mask_name: str,
    crop_size: tuple[int, int, int],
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
    channels = []
    for modality in modalities:
        image_path = find_modality_file(case.case_dir, case.subject_id, modality)
        if image_path is None:
            volume = np.zeros(reference_shape, dtype=np.float32)
        else:
            volume = robust_normalize(load_nifti(image_path), brain_mask)
        cropped = volume[bounds]
        channels.append(resize_volume(cropped, crop_size, order=1))

    mask_crop = tumor_mask[bounds].astype(np.float32)
    channels.append(resize_volume(mask_crop, crop_size, order=0))
    return np.stack(channels, axis=0).astype(np.float32)


class GliomaVolumeDataset(Dataset):
    def __init__(
        self,
        cases: list[SubjectCase],
        modalities: list[str],
        mask_name: str,
        crop_size: tuple[int, int, int],
        crop_margin: int,
        cache_dir: Path,
        force_rebuild_cache: bool,
        augment: bool,
    ) -> None:
        self.cases = cases
        self.modalities = modalities
        self.mask_name = mask_name
        self.crop_size = crop_size
        self.crop_margin = crop_margin
        self.cache_dir = cache_dir
        self.force_rebuild_cache = force_rebuild_cache
        self.augment = augment
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self.cases)

    def cache_path(self, case: SubjectCase) -> Path:
        size = "x".join(str(v) for v in self.crop_size)
        modalities = "-".join(self.modalities)
        return self.cache_dir / f"{case.subject_id}_{modalities}_{size}.joblib"

    def __getitem__(self, index: int) -> tuple[Any, Any]:
        case = self.cases[index]
        cache_path = self.cache_path(case)
        if cache_path.exists() and not self.force_rebuild_cache:
            volume = joblib.load(cache_path)
        else:
            volume = preprocess_case(
                case,
                self.modalities,
                self.mask_name,
                self.crop_size,
                self.crop_margin,
            )
            joblib.dump(volume, cache_path, compress=3)

        if self.augment:
            for axis in (1, 2, 3):
                if random.random() < 0.5:
                    volume = np.flip(volume, axis=axis).copy()
            if random.random() < 0.5:
                noise = np.random.normal(0.0, 0.03, size=volume[:-1].shape).astype(np.float32)
                volume = volume.copy()
                volume[:-1] += noise

        return torch.from_numpy(volume), torch.tensor(case.label, dtype=torch.long)


class BasicBlock3D(nn.Module):
    expansion = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_channels),
            )
        else:
            self.downsample = nn.Identity()

    def forward(self, x: Any) -> Any:
        identity = self.downsample(x)
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = F.relu(out + identity, inplace=True)
        return out


class SmallResNet3D(nn.Module):
    def __init__(self, in_channels: int, base_channels: int, num_classes: int = 2) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, base_channels, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm3d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = self._make_layer(base_channels, base_channels, blocks=2, stride=1)
        self.layer2 = self._make_layer(base_channels, base_channels * 2, blocks=2, stride=2)
        self.layer3 = self._make_layer(base_channels * 2, base_channels * 4, blocks=2, stride=2)
        self.layer4 = self._make_layer(base_channels * 4, base_channels * 8, blocks=2, stride=2)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.dropout = nn.Dropout(p=0.25)
        self.fc = nn.Linear(base_channels * 8, num_classes)

    @staticmethod
    def _make_layer(in_channels: int, out_channels: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [BasicBlock3D(in_channels, out_channels, stride=stride)]
        for _ in range(1, blocks):
            layers.append(BasicBlock3D(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x: Any) -> Any:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        return self.fc(x)


def class_counts(labels: np.ndarray) -> dict[str, int]:
    return {"low_grade": int(np.sum(labels == 0)), "high_grade": int(np.sum(labels == 1))}


def make_loader(
    cases: list[SubjectCase],
    args: argparse.Namespace,
    cache_dir: Path,
    augment: bool,
    shuffle: bool,
    sampler: Any = None,
) -> Any:
    dataset = GliomaVolumeDataset(
        cases=cases,
        modalities=args.modalities,
        mask_name=args.mask_name,
        crop_size=tuple(args.crop_size),
        crop_margin=args.crop_margin,
        cache_dir=cache_dir,
        force_rebuild_cache=args.force_rebuild_cache,
        augment=augment,
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle if sampler is None else False,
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
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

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
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())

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
        raise SystemExit(
            f"Missing Python dependency: {MISSING_DEPENDENCY}. Install with:\n"
            "  python -m pip install -r requirements_resnet.txt"
        )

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
        "crop_size": args.crop_size,
    }
    print(json.dumps(split_summary, indent=2), flush=True)
    pd.DataFrame(
        {
            "subject_id": [case.subject_id for case in cases],
            "label": y,
            "split": [
                "train" if i in set(train_idx) else "validation" if i in set(val_idx) else "test"
                for i in range(len(cases))
            ],
        }
    ).to_csv(args.out_dir / "splits.csv", index=False)

    cache_dir = args.cache_dir or args.out_dir / "volume_cache"
    train_labels = np.array([case.label for case in train_cases], dtype=int)
    class_sample_counts = np.bincount(train_labels, minlength=2)
    sample_weights = 1.0 / np.maximum(class_sample_counts[train_labels], 1)
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )

    train_loader = make_loader(train_cases, args, cache_dir, augment=True, shuffle=False, sampler=sampler)
    val_loader = make_loader(val_cases, args, cache_dir, augment=False, shuffle=False)
    test_loader = make_loader(test_cases, args, cache_dir, augment=False, shuffle=False)

    model = SmallResNet3D(
        in_channels=len(args.modalities) + 1,
        base_channels=args.base_channels,
        num_classes=2,
    ).to(device)
    class_weights = len(train_labels) / (2.0 * np.maximum(class_sample_counts, 1))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    best_score = -math.inf
    best_epoch = 0
    history = []
    checkpoint_path = args.out_dir / "best_resnet.pt"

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
