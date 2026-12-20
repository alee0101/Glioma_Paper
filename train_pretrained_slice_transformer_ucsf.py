#!/usr/bin/env python3
"""
Pretrained ResNet18 slice encoder + Transformer aggregation for UCSF-PDGM.

Patient-level label definition:
  - low grade  = WHO CNS grade 2 or 3, encoded as 0
  - high grade = WHO CNS grade 4, encoded as 1

Each patient is represented by fixed axial MRI slices. An ImageNet-pretrained
ResNet18 encodes each 2D slice, and a Transformer learns inter-slice context.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

try:
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        roc_auc_score,
    )
    from torch.utils.data import WeightedRandomSampler

    from train_resnet_ucsf import (
        build_cases,
        class_counts,
        load_labels,
        stratified_three_way_split,
    )
    from train_slice_transformer_ucsf import make_loader

    MISSING_DEPENDENCY = None
except ModuleNotFoundError as exc:
    MISSING_DEPENDENCY = exc.name
    class _MissingNN:
        Module = object

    nn = _MissingNN()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train pretrained ResNet18 + Transformer over MRI slices.")
    parser.add_argument("--data-dir", type=Path, default=Path("UCSF-PDGM-v5"))
    parser.add_argument("--label-csv", type=Path, default=Path("UCSF-PDGM-metadata_v5.csv"))
    parser.add_argument("--id-col", default="ID")
    parser.add_argument("--grade-col", default="WHO CNS Grade")
    parser.add_argument("--modalities", nargs="+", default=["T1c_bias", "T2_bias", "FLAIR_bias", "ADC"])
    parser.add_argument("--mask-name", default="tumor_segmentation")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/pretrained_slice_transformer"))
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/slice_pooling_cnn/slice_cache"))
    parser.add_argument("--force-rebuild-cache", action="store_true")
    parser.add_argument("--seed", type=int, default=229)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--encoder-lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--num-slices", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--crop-margin", type=int, default=16)
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--transformer-heads", type=int, default=4)
    parser.add_argument("--transformer-mlp-ratio", type=float, default=4.0)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--freeze-encoder-epochs", type=int, default=5)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--max-cases", type=int, default=None)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def adapt_resnet_first_conv(model: nn.Module, in_channels: int) -> None:
    old_conv = model.conv1
    new_conv = nn.Conv2d(
        in_channels,
        old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=False,
    )
    with torch.no_grad():
        if in_channels == 3:
            new_conv.weight.copy_(old_conv.weight)
        elif in_channels > 3:
            new_conv.weight[:, :3].copy_(old_conv.weight)
            mean_weight = old_conv.weight.mean(dim=1, keepdim=True)
            for channel in range(3, in_channels):
                new_conv.weight[:, channel : channel + 1].copy_(mean_weight)
        else:
            new_conv.weight.copy_(old_conv.weight[:, :in_channels])
    model.conv1 = new_conv


def conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class ResNetBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample: nn.Module | None = None) -> None:
        super().__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: Any) -> Any:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return self.relu(out)


class LocalResNet18(nn.Module):
    """ResNet18 with torchvision-compatible state_dict keys, avoiding torchvision import."""

    def __init__(self, num_classes: int = 1000) -> None:
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 2)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def _make_layer(self, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes * ResNetBasicBlock.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * ResNetBasicBlock.expansion, stride),
                nn.BatchNorm2d(planes * ResNetBasicBlock.expansion),
            )
        layers = [ResNetBasicBlock(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * ResNetBasicBlock.expansion
        for _ in range(1, blocks):
            layers.append(ResNetBasicBlock(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x: Any) -> Any:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


def build_resnet18(pretrained: bool) -> nn.Module:
    model = LocalResNet18()
    if pretrained:
        weights_url = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
        state_dict = torch.hub.load_state_dict_from_url(weights_url, progress=True)
        model.load_state_dict(state_dict)
    return model


class PretrainedResNetSliceEncoder(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int, pretrained: bool = True) -> None:
        super().__init__()
        backbone = build_resnet18(pretrained)
        adapt_resnet_first_conv(backbone, in_channels)
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, x: Any) -> Any:
        return self.proj(self.features(x))


class PretrainedSliceTransformer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        num_slices: int,
        num_layers: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
        pretrained: bool,
    ) -> None:
        super().__init__()
        self.encoder = PretrainedResNetSliceEncoder(in_channels, embed_dim, pretrained=pretrained)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_slices + 1, embed_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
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

    def set_encoder_trainable(self, trainable: bool) -> None:
        for param in self.encoder.features.parameters():
            param.requires_grad = trainable

    def forward(self, x: Any) -> Any:
        batch, slices, channels, height, width = x.shape
        x = x.reshape(batch * slices, channels, height, width)
        slice_embeddings = self.encoder(x).reshape(batch, slices, -1)
        cls_tokens = self.cls_token.expand(batch, -1, -1)
        tokens = torch.cat([cls_tokens, slice_embeddings], dim=1)
        tokens = tokens + self.pos_embed[:, : tokens.size(1), :]
        tokens = self.transformer(tokens)
        return self.classifier(self.norm(tokens[:, 0]))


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


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if MISSING_DEPENDENCY is not None:
        raise SystemExit(f"Missing Python dependency: {MISSING_DEPENDENCY}. Install requirements_pretrained_transformer.txt.")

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
        "model": "imagenet_resnet18_slice_encoder_plus_transformer",
        "pretrained": not args.no_pretrained,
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

    train_labels = np.array([case.label for case in train_cases], dtype=int)
    class_sample_counts = np.bincount(train_labels, minlength=2)
    sample_weights = 1.0 / np.maximum(class_sample_counts[train_labels], 1)
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )
    train_loader = make_loader(train_cases, args, args.cache_dir, augment=True, sampler=sampler)
    val_loader = make_loader(val_cases, args, args.cache_dir, augment=False)
    test_loader = make_loader(test_cases, args, args.cache_dir, augment=False)

    model = PretrainedSliceTransformer(
        in_channels=len(args.modalities) + 1,
        embed_dim=args.embed_dim,
        num_slices=args.num_slices,
        num_layers=args.transformer_layers,
        num_heads=args.transformer_heads,
        mlp_ratio=args.transformer_mlp_ratio,
        dropout=args.dropout,
        pretrained=not args.no_pretrained,
    ).to(device)
    model.set_encoder_trainable(args.freeze_encoder_epochs <= 0)

    class_weights = len(train_labels) / (2.0 * np.maximum(class_sample_counts, 1))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": args.encoder_lr},
            {
                "params": [
                    p for name, p in model.named_parameters()
                    if not name.startswith("encoder.")
                ],
                "lr": args.lr,
            },
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    best_score = -math.inf
    best_epoch = 0
    history = []
    checkpoint_path = args.out_dir / "best_pretrained_slice_transformer.pt"

    for epoch in range(1, args.epochs + 1):
        if epoch == args.freeze_encoder_epochs + 1:
            model.set_encoder_trainable(True)
            print("Unfroze pretrained slice encoder.", flush=True)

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
            "lr": scheduler.get_last_lr()[1],
            "encoder_lr": scheduler.get_last_lr()[0],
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
