#!/usr/bin/env python3
"""Slice-level interpretability for the pretrained slice Transformer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from train_pretrained_slice_transformer_ucsf import PretrainedSliceTransformer
from train_resnet_ucsf import build_cases, load_labels, stratified_three_way_split
from train_slice_transformer_ucsf import SliceDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create slice-occlusion interpretability for pretrained Transformer.")
    parser.add_argument("--data-dir", type=Path, default=Path("UCSF-PDGM-v5"))
    parser.add_argument("--label-csv", type=Path, default=Path("UCSF-PDGM-metadata_v5.csv"))
    parser.add_argument("--id-col", default="ID")
    parser.add_argument("--grade-col", default="WHO CNS Grade")
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/pretrained_slice_transformer/best_pretrained_slice_transformer.pt"))
    parser.add_argument("--metrics-json", type=Path, default=Path("outputs/pretrained_slice_transformer/metrics.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/slice_pooling_cnn/slice_cache"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/interpretability/pretrained_slice_transformer"))
    parser.add_argument("--modalities", nargs="+", default=["T1c_bias", "T2_bias", "FLAIR_bias", "ADC"])
    parser.add_argument("--mask-name", default="tumor_segmentation")
    parser.add_argument("--num-slices", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--crop-margin", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=229)
    parser.add_argument("--max-subjects", type=int, default=None)
    return parser.parse_args()


def build_model(checkpoint: dict[str, Any], in_channels: int, device: Any) -> Any:
    ckpt_args = checkpoint["args"]
    model = PretrainedSliceTransformer(
        in_channels=in_channels,
        embed_dim=ckpt_args.get("embed_dim", 256),
        num_slices=ckpt_args.get("num_slices", 32),
        num_layers=ckpt_args.get("transformer_layers", 2),
        num_heads=ckpt_args.get("transformer_heads", 4),
        mlp_ratio=ckpt_args.get("transformer_mlp_ratio", 4.0),
        dropout=ckpt_args.get("dropout", 0.3),
        pretrained=False,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def probability_high_grade(model: Any, slices: Any, device: Any) -> float:
    with torch.no_grad():
        logits = model(slices.to(device))
        prob = torch.softmax(logits, dim=1)[:, 1]
    return float(prob.item())


def save_subject_plot(subject_df: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(10, 4))
    plt.bar(subject_df["slice_index"], subject_df["importance"])
    plt.xlabel("Slice index")
    plt.ylabel("Occlusion importance")
    plt.title(f"{subject_df['subject_id'].iloc[0]} slice importance")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_montage(slices: np.ndarray, importance: np.ndarray, output_path: Path, top_k: int = 8) -> None:
    top_indices = np.argsort(-importance)[:top_k]
    cols = min(4, top_k)
    rows = int(np.ceil(top_k / cols))
    plt.figure(figsize=(3 * cols, 3 * rows))
    for panel, slice_idx in enumerate(top_indices, start=1):
        image = slices[slice_idx, 0]
        mask = slices[slice_idx, -1]
        plt.subplot(rows, cols, panel)
        plt.imshow(image, cmap="gray")
        plt.imshow(np.ma.masked_where(mask <= 0, mask), cmap="autumn", alpha=0.45)
        plt.title(f"z={slice_idx}, imp={importance[slice_idx]:.3f}")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = build_model(checkpoint, in_channels=len(args.modalities) + 1, device=device)
    with args.metrics_json.open() as f:
        metrics = json.load(f)
    threshold = metrics["chosen_threshold"]

    labels = load_labels(args.label_csv, args.id_col, args.grade_col)
    cases = build_cases(args.data_dir, labels, args.max_subjects)
    y = np.array([case.label for case in cases], dtype=int)
    _, _, test_idx = stratified_three_way_split(y, args.seed)
    test_cases = [cases[i] for i in test_idx]
    if args.max_subjects is not None:
        test_cases = test_cases[: args.max_subjects]

    dataset = SliceDataset(
        cases=test_cases,
        modalities=args.modalities,
        mask_name=args.mask_name,
        num_slices=args.num_slices,
        image_size=args.image_size,
        crop_margin=args.crop_margin,
        cache_dir=args.cache_dir,
        force_rebuild_cache=False,
        augment=False,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    rows = []
    subject_rows = []
    for case, (slices, label) in zip(test_cases, loader):
        base_prob = probability_high_grade(model, slices, device)
        true_label = int(label.item())
        pred_label = int(base_prob >= threshold)
        base_true_prob = base_prob if true_label == 1 else 1.0 - base_prob

        importances = []
        for slice_idx in range(slices.shape[1]):
            occluded = slices.clone()
            occluded[:, slice_idx] = 0.0
            occluded_prob = probability_high_grade(model, occluded, device)
            occluded_true_prob = occluded_prob if true_label == 1 else 1.0 - occluded_prob
            importance = max(0.0, base_true_prob - occluded_true_prob)
            importances.append(importance)
            rows.append(
                {
                    "subject_id": case.subject_id,
                    "true_label": true_label,
                    "pred_label": pred_label,
                    "base_prob_high_grade": base_prob,
                    "slice_index": slice_idx,
                    "importance": importance,
                    "occluded_prob_high_grade": occluded_prob,
                }
            )

        importances_np = np.asarray(importances)
        subject_rows.append(
            {
                "subject_id": case.subject_id,
                "true_label": true_label,
                "pred_label": pred_label,
                "base_prob_high_grade": base_prob,
                "top_slice": int(importances_np.argmax()),
                "top_slice_importance": float(importances_np.max()),
                "mean_slice_importance": float(importances_np.mean()),
            }
        )

        subject_df = pd.DataFrame([row for row in rows if row["subject_id"] == case.subject_id])
        save_subject_plot(subject_df, args.out_dir / f"{case.subject_id}_slice_importance.png")
        save_montage(
            slices.squeeze(0).numpy(),
            importances_np,
            args.out_dir / f"{case.subject_id}_top_slices.png",
        )

    slice_df = pd.DataFrame(rows)
    subject_df = pd.DataFrame(subject_rows).sort_values("top_slice_importance", ascending=False)
    slice_df.to_csv(args.out_dir / "slice_occlusion_importance.csv", index=False)
    subject_df.to_csv(args.out_dir / "subject_occlusion_summary.csv", index=False)

    global_importance = (
        slice_df.groupby("slice_index")["importance"]
        .agg(["mean", "std", "max"])
        .reset_index()
        .sort_values("mean", ascending=False)
    )
    global_importance.to_csv(args.out_dir / "global_slice_importance.csv", index=False)

    plt.figure(figsize=(10, 4))
    plt.bar(global_importance.sort_values("slice_index")["slice_index"], global_importance.sort_values("slice_index")["mean"])
    plt.xlabel("Slice index")
    plt.ylabel("Mean occlusion importance")
    plt.title("Global slice importance across test subjects")
    plt.tight_layout()
    plt.savefig(args.out_dir / "global_slice_importance.png", dpi=200)
    plt.close()

    print(f"Saved pretrained Transformer interpretability artifacts to {args.out_dir}")


if __name__ == "__main__":
    main()
