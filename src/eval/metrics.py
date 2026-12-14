"""Evaluation metrics, confusion matrix plots, and latency checks."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch import nn
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@torch.inference_mode()
def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run model over a DataLoader and return (y_true, y_pred, y_prob)."""
    model.eval()
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        logits = model(inputs)
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)

        all_targets.append(targets.numpy())
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    return (
        np.concatenate(all_targets),
        np.concatenate(all_preds),
        np.concatenate(all_probs),
    )


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Overall, macro, weighted, and per-class metrics plus confusion matrix."""
    label_ids = list(range(len(class_names)))
    accuracy = float(accuracy_score(y_true, y_pred))

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=label_ids, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=label_ids, average="weighted", zero_division=0
    )
    per_p, per_r, per_f1, per_support = precision_recall_fscore_support(
        y_true, y_pred, labels=label_ids, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=label_ids)

    per_class: dict[str, dict[str, float | int]] = {}
    for idx, cls_name in enumerate(class_names):
        per_class[cls_name] = {
            "precision": round(float(per_p[idx]), 6),
            "recall": round(float(per_r[idx]), 6),
            "f1": round(float(per_f1[idx]), 6),
            "support": int(per_support[idx]),
        }

    return {
        "num_samples": int(len(y_true)),
        "accuracy": round(accuracy, 6),
        "macro_precision": round(float(macro_p), 6),
        "macro_recall": round(float(macro_r), 6),
        "macro_f1": round(float(macro_f1), 6),
        "weighted_precision": round(float(weighted_p), 6),
        "weighted_recall": round(float(weighted_r), 6),
        "weighted_f1": round(float(weighted_f1), 6),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def plot_confusion_matrix(
    cm: np.ndarray | list[list[int]],
    class_names: Sequence[str],
    output_path: str | Path,
    title: str = "Confusion Matrix",
) -> Path:
    """Save an annotated confusion matrix PNG."""
    cm_arr = np.asarray(cm, dtype=np.int64)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm_arr,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        ax=ax,
    )
    ax.set_title(title, fontsize=13, pad=12)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


@torch.inference_mode()
def measure_inference_latency(
    model: nn.Module,
    device: torch.device,
    image_size: int = 224,
    batch_size: int = 1,
    warmup_iters: int = 10,
    measure_iters: int = 50,
) -> dict[str, float]:
    """Benchmark average forward-pass time in ms/batch and ms/image."""
    model.eval()
    dummy_input = torch.randn(batch_size, 3, image_size, image_size, device=device)

    for _ in range(warmup_iters):
        _ = model(dummy_input)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    start = time.perf_counter()
    for _ in range(measure_iters):
        _ = model(dummy_input)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_s = time.perf_counter() - start

    ms_per_batch = (elapsed_s / measure_iters) * 1000.0
    ms_per_image = ms_per_batch / batch_size
    return {
        "batch_size": int(batch_size),
        "ms_per_batch": round(ms_per_batch, 4),
        "ms_per_image": round(ms_per_image, 4),
    }


def get_checkpoint_size_mb(checkpoint_path: str | Path) -> float:
    """Checkpoint file size in MB."""
    path = Path(checkpoint_path)
    if not path.exists():
        return 0.0
    return round(path.stat().st_size / (1024.0 * 1024.0), 4)


def evaluate_and_save(
    model: nn.Module,
    loader: DataLoader,
    class_names: Sequence[str],
    device: torch.device,
    output_dir: str | Path,
    split_name: str = "test",
    image_size: int = 224,
    checkpoint_path: str | Path | None = None,
    model_name: str = "",
) -> dict[str, Any]:
    """Evaluate a split and write metrics JSON + confusion matrix PNG."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    y_true, y_pred, _ = collect_predictions(model, loader, device)
    metrics = compute_classification_metrics(y_true, y_pred, class_names)
    metrics["split"] = split_name
    metrics["model_name"] = model_name
    metrics["device"] = str(device)

    metrics["inference_latency"] = {
        "batch_1": measure_inference_latency(model, device, image_size=image_size, batch_size=1),
        "batch_32": measure_inference_latency(model, device, image_size=image_size, batch_size=32),
    }
    if checkpoint_path is not None:
        metrics["checkpoint_size_mb"] = get_checkpoint_size_mb(checkpoint_path)

    prefix = "" if split_name == "test" else f"{split_name}_"
    cm_path = out_dir / f"{prefix}confusion_matrix.png"
    json_path = out_dir / f"{prefix}metrics.json"

    title_name = model_name or "Model"
    plot_confusion_matrix(
        metrics["confusion_matrix"],
        class_names=class_names,
        output_path=cm_path,
        title=f"{title_name} ({split_name}) - Acc {metrics['accuracy']:.3f}, Macro F1 {metrics['macro_f1']:.3f}",
    )
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics
