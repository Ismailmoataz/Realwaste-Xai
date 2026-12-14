"""Two-stage training and MLflow logging for RealWaste models."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import random
from pathlib import Path
from typing import Any

# Keep MLflow quiet and allow local mlruns/ store on MLflow 3.x.
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import mlflow
import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import create_dataloaders
from src.data.prepare_splits import REALWASTE_CLASSES
from src.eval.metrics import evaluate_and_save
from src.models.classifiers import (
    SUPPORTED_MODELS,
    apply_stage_train_mode,
    build_model,
    count_parameters,
    set_backbone_trainable,
)

LOGGER = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path: Path) -> dict[str, Any]:
    """Load experiment YAML config."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_class_weights(summary_path: Path, device: torch.device) -> torch.Tensor:
    """Load inverse-frequency class weights from dataset_summary.json."""
    if not summary_path.exists():
        raise FileNotFoundError(
            f"Dataset summary not found at '{summary_path}'. Run prepare_splits first."
        )
    with summary_path.open("r", encoding="utf-8") as f:
        summary = json.load(f)
    weights = summary["class_weights_list"]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    backbone_trainable: bool = True,
    desc: str = "",
) -> dict[str, float]:
    """Run one train or val epoch and return loss, accuracy, and macro F1."""
    is_train = optimizer is not None
    if is_train:
        apply_stage_train_mode(model, backbone_trainable=backbone_trainable)
    else:
        model.eval()

    total_loss = 0.0
    total_samples = 0
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []

    ctx = torch.enable_grad() if is_train else torch.inference_mode()
    with ctx:
        for inputs, targets in tqdm(loader, desc=desc, leave=False):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(inputs)
            loss = criterion(logits, targets)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = targets.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            preds = logits.argmax(dim=1)
            all_targets.append(targets.cpu().numpy())
            all_preds.append(preds.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    avg_loss = total_loss / max(total_samples, 1)
    acc = float((y_true == y_pred).mean())
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    return {
        "loss": avg_loss,
        "accuracy": acc,
        "macro_f1": macro_f1,
    }


def _is_better_checkpoint(
    candidate_f1: float,
    candidate_loss: float,
    best_f1: float,
    best_loss: float,
) -> bool:
    """Higher val macro F1 wins; lower val loss breaks ties."""
    if candidate_f1 > best_f1 + 1e-6:
        return True
    if abs(candidate_f1 - best_f1) <= 1e-6 and candidate_loss < best_loss:
        return True
    return False


def train_stage(
    model: nn.Module,
    model_name: str,
    stage_name: str,
    loaders: dict[str, DataLoader],
    criterion: nn.Module,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    backbone_trainable: bool,
    global_step_offset: int,
    best_state: dict[str, Any],
) -> tuple[int, dict[str, Any]]:
    """Train one stage with CosineAnnealingLR and early stopping."""
    if epochs <= 0:
        return global_step_offset, best_state

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    stage_best_f1 = -1.0
    stage_best_loss = float("inf")
    stage_best_weights: dict[str, torch.Tensor] | None = None
    no_improve_count = 0

    for epoch_idx in range(1, epochs + 1):
        global_epoch = global_step_offset + epoch_idx
        current_lr = optimizer.param_groups[0]["lr"]

        train_stats = run_epoch(
            model=model,
            loader=loaders["train"],
            criterion=criterion,
            device=device,
            optimizer=optimizer,
            backbone_trainable=backbone_trainable,
            desc=f"{model_name} | {stage_name} Ep {epoch_idx}/{epochs} [train]",
        )
        val_stats = run_epoch(
            model=model,
            loader=loaders["val"],
            criterion=criterion,
            device=device,
            optimizer=None,
            backbone_trainable=backbone_trainable,
            desc=f"{model_name} | {stage_name} Ep {epoch_idx}/{epochs} [val]",
        )
        scheduler.step()

        mlflow.log_metrics(
            {
                "train_loss": train_stats["loss"],
                "train_accuracy": train_stats["accuracy"],
                "train_macro_f1": train_stats["macro_f1"],
                "val_loss": val_stats["loss"],
                "val_accuracy": val_stats["accuracy"],
                "val_macro_f1": val_stats["macro_f1"],
                "lr": current_lr,
            },
            step=global_epoch,
        )

        LOGGER.info(
            "[%s | %s %d/%d] lr=%.2e | train_loss=%.4f acc=%.4f f1=%.4f | val_loss=%.4f acc=%.4f f1=%.4f",
            model_name,
            stage_name,
            epoch_idx,
            epochs,
            current_lr,
            train_stats["loss"],
            train_stats["accuracy"],
            train_stats["macro_f1"],
            val_stats["loss"],
            val_stats["accuracy"],
            val_stats["macro_f1"],
        )

        if _is_better_checkpoint(
            val_stats["macro_f1"], val_stats["loss"], stage_best_f1, stage_best_loss
        ):
            stage_best_f1 = val_stats["macro_f1"]
            stage_best_loss = val_stats["loss"]
            stage_best_weights = copy.deepcopy(model.state_dict())
            no_improve_count = 0
        else:
            no_improve_count += 1

        if _is_better_checkpoint(
            val_stats["macro_f1"],
            val_stats["loss"],
            best_state["val_macro_f1"],
            best_state["val_loss"],
        ):
            best_state = {
                "model_state_dict": copy.deepcopy(model.state_dict()),
                "val_macro_f1": val_stats["macro_f1"],
                "val_loss": val_stats["loss"],
                "val_accuracy": val_stats["accuracy"],
                "best_epoch": global_epoch,
                "best_stage": stage_name,
            }

        if patience > 0 and no_improve_count >= patience:
            LOGGER.info(
                "%s (%s): early stopping triggered after %d epochs without improvement.",
                model_name,
                stage_name,
                patience,
            )
            break

    # Start Stage 2 (or final eval) from this stage's best weights.
    if stage_best_weights is not None:
        model.load_state_dict(stage_best_weights)

    return global_step_offset + epoch_idx, best_state


def train_single_model(
    model_name: str,
    cfg: dict[str, Any],
    weighted_loss: bool = False,
    stage1_epochs_override: int | None = None,
    stage2_epochs_override: int | None = None,
) -> dict[str, Any]:
    """Train, checkpoint, evaluate, and log one model to MLflow."""
    seed = int(cfg["seed"])
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_size = int(cfg["image_size"])
    batch_size = int(cfg["batch_size"])
    num_workers = int(cfg["num_workers"])
    manifest_path = Path(cfg["manifest_path"])
    summary_path = manifest_path.parent / "dataset_summary.json"

    train_cfg = cfg["training"]
    stage1_epochs = (
        stage1_epochs_override
        if stage1_epochs_override is not None
        else int(train_cfg["stage1_epochs"])
    )
    stage2_epochs = (
        stage2_epochs_override
        if stage2_epochs_override is not None
        else int(train_cfg["stage2_epochs"])
    )
    lr_head = float(train_cfg["lr_head"])
    lr_finetune = float(train_cfg["lr_finetune"])
    weight_decay = float(train_cfg["weight_decay"])
    patience = int(train_cfg["patience"])

    loaders = create_dataloaders(
        manifest_path=manifest_path,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    if weighted_loss:
        class_weights = load_class_weights(summary_path, device=device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()

    num_classes = len(REALWASTE_CLASSES)
    model = build_model(model_name, num_classes=num_classes, pretrained=True).to(device)
    output_dir = Path("artifacts") / "models" / model_name
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best_model.pt"

    mlruns_uri = Path("mlruns").resolve().as_uri()
    mlflow.set_tracking_uri(mlruns_uri)
    mlflow.set_experiment("realwaste-classification")

    run_name = f"{model_name}{'_weighted' if weighted_loss else ''}"
    best_state: dict[str, Any] = {
        "model_state_dict": copy.deepcopy(model.state_dict()),
        "val_macro_f1": -1.0,
        "val_loss": float("inf"),
        "val_accuracy": 0.0,
        "best_epoch": 0,
        "best_stage": "init",
    }

    with mlflow.start_run(run_name=run_name):
        all_params = count_parameters(model)
        mlflow.log_params(
            {
                "model_name": model_name,
                "seed": seed,
                "device": str(device),
                "image_size": image_size,
                "batch_size": batch_size,
                "num_workers": num_workers,
                "weighted_loss": weighted_loss,
                "stage1_epochs": stage1_epochs,
                "stage2_epochs": stage2_epochs,
                "lr_head": lr_head,
                "lr_finetune": lr_finetune,
                "weight_decay": weight_decay,
                "patience": patience,
                "total_params": all_params["total"],
            }
        )

        step = 0
        if model_name == "baseline_cnn":
            total_epochs = stage1_epochs + stage2_epochs
            set_backbone_trainable(model, model_name, trainable=True)
            step, best_state = train_stage(
                model=model,
                model_name=model_name,
                stage_name="end_to_end",
                loaders=loaders,
                criterion=criterion,
                device=device,
                epochs=total_epochs,
                lr=lr_head,
                weight_decay=weight_decay,
                patience=patience,
                backbone_trainable=True,
                global_step_offset=step,
                best_state=best_state,
            )
        else:
            # Stage 1: head only.
            set_backbone_trainable(model, model_name, trainable=False)
            stage1_params = count_parameters(model)
            mlflow.log_param("stage1_trainable_params", stage1_params["trainable"])
            step, best_state = train_stage(
                model=model,
                model_name=model_name,
                stage_name="stage1_head",
                loaders=loaders,
                criterion=criterion,
                device=device,
                epochs=stage1_epochs,
                lr=lr_head,
                weight_decay=weight_decay,
                patience=patience,
                backbone_trainable=False,
                global_step_offset=step,
                best_state=best_state,
            )

            # Stage 2: unfreeze backbone and fine-tune at a lower LR.
            set_backbone_trainable(model, model_name, trainable=True)
            stage2_params = count_parameters(model)
            mlflow.log_param("stage2_trainable_params", stage2_params["trainable"])
            step, best_state = train_stage(
                model=model,
                model_name=model_name,
                stage_name="stage2_finetune",
                loaders=loaders,
                criterion=criterion,
                device=device,
                epochs=stage2_epochs,
                lr=lr_finetune,
                weight_decay=weight_decay,
                patience=patience,
                backbone_trainable=True,
                global_step_offset=step,
                best_state=best_state,
            )

        # Save the overall best checkpoint across stages.
        model.load_state_dict(best_state["model_state_dict"])
        torch.save(
            {
                "model_name": model_name,
                "model_state_dict": best_state["model_state_dict"],
                "class_names": list(REALWASTE_CLASSES),
                "image_size": image_size,
                "weighted_loss": weighted_loss,
                "best_epoch": best_state["best_epoch"],
                "best_stage": best_state["best_stage"],
                "val_macro_f1": best_state["val_macro_f1"],
                "val_loss": best_state["val_loss"],
                "val_accuracy": best_state["val_accuracy"],
            },
            checkpoint_path,
        )

        # Run final eval on val and test with the best checkpoint.
        val_metrics = evaluate_and_save(
            model=model,
            loader=loaders["val"],
            class_names=REALWASTE_CLASSES,
            device=device,
            output_dir=output_dir,
            split_name="val",
            image_size=image_size,
            checkpoint_path=checkpoint_path,
            model_name=model_name,
        )
        test_metrics = evaluate_and_save(
            model=model,
            loader=loaders["test"],
            class_names=REALWASTE_CLASSES,
            device=device,
            output_dir=output_dir,
            split_name="test",
            image_size=image_size,
            checkpoint_path=checkpoint_path,
            model_name=model_name,
        )

        mlflow.log_metrics(
            {
                "best_val_accuracy": val_metrics["accuracy"],
                "best_val_macro_f1": val_metrics["macro_f1"],
                "best_val_loss": float(best_state["val_loss"]),
                "test_accuracy": test_metrics["accuracy"],
                "test_macro_precision": test_metrics["macro_precision"],
                "test_macro_recall": test_metrics["macro_recall"],
                "test_macro_f1": test_metrics["macro_f1"],
                "test_weighted_precision": test_metrics["weighted_precision"],
                "test_weighted_recall": test_metrics["weighted_recall"],
                "test_weighted_f1": test_metrics["weighted_f1"],
                "latency_bs1_ms_per_image": test_metrics["inference_latency"]["batch_1"]["ms_per_image"],
                "latency_bs32_ms_per_image": test_metrics["inference_latency"]["batch_32"]["ms_per_image"],
                "checkpoint_size_mb": test_metrics["checkpoint_size_mb"],
            }
        )
        for cls_name, cls_stats in test_metrics["per_class"].items():
            safe_cls = cls_name.lower().replace(" ", "_")
            mlflow.log_metric(f"test_f1_{safe_cls}", float(cls_stats["f1"]))

        mlflow.log_artifact(str(checkpoint_path))
        mlflow.log_artifact(str(output_dir / "metrics.json"))
        mlflow.log_artifact(str(output_dir / "confusion_matrix.png"))
        mlflow.log_artifact(str(output_dir / "val_metrics.json"))
        mlflow.log_artifact(str(output_dir / "val_confusion_matrix.png"))

        LOGGER.info(
            "Finished %s | Best Val F1=%.4f (ep %d, %s) | Test Acc=%.4f, Macro F1=%.4f | Size=%.2f MB | Latency(bs=1)=%.2f ms/img",
            model_name,
            val_metrics["macro_f1"],
            best_state["best_epoch"],
            best_state["best_stage"],
            test_metrics["accuracy"],
            test_metrics["macro_f1"],
            test_metrics["checkpoint_size_mb"],
            test_metrics["inference_latency"]["batch_1"]["ms_per_image"],
        )

    return test_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate RealWaste classification models with MLflow tracking."
    )
    parser.add_argument(
        "--model",
        choices=[*SUPPORTED_MODELS, "all"],
        default="all",
        help="Model architecture to train, or 'all' to run every model in config.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiment.yaml"),
        help="Path to experiment YAML configuration (default: configs/experiment.yaml).",
    )
    parser.add_argument(
        "--weighted-loss",
        action="store_true",
        help="Use inverse-frequency class weights from dataset_summary.json in CrossEntropyLoss.",
    )
    parser.add_argument(
        "--stage1-epochs",
        type=int,
        default=None,
        help="Optional override for Stage 1 epochs (useful for smoke tests).",
    )
    parser.add_argument(
        "--stage2-epochs",
        type=int,
        default=None,
        help="Optional override for Stage 2 epochs (useful for smoke tests).",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = parse_args()
    cfg = load_config(args.config)

    target_models = list(cfg["models"]) if args.model == "all" else [args.model]
    for model_name in target_models:
        train_single_model(
            model_name=model_name,
            cfg=cfg,
            weighted_loss=args.weighted_loss,
            stage1_epochs_override=args.stage1_epochs,
            stage2_epochs_override=args.stage2_epochs,
        )


if __name__ == "__main__":
    main()
