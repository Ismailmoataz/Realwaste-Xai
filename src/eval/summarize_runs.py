"""Compare trained models, run quick sanity checks, and log summary to MLflow."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import mlflow
import numpy as np
import pandas as pd
import torch

from src.data.prepare_splits import REALWASTE_CLASSES
from src.models.classifiers import SUPPORTED_MODELS, build_model, count_parameters

LOGGER = logging.getLogger(__name__)

MIN_MACRO_F1_THRESHOLDS: dict[str, float] = {
    "baseline_cnn": 0.55,
    "mobilenet_v3_large": 0.90,
    "efficientnet_b0": 0.90,
}


def run_summary_and_checks(models_dir: Path, image_size: int = 224) -> dict[str, Any]:
    """Aggregate metrics, verify checkpoints/predictions, and log comparison artifacts."""
    rows: list[dict[str, Any]] = []
    sanity_checks: list[dict[str, Any]] = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dummy_input = torch.randn(2, 3, image_size, image_size, device=device)

    for model_name in SUPPORTED_MODELS:
        model_dir = models_dir / model_name
        ckpt_path = model_dir / "best_model.pt"
        test_metrics_path = model_dir / "metrics.json"
        val_metrics_path = model_dir / "val_metrics.json"

        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint for {model_name}: {ckpt_path}")
        if not test_metrics_path.exists():
            raise FileNotFoundError(f"Missing test metrics for {model_name}: {test_metrics_path}")

        test_m = json.loads(test_metrics_path.read_text(encoding="utf-8"))
        val_m = (
            json.loads(val_metrics_path.read_text(encoding="utf-8"))
            if val_metrics_path.exists()
            else {}
        )

        # Load checkpoint and make sure a dummy forward pass produces finite (2, 9) logits.
        try:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        except Exception:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

        model = build_model(model_name, num_classes=len(REALWASTE_CLASSES), pretrained=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device).eval()
        param_stats = count_parameters(model)

        with torch.inference_mode():
            logits = model(dummy_input)
        finite_ok = bool(torch.isfinite(logits).all().item())
        shape_ok = tuple(logits.shape) == (2, len(REALWASTE_CLASSES))

        cm = np.asarray(test_m["confusion_matrix"], dtype=np.int64)
        cm_ok = cm.shape == (len(REALWASTE_CLASSES), len(REALWASTE_CLASSES)) and int(cm.sum()) == int(
            test_m["num_samples"]
        )
        min_f1 = MIN_MACRO_F1_THRESHOLDS[model_name]
        f1_ok = float(test_m["macro_f1"]) >= min_f1

        passed = bool(
            ckpt_path.stat().st_size > 0
            and int(test_m["num_samples"]) > 0
            and finite_ok
            and shape_ok
            and cm_ok
            and f1_ok
        )
        sanity_checks.append(
            {
                "model": model_name,
                "checkpoint_exists": True,
                "checkpoint_size_mb": float(test_m["checkpoint_size_mb"]),
                "forward_shape_ok": shape_ok,
                "forward_finite_ok": finite_ok,
                "confusion_matrix_ok": cm_ok,
                "test_macro_f1": float(test_m["macro_f1"]),
                "min_macro_f1_threshold": min_f1,
                "f1_threshold_ok": f1_ok,
                "passed": passed,
            }
        )

        rows.append(
            {
                "model": model_name,
                "total_params": param_stats["total"],
                "val_accuracy": val_m.get("accuracy"),
                "val_macro_f1": val_m.get("macro_f1"),
                "test_accuracy": test_m["accuracy"],
                "test_macro_precision": test_m["macro_precision"],
                "test_macro_recall": test_m["macro_recall"],
                "test_macro_f1": test_m["macro_f1"],
                "test_weighted_f1": test_m["weighted_f1"],
                "checkpoint_size_mb": test_m["checkpoint_size_mb"],
                "latency_bs1_ms": test_m["inference_latency"]["batch_1"]["ms_per_image"],
                "latency_bs32_ms": test_m["inference_latency"]["batch_32"]["ms_per_image"],
                "sanity_passed": passed,
            }
        )

    df = pd.DataFrame(rows)
    csv_path = models_dir / "model_comparison.csv"
    json_path = models_dir / "model_comparison.json"
    df.to_csv(csv_path, index=False)

    all_passed = all(item["passed"] for item in sanity_checks)
    summary_payload = {
        "all_sanity_checks_passed": all_passed,
        "models": rows,
        "sanity_checks": sanity_checks,
    }
    json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Log comparison table to MLflow.
    mlflow.set_tracking_uri(Path("mlruns").resolve().as_uri())
    mlflow.set_experiment("realwaste-classification")
    with mlflow.start_run(run_name="model_comparison_summary"):
        mlflow.log_param("evaluated_models", ",".join(SUPPORTED_MODELS))
        mlflow.log_metric("all_sanity_checks_passed", float(all_passed))
        best_row = max(rows, key=lambda r: r["test_macro_f1"])
        mlflow.log_param("best_model", best_row["model"])
        mlflow.log_metric("best_test_macro_f1", float(best_row["test_macro_f1"]))
        mlflow.log_metric("best_test_accuracy", float(best_row["test_accuracy"]))
        mlflow.log_artifact(str(csv_path))
        mlflow.log_artifact(str(json_path))

    print("\n" + "=" * 96)
    print("RealWaste Model Comparison Summary")
    print("=" * 96)
    print(df.to_string(index=False))
    print("=" * 96)
    print(f"All sanity checks passed: {all_passed}")
    print(f"Saved: {csv_path} and {json_path}\n")

    if not all_passed:
        raise RuntimeError(f"One or more model sanity checks failed: {sanity_checks}")

    return summary_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize trained RealWaste models and run checkpoint/metric sanity checks."
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("artifacts/models"),
        help="Directory containing per-model artifact folders (default: artifacts/models).",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Input spatial resolution for forward sanity checks (default: 224).",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = parse_args()
    run_summary_and_checks(models_dir=args.models_dir, image_size=args.image_size)


if __name__ == "__main__":
    main()
