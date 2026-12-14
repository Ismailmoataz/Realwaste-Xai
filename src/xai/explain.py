"""Grad-CAM and LIME explanations for trained RealWaste models."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import torch
import yaml
from lime import lime_image
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from skimage.segmentation import mark_boundaries
from torch import nn
from torchvision import transforms

from src.data.dataset import IMAGENET_MEAN, IMAGENET_STD, create_dataloaders
from src.data.prepare_splits import REALWASTE_CLASSES
from src.eval.metrics import collect_predictions
from src.models.classifiers import SUPPORTED_MODELS, build_model

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOGGER = logging.getLogger(__name__)


def load_config(config_path: Path) -> dict[str, Any]:
    """Load experiment YAML config."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_trained_model(
    model_name: str,
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild model and load weights from a checkpoint."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    try:
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    except Exception:
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

    class_names = checkpoint.get("class_names", list(REALWASTE_CLASSES))
    model = build_model(model_name, num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, checkpoint


def get_gradcam_target_layer(model: nn.Module, model_name: str) -> nn.Module:
    """Target spatial layer for Grad-CAM."""
    if model_name == "baseline_cnn":
        # ReLU before the last MaxPool2d gives a sharper 28x28 map.
        return model.features[-1][2]
    if model_name in ("mobilenet_v3_large", "efficientnet_b0"):
        return model.features[-1]
    raise ValueError(f"Unsupported model '{model_name}'. Expected one of {SUPPORTED_MODELS}.")


def _build_eval_transform(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def compute_gradcam_overlay(
    model: nn.Module,
    model_name: str,
    pil_image: Image.Image,
    device: torch.device,
    image_size: int = 224,
    target_class: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """Run prediction and return (resized_rgb, gradcam_overlay, pred_idx, probs)."""
    rgb_pil = pil_image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
    rgb_uint8 = np.asarray(rgb_pil, dtype=np.uint8)
    rgb_float = rgb_uint8.astype(np.float32) / 255.0

    input_tensor = _build_eval_transform(image_size)(rgb_pil).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    pred_idx = int(np.argmax(probs))
    explain_idx = pred_idx if target_class is None else int(target_class)
    target_layer = get_gradcam_target_layer(model, model_name)

    with GradCAM(model=model, target_layers=[target_layer]) as cam:
        grayscale_cam = cam(
            input_tensor=input_tensor,
            targets=[ClassifierOutputTarget(explain_idx)],
        )[0]

    overlay_uint8 = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)
    return rgb_uint8, overlay_uint8, pred_idx, probs


def compute_lime_explanation(
    model: nn.Module,
    pil_image: Image.Image,
    device: torch.device,
    image_size: int = 224,
    target_class: int | None = None,
    num_samples: int = 300,
    num_features: int = 6,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Run LIME superpixel attribution and return (overlay_rgb, positive_mask)."""
    rgb_pil = pil_image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
    img_uint8 = np.asarray(rgb_pil, dtype=np.uint8)

    mean_arr = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 1, 3)
    std_arr = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 1, 3)

    @torch.inference_mode()
    def batch_predict(images_np: np.ndarray) -> np.ndarray:
        arr = images_np.astype(np.float32) / 255.0
        arr = (arr - mean_arr) / std_arr
        tensor = torch.from_numpy(arr.transpose(0, 3, 1, 2)).to(device)
        outputs: list[np.ndarray] = []
        for start in range(0, tensor.size(0), 64):
            logits = model(tensor[start : start + 64])
            outputs.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.concatenate(outputs, axis=0)

    probs = batch_predict(img_uint8[None, ...])[0]
    explain_idx = int(np.argmax(probs)) if target_class is None else int(target_class)

    explainer = lime_image.LimeImageExplainer(random_state=seed)
    explanation = explainer.explain_instance(
        img_uint8,
        classifier_fn=batch_predict,
        labels=(explain_idx,),
        top_labels=None,
        hide_color=0,
        num_samples=num_samples,
        random_seed=seed,
    )
    temp, mask = explanation.get_image_and_mask(
        explain_idx,
        positive_only=True,
        num_features=num_features,
        hide_rest=False,
    )
    bounded = mark_boundaries(temp.astype(np.float32) / 255.0, mask, color=(0.1, 0.95, 0.2))
    lime_uint8 = np.clip(bounded * 255.0, 0, 255).astype(np.uint8)
    return lime_uint8, mask


def _find_test_near_duplicates(
    test_df: pd.DataFrame,
    summary: dict[str, Any],
) -> dict[str, str]:
    """Find test images belonging to cross-class or same-pHash duplicate clusters."""
    notes: dict[str, str] = {}
    test_paths = set(test_df["filepath"].tolist())

    for group in summary.get("duplicate_report", {}).get("cross_class_duplicate_groups", []):
        labels = "/".join(group.get("labels", []))
        for fp in group.get("filepaths", []):
            if fp in test_paths:
                notes[fp] = f"Cross-class near-duplicate cluster ({labels})"

    # Also catch same-pHash pairs inside the test split.
    for phash_val, grp in test_df.groupby("phash"):
        if len(grp) > 1:
            for fp in grp["filepath"].tolist():
                notes.setdefault(fp, f"Near-duplicate pHash cluster ({phash_val})")

    return notes


def select_curated_samples(
    test_df: pd.DataFrame,
    preds_by_model: dict[str, dict[str, np.ndarray]],
    summary: dict[str, Any],
    max_samples: int = 12,
) -> list[dict[str, Any]]:
    """Pick test images: near-duplicates, key misclassifications, and high-conf correct."""
    n_test = len(test_df)
    ref_model = "efficientnet_b0"
    ref_preds = preds_by_model[ref_model]["y_pred"]
    ref_probs = preds_by_model[ref_model]["y_prob"]
    ref_true = preds_by_model[ref_model]["y_true"]
    ref_conf = ref_probs[np.arange(n_test), ref_preds]

    selected_indices: list[int] = []
    reasons: dict[int, tuple[str, str]] = {}

    def add_idx(idx: int, category: str, reason: str) -> bool:
        if idx in reasons or len(selected_indices) >= max_samples:
            return False
        selected_indices.append(idx)
        reasons[idx] = (category, reason)
        return True

    # 1. Near-duplicates in test (up to 2).
    dup_notes = _find_test_near_duplicates(test_df, summary)
    dup_target = min(2, max_samples)
    dup_added = 0
    for idx, fp in enumerate(test_df["filepath"].tolist()):
        if fp in dup_notes:
            if add_idx(idx, "near_duplicate", dup_notes[fp]):
                dup_added += 1
            if dup_added >= dup_target:
                break

    # 2. Errors, prioritizing Metal<->Plastic and Misc Trash.
    mis_target = min(5, max_samples - len(selected_indices))
    metal_idx = REALWASTE_CLASSES.index("Metal")
    plastic_idx = REALWASTE_CLASSES.index("Plastic")
    misc_idx = REALWASTE_CLASSES.index("Miscellaneous Trash")

    misclassified_candidates: list[tuple[int, float, int, str, str]] = []
    for idx in range(n_test):
        true_c = int(ref_true[idx])
        pred_c = int(ref_preds[idx])
        if pred_c != true_c:
            priority = 2
            if {true_c, pred_c} == {metal_idx, plastic_idx}:
                priority = 0
                desc = f"Misclassified Metal/Plastic ({REALWASTE_CLASSES[true_c]} -> {REALWASTE_CLASSES[pred_c]})"
            elif true_c == misc_idx or pred_c == misc_idx:
                priority = 1
                desc = f"Misclassified Misc Trash ({REALWASTE_CLASSES[true_c]} -> {REALWASTE_CLASSES[pred_c]})"
            else:
                desc = f"Misclassified ({REALWASTE_CLASSES[true_c]} -> {REALWASTE_CLASSES[pred_c]})"
            misclassified_candidates.append((priority, -float(ref_conf[idx]), idx, "misclassified", desc))

    # Fall back to MobileNetV3 errors if EfficientNet had few.
    mob_preds = preds_by_model["mobilenet_v3_large"]["y_pred"]
    mob_probs = preds_by_model["mobilenet_v3_large"]["y_prob"]
    for idx in range(n_test):
        true_c = int(ref_true[idx])
        mpred_c = int(mob_preds[idx])
        if mpred_c != true_c and ({true_c, mpred_c} == {metal_idx, plastic_idx} or true_c == misc_idx):
            desc = f"MobileNetV3 error ({REALWASTE_CLASSES[true_c]} -> {REALWASTE_CLASSES[mpred_c]})"
            misclassified_candidates.append((3, -float(mob_probs[idx, mpred_c]), idx, "misclassified", desc))

    misclassified_candidates.sort()
    mis_added = 0
    for _, _, idx, cat, desc in misclassified_candidates:
        if add_idx(idx, cat, desc):
            mis_added += 1
        if mis_added >= mis_target:
            break

    # 3. Fill remaining slots with high-confidence correct samples across classes.
    correct_by_class: list[tuple[float, int, int]] = []
    for idx in range(n_test):
        true_c = int(ref_true[idx])
        pred_c = int(ref_preds[idx])
        if pred_c == true_c:
            correct_by_class.append((-float(ref_conf[idx]), true_c, idx))
    correct_by_class.sort()

    seen_classes: set[int] = set()
    for _, cls_idx, idx in correct_by_class:
        if cls_idx in seen_classes:
            continue
        if add_idx(
            idx,
            "high_conf_correct",
            f"High-confidence correct ({REALWASTE_CLASSES[cls_idx]}, conf={ref_conf[idx]:.3f})",
        ):
            seen_classes.add(cls_idx)
        if len(selected_indices) >= max_samples:
            break

    # Top up if max_samples exceeds class count.
    for _, cls_idx, idx in correct_by_class:
        if len(selected_indices) >= max_samples:
            break
        add_idx(
            idx,
            "high_conf_correct",
            f"High-confidence correct ({REALWASTE_CLASSES[cls_idx]}, conf={ref_conf[idx]:.3f})",
        )

    curated: list[dict[str, Any]] = []
    for rank, idx in enumerate(selected_indices, start=1):
        row = test_df.iloc[idx]
        cat, reason = reasons[idx]
        curated.append(
            {
                "sample_id": f"sample_{rank:02d}",
                "test_index": int(idx),
                "filepath": str(row["filepath"]),
                "true_label": str(row["label"]),
                "class_idx": int(row["class_idx"]),
                "category": cat,
                "selection_reason": reason,
            }
        )
    return curated


def save_sample_comparison_grid(
    sample_info: dict[str, Any],
    model_visuals: dict[str, dict[str, Any]],
    output_path: Path,
) -> None:
    """Save a 3x3 grid (models x [Original, Grad-CAM, LIME]) for one test image."""
    model_names = list(SUPPORTED_MODELS)
    fig, axes = plt.subplots(len(model_names), 3, figsize=(12.5, 4.0 * len(model_names)))

    true_label = sample_info["true_label"]
    for row_idx, model_name in enumerate(model_names):
        vis = model_visuals[model_name]
        pred_label = vis["predicted_label"]
        conf = vis["confidence"]
        status = "OK" if pred_label == true_label else "ERR"

        ax_orig, ax_cam, ax_lime = axes[row_idx]
        ax_orig.imshow(vis["original"])
        ax_orig.set_title(f"{model_name}\nTrue: {true_label}", fontsize=10)

        ax_cam.imshow(vis["gradcam"])
        ax_cam.set_title(f"Grad-CAM [{status}]\nPred: {pred_label} ({conf:.1%})", fontsize=10)

        ax_lime.imshow(vis["lime"])
        ax_lime.set_title(f"LIME Top Superpixels\nPred: {pred_label} ({conf:.1%})", fontsize=10)

        for ax in (ax_orig, ax_cam, ax_lime):
            ax.axis("off")

    fig.suptitle(
        f"{sample_info['sample_id']} | {Path(sample_info['filepath']).name} | {sample_info['selection_reason']}",
        fontsize=11,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_overview_grid(
    overview_items: list[tuple[dict[str, Any], dict[str, Any]]],
    output_path: Path,
    model_name: str = "efficientnet_b0",
) -> None:
    """Save a compact Grad-CAM vs. LIME overview grid for the best model."""
    if not overview_items:
        return
    n_rows = len(overview_items)
    fig, axes = plt.subplots(n_rows, 3, figsize=(12.0, 3.6 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, (sample_info, vis) in enumerate(overview_items):
        true_label = sample_info["true_label"]
        pred_label = vis["predicted_label"]
        conf = vis["confidence"]

        ax_orig, ax_cam, ax_lime = axes[row_idx]
        ax_orig.imshow(vis["original"])
        ax_orig.set_title(f"True: {true_label} ({sample_info['category']})", fontsize=9.5)

        ax_cam.imshow(vis["gradcam"])
        ax_cam.set_title(f"Grad-CAM: {pred_label} ({conf:.1%})", fontsize=9.5)

        ax_lime.imshow(vis["lime"])
        ax_lime.set_title(f"LIME: {pred_label} ({conf:.1%})", fontsize=9.5)

        for ax in (ax_orig, ax_cam, ax_lime):
            ax.axis("off")

    fig.suptitle(f"XAI Overview ({model_name}): Original vs. Grad-CAM vs. LIME", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=(0, 0, 1, 0.98))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def run_xai(
    config_path: Path,
    output_dir: Path,
    max_samples: int = 12,
    lime_samples: int = 300,
) -> dict[str, Any]:
    """Generate Grad-CAM + LIME grids and xai_samples.json across all 3 models."""
    cfg = load_config(config_path)
    seed = int(cfg["seed"])
    image_size = int(cfg["image_size"])
    manifest_path = Path(cfg["manifest_path"])
    summary_path = manifest_path.parent / "dataset_summary.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(manifest_path)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    loaders = create_dataloaders(
        manifest_path=manifest_path,
        image_size=image_size,
        batch_size=int(cfg["batch_size"]),
        num_workers=int(cfg["num_workers"]),
    )
    test_loader = loaders["test"]

    models_map: dict[str, nn.Module] = {}
    preds_by_model: dict[str, dict[str, np.ndarray]] = {}
    for model_name in SUPPORTED_MODELS:
        ckpt_path = Path("artifacts") / "models" / model_name / "best_model.pt"
        model, _ = load_trained_model(model_name, ckpt_path, device)
        models_map[model_name] = model
        y_true, y_pred, y_prob = collect_predictions(model, test_loader, device)
        preds_by_model[model_name] = {"y_true": y_true, "y_pred": y_pred, "y_prob": y_prob}

    curated_samples = select_curated_samples(
        test_df=test_df,
        preds_by_model=preds_by_model,
        summary=summary,
        max_samples=max_samples,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    logged_samples: list[dict[str, Any]] = []
    overview_items: list[tuple[dict[str, Any], dict[str, Any]]] = []

    for sample_info in curated_samples:
        img_path = Path(sample_info["filepath"])
        with Image.open(img_path) as raw_img:
            pil_img = raw_img.convert("RGB")

        model_visuals: dict[str, dict[str, Any]] = {}
        model_records: dict[str, dict[str, Any]] = {}

        for model_name in SUPPORTED_MODELS:
            model = models_map[model_name]
            orig_uint8, cam_uint8, pred_idx, probs = compute_gradcam_overlay(
                model=model,
                model_name=model_name,
                pil_image=pil_img,
                device=device,
                image_size=image_size,
            )
            lime_uint8, _ = compute_lime_explanation(
                model=model,
                pil_image=pil_img,
                device=device,
                image_size=image_size,
                target_class=pred_idx,
                num_samples=lime_samples,
                seed=seed,
            )

            top3_idx = np.argsort(probs)[::-1][:3]
            top3 = [
                {"label": REALWASTE_CLASSES[int(i)], "probability": round(float(probs[int(i)]), 6)}
                for i in top3_idx
            ]
            pred_label = REALWASTE_CLASSES[pred_idx]
            conf = float(probs[pred_idx])

            model_visuals[model_name] = {
                "original": orig_uint8,
                "gradcam": cam_uint8,
                "lime": lime_uint8,
                "predicted_label": pred_label,
                "confidence": conf,
            }
            model_records[model_name] = {
                "predicted_label": pred_label,
                "confidence": round(conf, 6),
                "correct": bool(pred_label == sample_info["true_label"]),
                "top3": top3,
            }

        safe_cls = sample_info["true_label"].lower().replace(" ", "_")
        grid_name = f"{sample_info['sample_id']}_{sample_info['category']}_{safe_cls}.png"
        grid_path = output_dir / grid_name
        save_sample_comparison_grid(sample_info, model_visuals, grid_path)

        if len(overview_items) < 6:
            overview_items.append((sample_info, model_visuals["efficientnet_b0"]))

        logged_samples.append(
            {
                **sample_info,
                "grid_path": grid_path.as_posix(),
                "models": model_records,
            }
        )
        LOGGER.info(
            "Generated XAI grid %s (%s | True=%s | EfficientNet=%s %.1f%%)",
            grid_name,
            sample_info["category"],
            sample_info["true_label"],
            model_records["efficientnet_b0"]["predicted_label"],
            model_records["efficientnet_b0"]["confidence"] * 100.0,
        )

    overview_path = output_dir / "xai_overview_grid.png"
    save_overview_grid(overview_items, overview_path, model_name="efficientnet_b0")

    payload = {
        "device": str(device),
        "num_samples": len(logged_samples),
        "lime_num_samples": lime_samples,
        "overview_grid": overview_path.as_posix(),
        "samples": logged_samples,
    }
    json_path = output_dir / "xai_samples.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    LOGGER.info("Saved XAI log to %s", json_path)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Grad-CAM and LIME visual explanations for RealWaste test samples."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiment.yaml"),
        help="Path to experiment YAML configuration.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/xai"),
        help="Directory to write XAI comparison grids and JSON log.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=12,
        help="Maximum number of curated test images to explain (default: 12).",
    )
    parser.add_argument(
        "--lime-samples",
        type=int,
        default=300,
        help="Number of LIME perturbation samples per explanation (default: 300).",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = parse_args()
    run_xai(
        config_path=args.config,
        output_dir=args.output_dir,
        max_samples=args.max_samples,
        lime_samples=args.lime_samples,
    )


if __name__ == "__main__":
    main()
