"""Test the saved RealWaste models on test images with the background removed.

U2-Net finds the object, and everything else is replaced with a plain color.
The models are not retrained, so this only measures how much they depend on the background.

Usage: python -m src.eval.evaluate_background
Needs: pip install onnxruntime (the U2-Net file, about 176 MB, downloads on the first run)
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, recall_score

from src.data.dataset import IMAGENET_MEAN, IMAGENET_STD, build_transforms
from src.models.classifiers import SUPPORTED_MODELS, build_model

U2NET_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx"
# None keeps the original photo. Gray is the ImageNet mean color.
BACKGROUNDS = {"original": None, "white": (255, 255, 255), "gray": (124, 116, 104)}


def load_u2net(path: Path) -> ort.InferenceSession:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading U2-Net...")
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(U2NET_URL, partial)
        partial.replace(path)
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def object_mask(session: ort.InferenceSession, image: Image.Image) -> Image.Image:
    """Return a grayscale mask, white on the object and black on the background."""
    pixels = np.asarray(image.resize((320, 320), Image.LANCZOS), dtype=np.float32)
    pixels = pixels / max(float(pixels.max()), 1e-6)
    pixels = (pixels - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
    batch = pixels.transpose(2, 0, 1)[None].astype(np.float32)
    mask = session.run(None, {session.get_inputs()[0].name: batch})[0][0, 0]
    mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
    return Image.fromarray((mask * 255).astype(np.uint8)).resize(image.size, Image.LANCZOS)


def load_models(models_dir: Path) -> tuple[dict[str, torch.nn.Module], list[str], int]:
    models = {}
    for name in SUPPORTED_MODELS:
        checkpoint = torch.load(models_dir / name / "best_model.pt", map_location="cpu", weights_only=False)
        model = build_model(name, num_classes=len(checkpoint["class_names"]), pretrained=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        models[name] = model.eval()
    return models, list(checkpoint["class_names"]), checkpoint["image_size"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--splits", type=Path, default=Path("artifacts/splits/realwaste_splits.csv"))
    parser.add_argument("--models-dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/background_test"))
    parser.add_argument("--u2net", type=Path, default=Path.home() / ".u2net" / "u2net.onnx")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    splits = pd.read_csv(args.splits)
    test = splits[splits["split"] == "test"].reset_index(drop=True)
    files = test["filepath"].str.replace("\\", "/", regex=False).tolist()

    session = load_u2net(args.u2net)
    models, class_names, image_size = load_models(args.models_dir)
    transform = build_transforms("test", image_size)
    predictions = {(m, b): [] for m in models for b in BACKGROUNDS}

    for start in range(0, len(files), args.batch_size):
        batches = {b: [] for b in BACKGROUNDS}
        for file in files[start : start + args.batch_size]:
            with Image.open(file) as opened:
                image = opened.convert("RGB")
            mask = object_mask(session, image)
            for name, color in BACKGROUNDS.items():
                picture = image
                if color is not None:
                    picture = Image.composite(image, Image.new("RGB", image.size, color), mask)
                batches[name].append(transform(picture))
        with torch.no_grad():
            for background, tensors in batches.items():
                stacked = torch.stack(tensors)
                for name, model in models.items():
                    predictions[name, background] += model(stacked).argmax(1).tolist()
        print(f"{min(start + args.batch_size, len(files))}/{len(files)}", flush=True)

    labels = test["label"].map(class_names.index).to_numpy()
    results: dict[str, dict] = {}
    table = pd.DataFrame({"file": files, "label": test["label"]})
    for (name, background), predicted in predictions.items():
        recall = recall_score(labels, predicted, average=None, zero_division=0)
        results.setdefault(name, {})[background] = {
            "num_samples": len(labels),
            "accuracy": round(accuracy_score(labels, predicted), 6),
            "macro_f1": round(f1_score(labels, predicted, average="macro", zero_division=0), 6),
            "recall": {c: round(float(r), 4) for c, r in zip(class_names, recall)},
        }
        table[f"{name}_{background}"] = [class_names[i] for i in predicted]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    table.to_csv(args.output_dir / "predictions.csv", index=False)
    for name, by_background in results.items():
        print(name, {b: r["accuracy"] for b, r in by_background.items()})


if __name__ == "__main__":
    main()
