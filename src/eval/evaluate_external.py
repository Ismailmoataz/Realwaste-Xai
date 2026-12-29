"""Test the saved RealWaste models on a second dataset, without any retraining.

Dataset: Garbage Classification (12 classes), Mostafa Mohamed, Kaggle.
Only classes with a clear RealWaste match are scored. The models still choose
between all 9 RealWaste classes, exactly as they do on the RealWaste test set.

Usage: python -m src.eval.evaluate_external
Predictions are saved in chunks, so an interrupted run continues where it stopped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset

from src.data.dataset import RealWasteDataset, build_transforms
from src.eval.metrics import collect_predictions, plot_confusion_matrix
from src.models.classifiers import SUPPORTED_MODELS, build_model

# Main test: the five materials both datasets share.
MAIN_MAP: dict[str, str] = {
    "cardboard": "Cardboard",
    "brown-glass": "Glass",
    "green-glass": "Glass",
    "white-glass": "Glass",
    "metal": "Metal",
    "paper": "Paper",
    "plastic": "Plastic",
}
# Looser matches, reported separately as recall only.
EXTRA_MAP: dict[str, str] = {
    "biological": "Food Organics",
    "clothes": "Textile Trash",
}


class ImageList(Dataset):
    """Images with labels, using the same preprocessing as the RealWaste test split."""

    def __init__(self, paths: list[Path], labels: list[int], image_size: int) -> None:
        self.paths = paths
        self.labels = labels
        self.transform = build_transforms("test", image_size)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as img:
            return self.transform(img.convert("RGB")), self.labels[idx]


def build_manifest(data_dir: Path, realwaste_manifest: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """List mapped images; drop RealWaste overlaps, conflicting labels and exact duplicates."""
    rows = []
    for source, target in {**MAIN_MAP, **EXTRA_MAP}.items():
        for path in sorted((data_dir / source).glob("*.jpg")):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append((f"{source}/{path.name}", source, target, source in MAIN_MAP, digest))
    df = pd.DataFrame(rows, columns=["file", "source_class", "label", "main", "sha256"])

    summary = {"images_found": len(df)}
    overlap = df["sha256"].isin(set(pd.read_csv(realwaste_manifest)["sha256"]))
    summary["removed_realwaste_overlap"] = int(overlap.sum())
    df = df[~overlap]

    conflict = df.groupby("sha256")["label"].transform("nunique") > 1
    summary["removed_conflicting_labels"] = int(conflict.sum())
    df = df[~conflict]

    duplicate = df["sha256"].duplicated()
    summary["removed_exact_duplicates"] = int(duplicate.sum())
    df = df[~duplicate].reset_index(drop=True)
    summary["images_used_main"] = int(df["main"].sum())
    summary["images_used_extra"] = int((~df["main"]).sum())
    return df, summary


def predict(
    model: torch.nn.Module,
    df: pd.DataFrame,
    data_dir: Path,
    class_names: list[str],
    image_size: int,
    device: torch.device,
    out_csv: Path,
    chunk: int = 512,
) -> pd.DataFrame:
    """Predict every image, appending to out_csv after each chunk."""
    done = len(pd.read_csv(out_csv)) if out_csv.exists() else 0
    for start in range(done, len(df), chunk):
        part = df.iloc[start : start + chunk]
        dataset = ImageList(
            [data_dir / f for f in part["file"]],
            [class_names.index(label) for label in part["label"]],
            image_size,
        )
        _, preds, probs = collect_predictions(model, DataLoader(dataset, batch_size=32), device)
        out = part[["file", "source_class", "label", "main"]].copy()
        out["prediction"] = [class_names[p] for p in preds]
        out["confidence"] = probs.max(axis=1).round(6)
        out.to_csv(out_csv, mode="a", header=start == 0, index=False)
        print(f"{out_csv.stem}: {start + len(part)}/{len(df)}", flush=True)
    return pd.read_csv(out_csv)


def score(y_true: pd.Series, y_pred: pd.Series, class_names: list[str], shared: list[str]) -> dict:
    """Metrics over the shared classes. Predictions outside them count as errors."""
    p, r, f1, n = precision_recall_fscore_support(
        y_true, y_pred, labels=shared, average=None, zero_division=0
    )
    return {
        "num_samples": len(y_true),
        "accuracy": round(float((y_true == y_pred).mean()), 6),
        "macro_precision": round(float(p.mean()), 6),
        "macro_recall": round(float(r.mean()), 6),
        "macro_f1": round(float(f1.mean()), 6),
        "predicted_outside_shared_classes": round(float((~y_pred.isin(shared)).mean()), 6),
        "per_class": {
            name: {
                "precision": round(float(p[i]), 6),
                "recall": round(float(r[i]), 6),
                "f1": round(float(f1[i]), 6),
                "support": int(n[i]),
            }
            for i, name in enumerate(shared)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=class_names).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="Extra Data/garbage_classification")
    parser.add_argument("--manifest", default="artifacts/splits/realwaste_splits.csv")
    parser.add_argument("--models-dir", default="artifacts/models")
    parser.add_argument("--output-dir", default="artifacts/external_test")
    args = parser.parse_args()

    data_dir, out_dir = Path(args.data_dir), Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shared = sorted(set(MAIN_MAP.values()))

    manifest_csv, summary_json = out_dir / "manifest.csv", out_dir / "dataset_summary.json"
    if not (manifest_csv.exists() and summary_json.exists()):
        df, summary = build_manifest(data_dir, Path(args.manifest))
        df.to_csv(manifest_csv, index=False)
        summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    df = pd.read_csv(manifest_csv)

    results, table = {}, []
    for name in SUPPORTED_MODELS:
        ckpt = torch.load(
            Path(args.models_dir) / name / "best_model.pt", map_location=device, weights_only=True
        )
        classes, image_size = list(ckpt["class_names"]), int(ckpt["image_size"])
        model = build_model(name, num_classes=len(classes), pretrained=False).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        preds = predict(
            model, df, data_dir, classes, image_size, device, out_dir / f"predictions_{name}.csv"
        )
        main_rows, extra_rows = preds[preds["main"]], preds[~preds["main"]]
        external = score(main_rows["label"], main_rows["prediction"], classes, shared)

        # Same five classes on the RealWaste test split, so the comparison is fair.
        rw = RealWasteDataset(args.manifest, "test", image_size=image_size, root_dir=".")
        y, p, _ = collect_predictions(model, DataLoader(rw, batch_size=32), device)
        y, p = pd.Series([classes[i] for i in y]), pd.Series([classes[i] for i in p])
        keep = y.isin(shared)
        realwaste = score(y[keep], p[keep], classes, shared)

        results[name] = {
            "realwaste_test_same_5_classes": realwaste,
            "external": external,
            "external_extra_recall": {
                label: {
                    "recall": round(float((g["prediction"] == label).mean()), 6),
                    "support": len(g),
                }
                for label, g in extra_rows.groupby("label")
            },
        }
        table.append(
            {
                "model": name,
                "realwaste_accuracy": realwaste["accuracy"],
                "external_accuracy": external["accuracy"],
                "realwaste_macro_f1": realwaste["macro_f1"],
                "external_macro_f1": external["macro_f1"],
            }
        )
        plot_confusion_matrix(
            np.array(external["confusion_matrix"]),
            classes,
            out_dir / f"confusion_matrix_{name}.png",
            title=f"{name} on external data - Acc {external['accuracy']:.3f}, "
            f"Macro F1 {external['macro_f1']:.3f} (5 shared classes)",
        )

    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    summary_table = pd.DataFrame(table)
    summary_table.to_csv(out_dir / "comparison.csv", index=False)
    print(summary_table.to_string(index=False))


if __name__ == "__main__":
    main()
