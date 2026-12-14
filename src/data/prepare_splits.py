"""Build stratified, duplicate-safe train/val/test splits for RealWaste."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageOps, UnidentifiedImageError
from tqdm import tqdm

LOGGER = logging.getLogger(__name__)

REALWASTE_CLASSES: tuple[str, ...] = (
    "Cardboard",
    "Food Organics",
    "Glass",
    "Metal",
    "Miscellaneous Trash",
    "Paper",
    "Plastic",
    "Textile Trash",
    "Vegetation",
)
CLASS_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(REALWASTE_CLASSES)}
SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")

# 8-bit popcount table so Hamming distance works on both NumPy 1.x and 2.x.
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


class DisjointSet:
    """Union-find for grouping exact and near-duplicate images."""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def load_config(config_path: Path) -> dict[str, Any]:
    """Load experiment YAML config."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_sha256(path: Path, chunk_size: int = 65536) -> str:
    """SHA-256 hex digest for a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_and_hash_images(
    data_dir: Path,
    project_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Scan the 9 class folders, verify images open cleanly, and compute SHA-256 + pHash."""
    try:
        import imagehash
    except ImportError as exc:
        raise ImportError(
            "imagehash is required for perceptual hashing. Install requirements.txt first."
        ) from exc

    records: list[dict[str, Any]] = []
    corrupt_files: list[dict[str, str]] = []

    missing_classes = [cls for cls in REALWASTE_CLASSES if not (data_dir / cls).is_dir()]
    if missing_classes:
        raise FileNotFoundError(
            f"Missing expected RealWaste class directories under {data_dir}: {missing_classes}"
        )

    candidates: list[tuple[str, int, Path]] = []
    for class_name in REALWASTE_CLASSES:
        class_dir = data_dir / class_name
        class_idx = CLASS_TO_IDX[class_name]
        files = sorted(
            p for p in class_dir.iterdir() if p.is_file() and not p.name.startswith(".")
        )
        for path in files:
            candidates.append((class_name, class_idx, path))

    for class_name, class_idx, path in tqdm(
        candidates, desc="Verifying & hashing images", unit="img"
    ):
        try:
            rel_path = path.resolve().relative_to(project_root.resolve()).as_posix()
        except ValueError:
            rel_path = path.as_posix()

        try:
            # verify() invalidates the Image object on exit, so reopen before hashing.
            with Image.open(path) as img:
                img.verify()

            with Image.open(path) as img:
                rgb_img = ImageOps.exif_transpose(img).convert("RGB")
                phash_hex = str(imagehash.phash(rgb_img))

            sha256_hex = compute_sha256(path)
        except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
            LOGGER.warning("Corrupt or unreadable image skipped (%s): %s", rel_path, exc)
            corrupt_files.append(
                {"filepath": rel_path, "label": class_name, "error": str(exc)}
            )
            continue

        records.append(
            {
                "filepath": rel_path,
                "label": class_name,
                "class_idx": class_idx,
                "sha256": sha256_hex,
                "phash": phash_hex,
            }
        )

    return records, corrupt_files


def _hamming_distances_u64(anchor: np.uint64, targets: np.ndarray) -> np.ndarray:
    """Bitwise Hamming distance from one uint64 hash to an array of hashes."""
    xor_bytes = np.bitwise_xor(anchor, targets).view(np.uint8).reshape(-1, 8)
    return _POPCOUNT_LUT[xor_bytes].sum(axis=1)


def group_duplicates(
    records: list[dict[str, Any]],
    phash_threshold: int = 4,
) -> tuple[list[list[int]], dict[str, Any]]:
    """Cluster exact (SHA-256) and near-duplicate (pHash) images so they stay together."""
    n = len(records)
    dsu = DisjointSet(n)

    sha_buckets: dict[str, list[int]] = defaultdict(list)
    phash_buckets: dict[int, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        sha_buckets[rec["sha256"]].append(idx)
        phash_buckets[int(rec["phash"], 16)].append(idx)

    # Exact file duplicates first.
    exact_dup_groups = 0
    exact_dup_extra = 0
    for indices in sha_buckets.values():
        if len(indices) > 1:
            exact_dup_groups += 1
            exact_dup_extra += len(indices) - 1
            for other in indices[1:]:
                dsu.union(indices[0], other)

    # Exact pHash matches, then anything within phash_threshold bits.
    unique_hashes = np.array(list(phash_buckets.keys()), dtype=np.uint64)
    for h_val, indices in phash_buckets.items():
        if len(indices) > 1:
            for other in indices[1:]:
                dsu.union(indices[0], other)

    if phash_threshold >= 0 and len(unique_hashes) > 1:
        rep_indices = [phash_buckets[int(h)][0] for h in unique_hashes]
        for i in range(len(unique_hashes) - 1):
            dists = _hamming_distances_u64(unique_hashes[i], unique_hashes[i + 1 :])
            matches = np.flatnonzero(dists <= phash_threshold)
            for offset in matches:
                j = i + 1 + int(offset)
                dsu.union(rep_indices[i], rep_indices[j])

    groups_map: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        groups_map[dsu.find(idx)].append(idx)

    groups = [sorted(members) for members in groups_map.values()]
    groups.sort(key=lambda g: g[0])

    dup_groups = [g for g in groups if len(g) > 1]
    cross_class_groups: list[dict[str, Any]] = []
    for g in dup_groups:
        labels = sorted({records[i]["label"] for i in g})
        if len(labels) > 1:
            cross_class_groups.append(
                {"labels": labels, "filepaths": [records[i]["filepath"] for i in g]}
            )

    duplicate_report = {
        "phash_threshold": phash_threshold,
        "total_groups": len(groups),
        "exact_duplicate_groups": exact_dup_groups,
        "exact_duplicate_extra_images": exact_dup_extra,
        "duplicate_or_near_duplicate_groups": len(dup_groups),
        "duplicate_or_near_duplicate_extra_images": sum(len(g) - 1 for g in dup_groups),
        "cross_class_duplicate_groups_count": len(cross_class_groups),
        "cross_class_duplicate_groups": cross_class_groups,
    }
    return groups, duplicate_report


def stratified_group_split(
    records: list[dict[str, Any]],
    groups: list[list[int]],
    split_ratios: dict[str, float],
    seed: int = 42,
) -> list[str]:
    """Split duplicate groups into train/val/test while keeping class proportions balanced."""
    ratio_sum = sum(split_ratios[s] for s in SPLIT_NAMES)
    if not np.isclose(ratio_sum, 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratio_sum:.6f}")

    num_classes = len(REALWASTE_CLASSES)
    total_per_class = Counter(rec["class_idx"] for rec in records)
    total_samples = len(records)

    # Stratify each group by its majority class (tie-break by lowest class_idx).
    group_infos: list[tuple[int, int, list[int]]] = []
    for members in groups:
        class_counts = Counter(records[i]["class_idx"] for i in members)
        majority_cls = min(class_counts.keys(), key=lambda c: (-class_counts[c], c))
        group_infos.append((majority_cls, len(members), members))

    # Place larger clusters before singletons so singletons fine-tune exact split ratios.
    rng = random.Random(seed)
    by_class: dict[int, list[tuple[int, list[int]]]] = defaultdict(list)
    for cls_idx, size, members in group_infos:
        by_class[cls_idx].append((size, members))

    ordered_groups: list[tuple[int, list[int]]] = []
    class_order = sorted(by_class.keys(), key=lambda c: (total_per_class[c], c))
    for cls_idx in class_order:
        cls_groups = by_class[cls_idx]
        rng.shuffle(cls_groups)
        cls_groups.sort(key=lambda item: -item[0])
        for _, members in cls_groups:
            ordered_groups.append((cls_idx, members))

    assigned_per_split_class: dict[str, list[int]] = {
        s: [0] * num_classes for s in SPLIT_NAMES
    }
    assigned_total: dict[str, int] = {s: 0 for s in SPLIT_NAMES}
    assignments = [""] * len(records)

    for cls_idx, members in ordered_groups:
        cls_total = max(total_per_class[cls_idx], 1)
        best_split = max(
            SPLIT_NAMES,
            key=lambda s: (
                (split_ratios[s] * cls_total - assigned_per_split_class[s][cls_idx])
                / max(split_ratios[s] * cls_total, 1e-9),
                (split_ratios[s] * total_samples - assigned_total[s])
                / max(split_ratios[s] * total_samples, 1e-9),
                -SPLIT_NAMES.index(s),
            ),
        )
        for idx in members:
            assignments[idx] = best_split
            c = records[idx]["class_idx"]
            assigned_per_split_class[best_split][c] += 1
            assigned_total[best_split] += 1

    return assignments


def compute_class_weights(df: pd.DataFrame) -> tuple[dict[str, float], list[float]]:
    """Inverse-frequency class weights from the train split."""
    train_df = df[df["split"] == "train"]
    total_train = len(train_df)
    num_classes = len(REALWASTE_CLASSES)
    counts = train_df["class_idx"].value_counts().to_dict()

    weights_by_name: dict[str, float] = {}
    weights_list: list[float] = []
    for idx, name in enumerate(REALWASTE_CLASSES):
        cnt = counts.get(idx, 0)
        if cnt == 0:
            LOGGER.warning("Class '%s' has 0 samples in train split; setting weight to 0.0", name)
            w = 0.0
        else:
            w = float(total_train / (num_classes * cnt))
        weights_by_name[name] = round(w, 6)
        weights_list.append(round(w, 6))

    return weights_by_name, weights_list


def build_summary(
    df: pd.DataFrame,
    duplicate_report: dict[str, Any],
    corrupt_files: list[dict[str, str]],
    class_weights: dict[str, float],
    class_weights_list: list[float],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Build the summary dict saved to dataset_summary.json."""
    counts_per_split: dict[str, dict[str, int]] = {}
    for split in SPLIT_NAMES:
        split_df = df[df["split"] == split]
        split_counts = split_df["label"].value_counts().to_dict()
        counts_per_split[split] = {
            cls: int(split_counts.get(cls, 0)) for cls in REALWASTE_CLASSES
        }
        counts_per_split[split]["total"] = int(len(split_df))

    overall_counts = df["label"].value_counts().to_dict()
    counts_per_split["total"] = {
        cls: int(overall_counts.get(cls, 0)) for cls in REALWASTE_CLASSES
    }
    counts_per_split["total"]["total"] = int(len(df))

    return {
        "seed": int(cfg["seed"]),
        "data_dir": cfg["data_dir"],
        "manifest_path": cfg["manifest_path"],
        "classes": list(REALWASTE_CLASSES),
        "split_ratios": cfg["splits"],
        "counts_per_split": counts_per_split,
        "corrupt_images_count": len(corrupt_files),
        "corrupt_files": corrupt_files,
        "duplicate_report": duplicate_report,
        "class_weights": class_weights,
        "class_weights_list": class_weights_list,
    }


def print_summary_table(summary: dict[str, Any]) -> None:
    """Print split counts, class weights, and duplicate stats."""
    counts = summary["counts_per_split"]
    weights = summary["class_weights"]
    dup = summary["duplicate_report"]

    header = f"{'Class':<22} {'Train':>7} {'Val':>7} {'Test':>7} {'Total':>7} {'Weight':>9}"
    sep = "-" * len(header)
    print("\n" + sep)
    print("RealWaste Dataset Split Summary")
    print(sep)
    print(header)
    print(sep)
    for cls in REALWASTE_CLASSES:
        tr = counts["train"][cls]
        va = counts["val"][cls]
        te = counts["test"][cls]
        tot = counts["total"][cls]
        w = weights[cls]
        print(f"{cls:<22} {tr:>7d} {va:>7d} {te:>7d} {tot:>7d} {w:>9.4f}")
    print(sep)
    print(
        f"{'TOTAL':<22} "
        f"{counts['train']['total']:>7d} "
        f"{counts['val']['total']:>7d} "
        f"{counts['test']['total']:>7d} "
        f"{counts['total']['total']:>7d} "
        f"{'':>9}"
    )
    print(sep)
    print(
        f"Corrupt images skipped: {summary['corrupt_images_count']} | "
        f"Exact dup groups: {dup['exact_duplicate_groups']} "
        f"(+{dup['exact_duplicate_extra_images']} imgs) | "
        f"Near-dup groups (pHash<={dup['phash_threshold']}): "
        f"{dup['duplicate_or_near_duplicate_groups']} "
        f"(+{dup['duplicate_or_near_duplicate_extra_images']} imgs) | "
        f"Cross-class dup groups: {dup['cross_class_duplicate_groups_count']}"
    )
    print(sep + "\n")


def run_prepare_splits(
    config_path: Path,
    phash_threshold: int = 4,
    dry_run: bool = False,
) -> None:
    """Verify images, group duplicates, split, and save manifest + summary."""
    cfg = load_config(config_path)
    project_root = Path(".").resolve()
    data_dir = Path(cfg["data_dir"])
    manifest_path = Path(cfg["manifest_path"])
    summary_path = manifest_path.parent / "dataset_summary.json"

    if not data_dir.exists():
        if dry_run:
            LOGGER.info(
                "Dry-run: configuration loaded (%s). Dataset directory '%s' does not exist yet; skipping scan.",
                config_path,
                data_dir,
            )
            return
        raise FileNotFoundError(
            f"Raw dataset directory not found: '{data_dir}'. "
            "Place the 9 RealWaste class folders inside it and re-run."
        )

    records, corrupt_files = verify_and_hash_images(data_dir, project_root)
    if not records:
        raise RuntimeError(f"No valid images found under '{data_dir}'.")

    groups, duplicate_report = group_duplicates(records, phash_threshold=phash_threshold)
    splits = stratified_group_split(
        records=records,
        groups=groups,
        split_ratios=cfg["splits"],
        seed=int(cfg["seed"]),
    )

    for rec, split in zip(records, splits):
        rec["split"] = split

    df = pd.DataFrame(
        records,
        columns=["filepath", "label", "class_idx", "split", "sha256", "phash"],
    )
    split_rank = {name: i for i, name in enumerate(SPLIT_NAMES)}
    df = df.sort_values(
        by=["split", "class_idx", "filepath"],
        key=lambda col: col.map(split_rank) if col.name == "split" else col,
    ).reset_index(drop=True)

    class_weights, class_weights_list = compute_class_weights(df)
    summary = build_summary(
        df=df,
        duplicate_report=duplicate_report,
        corrupt_files=corrupt_files,
        class_weights=class_weights,
        class_weights_list=class_weights_list,
        cfg=cfg,
    )
    print_summary_table(summary)

    if dry_run:
        LOGGER.info("Dry-run enabled; skipping writing %s and %s.", manifest_path, summary_path)
        return

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(manifest_path, index=False)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    LOGGER.info("Saved split manifest to %s", manifest_path)
    LOGGER.info("Saved dataset summary to %s", summary_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify RealWaste images, group duplicates, and create stratified 70/15/15 splits."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiment.yaml"),
        help="Path to experiment YAML configuration (default: configs/experiment.yaml).",
    )
    parser.add_argument(
        "--phash-threshold",
        type=int,
        default=4,
        help="Maximum pHash Hamming distance (0-64) treated as near-duplicate (default: 4).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and pipeline without writing output artifacts.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = parse_args()
    run_prepare_splits(
        config_path=args.config,
        phash_threshold=args.phash_threshold,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
