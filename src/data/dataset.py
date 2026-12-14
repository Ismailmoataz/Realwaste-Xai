"""PyTorch Dataset and DataLoader helpers for RealWaste."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
VALID_SPLITS: tuple[str, ...] = ("train", "val", "test")


def build_transforms(split: str, image_size: int = 224) -> transforms.Compose:
    """Image transforms for train (augmented) and val/test (deterministic)."""
    if split not in VALID_SPLITS:
        raise ValueError(f"Unsupported split '{split}'. Expected one of {VALID_SPLITS}.")

    if split == "train":
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.15, contrast=0.15),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class RealWasteDataset(Dataset):
    """Dataset backed by realwaste_splits.csv."""

    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        transform: Callable | None = None,
        image_size: int = 224,
        root_dir: str | Path | None = None,
    ) -> None:
        if split not in VALID_SPLITS:
            raise ValueError(f"Unsupported split '{split}'. Expected one of {VALID_SPLITS}.")

        manifest_df = pd.read_csv(manifest_path)
        required_cols = {"filepath", "label", "class_idx", "split"}
        missing_cols = required_cols - set(manifest_df.columns)
        if missing_cols:
            raise ValueError(f"Manifest missing required columns: {sorted(missing_cols)}")

        split_df = manifest_df[manifest_df["split"] == split].reset_index(drop=True)
        if split_df.empty:
            raise ValueError(f"No rows found for split '{split}' in {manifest_path}.")

        self.split = split
        self.root_dir = Path(root_dir) if root_dir is not None else Path(".")
        self.transform = transform if transform is not None else build_transforms(split, image_size)

        self.filepaths: list[Path] = [
            p if p.is_absolute() else self.root_dir / p
            for p in (Path(fp) for fp in split_df["filepath"].tolist())
        ]
        self.labels: list[str] = split_df["label"].tolist()
        self.class_indices: list[int] = split_df["class_idx"].astype(int).tolist()

    def __len__(self) -> int:
        return len(self.filepaths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path = self.filepaths[idx]
        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")
        tensor = self.transform(rgb_img)
        return tensor, self.class_indices[idx]


def create_dataloaders(
    manifest_path: str | Path,
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 4,
    root_dir: str | Path | None = None,
) -> dict[str, DataLoader]:
    """Build train, val, and test DataLoaders from the split manifest."""
    loaders: dict[str, DataLoader] = {}
    pin_memory = torch.cuda.is_available()

    for split in VALID_SPLITS:
        dataset = RealWasteDataset(
            manifest_path=manifest_path,
            split=split,
            image_size=image_size,
            root_dir=root_dir,
        )
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=(num_workers > 0),
        )
    return loaders
