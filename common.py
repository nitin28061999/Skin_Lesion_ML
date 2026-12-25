"""Shared configuration, PH2 data loading, splits and datasets."""

import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2


# PH2 clinical diagnosis classes, in fixed model-output order.
CLASSES = [
    "common_nevus",
    "atypical_nevus",
    "melanoma",
]

DIAGNOSIS_MAP = {
    0: "common_nevus",
    1: "atypical_nevus",
    2: "melanoma",
}

SEG_NAMES = [
    "unet_resnet34",
    "unetpp_effb0",
    "deeplab_resnet50",
]

CLS_NAMES = [
    "efficientnet_b0",
    "resnet50",
    "densenet121",
]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def seed(n=42):
    random.seed(n)
    np.random.seed(n)
    torch.manual_seed(n)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(n)


def resolve_path(value):
    """Resolve metadata paths on Windows and WSL/Linux."""

    raw = str(value).strip()

    if os.name != "nt" and len(raw) >= 3 and raw[1:3] in (":\\", ":/"):
        drive = raw[0].lower()
        remainder = raw[3:].replace("\\", "/")
        return Path(f"/mnt/{drive}") / remainder

    return Path(raw)



def load_splits(data="data"):
    # Load the permanent PH2 split manifest. Never regenerate splits here.
    data = Path(data)
    manifest_path = data / "processed" / "ph2_splits.csv"

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"PH2 split manifest not found: {manifest_path}. "
            "Create and validate it before training."
        )

    df = pd.read_csv(manifest_path)

    required = {
        "image_id", "image_path", "mask_path",
        "diagnosis_id", "diagnosis", "y", "split"
    }

    missing_columns = required - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Manifest missing columns: {sorted(missing_columns)}"
        )

    if len(df) != 200 or df["image_id"].nunique() != 200:
        raise ValueError("Manifest must contain exactly 200 unique images.")

    if df["split"].isna().any():
        raise ValueError("Manifest contains missing split assignments.")

    expected_splits = {"train", "val", "test"}
    if set(df["split"]) != expected_splits:
        raise ValueError(
            f"Unexpected split names: {sorted(df['split'].unique())}"
        )

    expected_counts = {
        "train": {
            "common_nevus": 56,
            "atypical_nevus": 56,
            "melanoma": 28,
        },
        "val": {
            "common_nevus": 12,
            "atypical_nevus": 12,
            "melanoma": 6,
        },
        "test": {
            "common_nevus": 12,
            "atypical_nevus": 12,
            "melanoma": 6,
        },
    }

    df["diagnosis_id"] = pd.to_numeric(
        df["diagnosis_id"], errors="raise"
    ).astype(int)

    expected_labels = df["diagnosis_id"].map(DIAGNOSIS_MAP)
    if expected_labels.isna().any() or not (
        expected_labels == df["diagnosis"]
    ).all():
        raise ValueError("Diagnosis IDs and labels are inconsistent.")

    expected_y = df["diagnosis"].map(
        {name: index for index, name in enumerate(CLASSES)}
    )

    if expected_y.isna().any() or not (
        expected_y.astype(int) == df["y"].astype(int)
    ).all():
        raise ValueError("Class indices in manifest are inconsistent.")

    if df["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs in manifest.")

    # Verify each split and its class distribution.
    for split_name, expected in expected_counts.items():
        part = df.loc[df["split"] == split_name]
        actual = part["diagnosis"].value_counts().to_dict()

        if actual != expected:
            raise ValueError(
                f"Invalid {split_name} class distribution: {actual}"
            )

    # Resolve Windows paths when executing from WSL/Linux.
    df["image"] = df["image_path"].map(resolve_path)
    df["mask"] = df["mask_path"].map(resolve_path)

    missing_files = []
    for row in df.itertuples(index=False):
        if not row.image.is_file():
            missing_files.append(f"Image: {row.image_id} -> {row.image}")
        if not row.mask.is_file():
            missing_files.append(f"Mask: {row.image_id} -> {row.mask}")

    if missing_files:
        raise FileNotFoundError(
            "Missing PH2 files:\n" + "\n".join(missing_files[:20])
        )

    df["image"] = df["image"].map(str)
    df["mask"] = df["mask"].map(str)
    df["y"] = expected_y.astype(int)

    splits = {
        name: df.loc[df["split"] == name].reset_index(drop=True)
        for name in ("train", "val", "test")
    }

    # Explicitly verify mutual exclusivity.
    id_sets = {
        name: set(part["image_id"])
        for name, part in splits.items()
    }

    if (
        id_sets["train"] & id_sets["val"]
        or id_sets["train"] & id_sets["test"]
        or id_sets["val"] & id_sets["test"]
    ):
        raise ValueError("Image ID overlap detected between splits.")

    if len(set.union(*id_sets.values())) != 200:
        raise ValueError("Not all 200 images are assigned exactly once.")

    for name, part in splits.items():
        print(f"\n{name.upper()} split: {len(part)} images")
        print(
            part["diagnosis"].value_counts()
            .reindex(CLASSES, fill_value=0).to_string()
        )

    print("\nValidated permanent PH2 split manifest.")
    return splits

def tensor(img):
    """Convert RGB PIL image to normalized CHW tensor."""

    array = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0

    x = torch.from_numpy(array).permute(2, 0, 1)

    mean = torch.tensor(MEAN, dtype=x.dtype)[:, None, None]
    std = torch.tensor(STD, dtype=x.dtype)[:, None, None]

    return (x - mean) / std


class SegData(Dataset):
    """PH2 image and binary lesion-mask dataset."""

    def __init__(self, df, size, train=False):
        self.df = df
        self.size = size
        self.train = train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]

        with Image.open(row["image"]) as source:
            image = source.convert("RGB").resize(
                (self.size, self.size),
                Image.Resampling.BILINEAR,
            )

        with Image.open(row["mask"]) as source:
            mask = source.convert("L").resize(
                (self.size, self.size),
                Image.Resampling.NEAREST,
            )

        x = tensor(image)

        # PH2 raw masks use white foreground for the lesion.
        mask_array = np.asarray(mask)
        m = torch.from_numpy(
            (mask_array > 127).astype(np.float32)
        )[None]

        if self.train:
            if random.random() < 0.5:
                x = x.flip(2)
                m = m.flip(2)

            if random.random() < 0.5:
                x = x.flip(1)
                m = m.flip(1)

        return x, m


class ClsData(Dataset):
    """PH2 classification dataset using complete dermoscopic images."""

    def __init__(self, df, size, train=False):
        self.df = df.reset_index(drop=True)

        augmentations = (
            [
                v2.RandomHorizontalFlip(),
                v2.RandomVerticalFlip(),
                v2.RandomRotation(30),
                v2.ColorJitter(0.15, 0.15, 0.1),
            ]
            if train else []
        )

        self.tf = v2.Compose(
            [v2.Resize((size, size))] + augmentations
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]

        with Image.open(row["image"]) as source:
            image = source.convert("RGB")

        image = self.tf(image)

        return tensor(image), int(row["y"])
def loader(ds, batch, train=False):
    return DataLoader(
        ds,
        batch_size=batch,
        shuffle=train,
        num_workers=2,
        drop_last=train and len(ds) > batch,
        pin_memory=DEVICE == "cuda",
    )
