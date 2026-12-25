from pathlib import Path

file = Path("common.py")
source = file.read_text(encoding="utf-8")

start = source.index("def load_splits(")
end = source.index("def tensor(", start)

new_function = r'''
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

'''

updated = source[:start] + new_function.rstrip() + "\n\n" + source[end:]
file.write_text(updated, encoding="utf-8")

print("Updated common.py: load_splits now reads ph2_splits.csv.")
print("All other functions were preserved.")
