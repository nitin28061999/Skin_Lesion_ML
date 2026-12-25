import pandas as pd
from pathlib import Path
from common import load_splits, resolve_path

path = Path("data/processed/ph2_splits.csv")
manifest = pd.read_csv(path)

required = {
    "image_id", "image_path", "mask_path",
    "diagnosis_id", "diagnosis", "y", "split"
}
assert required.issubset(manifest.columns), "Missing manifest columns"
assert len(manifest) == 200, "Expected 200 rows"
assert manifest["image_id"].nunique() == 200, "Duplicate image IDs"
assert manifest["split"].notna().all(), "Missing split assignments"
assert set(manifest["split"]) == {"train", "val", "test"}

expected_sizes = {"train": 140, "val": 30, "test": 30}
actual_sizes = manifest["split"].value_counts().to_dict()
assert actual_sizes == expected_sizes, actual_sizes

expected_classes = {
    "train": {"common_nevus": 56, "atypical_nevus": 56, "melanoma": 28},
    "val": {"common_nevus": 12, "atypical_nevus": 12, "melanoma": 6},
    "test": {"common_nevus": 12, "atypical_nevus": 12, "melanoma": 6},
}

for split, expected in expected_classes.items():
    actual = manifest[manifest["split"] == split]["diagnosis"].value_counts().to_dict()
    assert actual == expected, f"{split} class counts differ: {actual}"

for column in ("image_path", "mask_path"):
    missing = [
        value for value in manifest[column]
        if not resolve_path(value).is_file()
    ]
    assert not missing, f"{column}: missing files: {missing[:5]}"

# Confirm saved assignments match the deterministic loader.
generated = load_splits()
generated_assignments = {
    row.image_id: split
    for split, frame in generated.items()
    for row in frame.itertuples()
}
saved_assignments = dict(zip(manifest["image_id"], manifest["split"]))

assert generated_assignments == saved_assignments, \
    "Saved assignments differ from generated assignments"

print("\nPASS: Manifest independently validated.")
print("Rows:", len(manifest))
print("Unique IDs:", manifest["image_id"].nunique())
print("Split sizes:", actual_sizes)
print("All 400 image/mask paths exist.")
print("Saved assignments match deterministic split.")
