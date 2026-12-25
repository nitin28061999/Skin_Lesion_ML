from pathlib import Path
import pandas as pd
from common import load_splits

output = Path("data/processed/ph2_splits.csv")
output.parent.mkdir(parents=True, exist_ok=True)

splits = load_splits()

frames = []
for split_name, frame in splits.items():
    part = frame[
        ["image_id", "image_path", "mask_path",
         "diagnosis_id", "diagnosis", "y"]
    ].copy()
    part["split"] = split_name
    frames.append(part)

manifest = pd.concat(frames, ignore_index=True)
manifest = manifest.sort_values("image_id").reset_index(drop=True)

assert len(manifest) == 200
assert manifest["image_id"].nunique() == 200
assert manifest["split"].notna().all()

manifest.to_csv(output, index=False)

print("\n--- SAVED PH2 SPLIT MANIFEST ---")
print("File:", output.resolve())
print("Rows:", len(manifest))
print("Unique IDs:", manifest["image_id"].nunique())
print("\nSplit/class distribution:")
print(pd.crosstab(manifest["split"], manifest["diagnosis"]).to_string())

print("\nSaved successfully.")
