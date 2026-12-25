from pathlib import Path
from collections import Counter
import pandas as pd

root = Path("/mnt/c/Dev/skin-lesion-ensemble")

annotation = root / "data/raw/annotations/PH2_dataset.txt"
metadata = pd.read_csv(root / "data/processed/ph2_metadata.csv")

records = []

for line in annotation.read_text(encoding="utf-8").splitlines():
    parts = [p.strip() for p in line.split("||")]

    if len(parts) < 4 or not parts[1].startswith("IMD"):
        continue

    records.append({
        "image_id": parts[1],
        "histological_diagnosis": parts[2],
        "clinical_diagnosis": parts[3]
    })

ann = pd.DataFrame(records)

print("ANNOTATION RECORDS:", len(ann))
print("UNIQUE ANNOTATION IDS:", ann.image_id.nunique())

print("\nCLINICAL DIAGNOSIS CODE COUNTS:")
print(ann.clinical_diagnosis.value_counts(dropna=False).sort_index())

print("\nHISTOLOGICAL DIAGNOSIS COUNTS:")
print(ann.histological_diagnosis.value_counts(dropna=False).to_string())

merged = metadata.merge(
    ann,
    on="image_id",
    how="outer",
    indicator=True
)

print("\nANNOTATION / METADATA MATCH:")
print(merged["_merge"].value_counts())

print("\nCLINICAL CODE VS CURRENT METADATA LABEL:")
print(pd.crosstab(
    merged["clinical_diagnosis"],
    merged["diagnosis"],
    dropna=False
).to_string())

print("\nUNMATCHED RECORDS:")
print(
    merged.loc[merged["_merge"] != "both",
               ["image_id", "clinical_diagnosis", "diagnosis", "_merge"]]
    .to_string(index=False)
)

print("\nSAMPLE RECORDS:")
print(merged[
    ["image_id", "clinical_diagnosis", "diagnosis"]
].head(15).to_string(index=False))
