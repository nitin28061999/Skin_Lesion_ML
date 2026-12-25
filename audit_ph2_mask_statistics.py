from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

root = Path("/mnt/c/Dev/skin-lesion-ensemble")
df = pd.read_csv(root / "data/processed/ph2_metadata.csv")

results = []

for row in df.itertuples(index=False):
    path = Path(row.mask_path.replace("\\", "/").replace("C:/", "/mnt/c/"))

    with Image.open(path) as im:
        mask = np.asarray(im.convert("1"), dtype=bool)

    h, w = mask.shape
    coverage = mask.mean() * 100

    border = np.concatenate([
        mask[0, :], mask[-1, :],
        mask[:, 0], mask[:, -1]
    ])

    results.append({
        "image_id": row.image_id,
        "diagnosis": row.diagnosis,
        "coverage_pct": coverage,
        "touches_border": bool(border.any()),
        "border_pixels_pct": border.mean() * 100
    })

stats = pd.DataFrame(results)

print("TOTAL MASKS:", len(stats))
print("\nCOVERAGE SUMMARY")
print(stats["coverage_pct"].describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]))

print("\nCOVERAGE BY CLASS")
print(stats.groupby("diagnosis")["coverage_pct"].describe())

print("\nMASKS BELOW 1% OR ABOVE 50%")
print(
    stats[(stats.coverage_pct < 1) | (stats.coverage_pct > 50)]
    .sort_values("coverage_pct")
    .to_string(index=False)
)

print("\nMASKS TOUCHING IMAGE BOUNDARY")
print("Count:", stats["touches_border"].sum())
print(
    stats[stats.touches_border]
    .sort_values("coverage_pct", ascending=False)
    .to_string(index=False)
)

output = root / "data/processed/ph2_mask_quality_report.csv"
stats.to_csv(output, index=False)
print("\nSaved:", output)
