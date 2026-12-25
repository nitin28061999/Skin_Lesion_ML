from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw

root = Path("/mnt/c/Dev/skin-lesion-ensemble")

df = pd.read_csv(root / "data/processed/ph2_mask_quality_report.csv")
metadata = pd.read_csv(root / "data/processed/ph2_metadata.csv")

df = df.sort_values("coverage_pct", ascending=False).head(12)
df = df.merge(metadata[["image_id", "image_path", "mask_path"]], on="image_id")

W, H = 280, 220
canvas = Image.new("RGB", (W * 3, H * 12), "white")
draw = ImageDraw.Draw(canvas)

for i, row in enumerate(df.itertuples(index=False)):
    image_path = Path(row.image_path.replace("\\", "/").replace("C:/", "/mnt/c/"))
    mask_path = Path(row.mask_path.replace("\\", "/").replace("C:/", "/mnt/c/"))

    with Image.open(image_path) as im:
        image = im.convert("RGB")

    with Image.open(mask_path) as im:
        mask = np.asarray(im.convert("1"), dtype=bool)

    arr = np.asarray(image).copy()
    arr[mask] = (
        arr[mask] * 0.55 + np.array([255, 0, 0]) * 0.45
    ).astype(np.uint8)

    overlay = Image.fromarray(arr)
    mask_img = Image.fromarray(mask.astype(np.uint8) * 255).convert("RGB")

    y = i * H

    draw.text((5, y + 3),
        f"{row.image_id} | {row.diagnosis} | {row.coverage_pct:.2f}% | border={row.border_pixels_pct:.2f}%",
        fill="black")

    for j, (panel, title) in enumerate([
        (image, "Original"),
        (mask_img, "Mask"),
        (overlay, "Overlay")
    ]):
        draw.text((j * W + 5, y + 22), title, fill="black")
        panel.thumbnail((W - 10, H - 40))
        canvas.paste(panel, (j * W + 5, y + 40))

output = root / "data/processed/ph2_extreme_masks.png"
canvas.save(output)

print("Saved:", output)
print("\nSelected records:")
print(df[["image_id", "diagnosis", "coverage_pct", "border_pixels_pct"]].to_string(index=False))
