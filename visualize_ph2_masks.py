from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw

csv_path = Path("/mnt/c/Dev/skin-lesion-ensemble/data/processed/ph2_metadata.csv")
output_path = Path("/mnt/c/Dev/skin-lesion-ensemble/data/processed/ph2_mask_diagnostics.png")

df = pd.read_csv(csv_path)

classes = ["common_nevus", "atypical_nevus", "melanoma"]
tile_w, tile_h = 480, 390
canvas = Image.new("RGB", (tile_w * 3, tile_h * 3), "white")
draw = ImageDraw.Draw(canvas)

for col, class_name in enumerate(classes):
    row = df[df["diagnosis"] == class_name].iloc[0]

    image_path = Path(row["image_path"].replace("\\", "/").replace("C:/", "/mnt/c/"))
    mask_path = Path(row["mask_path"].replace("\\", "/").replace("C:/", "/mnt/c/"))

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    with Image.open(mask_path) as source:
        mask = source.convert("1")

    mask_array = np.asarray(mask, dtype=bool)
    mask_rgb = Image.fromarray((mask_array * 255).astype(np.uint8)).convert("RGB")

    overlay_array = np.asarray(image).copy()
    overlay_array[mask_array] = (
        0.55 * overlay_array[mask_array] + 0.45 * np.array([255, 0, 0])
    ).astype(np.uint8)
    overlay = Image.fromarray(overlay_array)

    panels = [image, mask_rgb, overlay]
    titles = ["Original", "Binary mask", "Red overlay"]

    for panel_index, (panel, title) in enumerate(zip(panels, titles)):
        x = col * tile_w + panel_index * 160
        y = 55 + col * 0
        panel.thumbnail((150, 300))
        canvas.paste(panel, (x, y + 30))
        draw.text((x, y + 8), title, fill="black")

    draw.text((col * tile_w, 10), f"{class_name} | {row['image_id']}", fill="black")

canvas.save(output_path)
print("Saved:", output_path)
