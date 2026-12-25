from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

root = Path("/mnt/c/Dev/skin-lesion-ensemble")
df = pd.read_csv(root / "data/processed/ph2_metadata.csv")

output = root / "data/processed/ph2_visual_audit_12.png"

# Calculate lesion coverage for every mask
coverage = []

for row in df.itertuples(index=False):
    mask_path = Path(row.mask_path.replace("\\", "/").replace("C:/", "/mnt/c/"))
    with Image.open(mask_path) as im:
        arr = np.asarray(im.convert("1"), dtype=bool)

    coverage.append(arr.mean() * 100)

df["foreground_pct"] = coverage

# Select coverage-diverse samples from each class.
selected = []

for class_name in ["common_nevus", "atypical_nevus", "melanoma"]:
    group = df[df["diagnosis"] == class_name].sort_values("foreground_pct")

    if class_name == "melanoma":
        special = group[group["image_id"] == "IMD058"]
        remaining = group[group["image_id"] != "IMD058"]

        indices = [0, len(remaining) // 2, len(remaining) - 1]
        chosen = pd.concat([remaining.iloc[indices], special])
    else:
        indices = [0, len(group) // 3, (2 * len(group)) // 3, len(group) - 1]
        chosen = group.iloc[indices]

    selected.append(chosen)

selected_df = pd.concat(selected).drop_duplicates("image_id")

# Create contact sheet
panel_w, panel_h = 300, 235
header_h = 45
canvas = Image.new(
    "RGB",
    (panel_w * 3, (panel_h + header_h) * len(selected_df)),
    "white"
)
draw = ImageDraw.Draw(canvas)

for i, row in enumerate(selected_df.itertuples(index=False)):
    y = i * (panel_h + header_h)

    image_path = Path(row.image_path.replace("\\", "/").replace("C:/", "/mnt/c/"))
    mask_path = Path(row.mask_path.replace("\\", "/").replace("C:/", "/mnt/c/"))

    with Image.open(image_path) as im:
        image = im.convert("RGB")

    with Image.open(mask_path) as im:
        mask = np.asarray(im.convert("1"), dtype=bool)

    overlay_arr = np.asarray(image).copy()
    overlay_arr[mask] = (
        overlay_arr[mask] * 0.55 + np.array([255, 0, 0]) * 0.45
    ).astype(np.uint8)
    overlay = Image.fromarray(overlay_arr)

    draw.text(
        (5, y + 5),
        f"{row.diagnosis} | {row.image_id} | coverage={row.foreground_pct:.1f}%",
        fill="black"
    )

    for j, (panel, title) in enumerate([
        (image, "Original"),
        (Image.fromarray(mask.astype(np.uint8) * 255), "Mask"),
        (overlay, "Overlay")
    ]):
        x = j * panel_w
        draw.text((x + 5, y + 25), title, fill="black")

        panel = panel.convert("RGB")
        panel.thumbnail((panel_w - 10, panel_h - 10))

        px = x + (panel_w - panel.width) // 2
        py = y + header_h + (panel_h - panel.height) // 2

        canvas.paste(panel, (px, py))

canvas.save(output)

print("AUDIT IMAGE:", output)
print("SAMPLES:", len(selected_df))
print("\nSELECTED RECORDS:")

print(selected_df[
    ["image_id", "diagnosis", "foreground_pct"]
].to_string(index=False))
