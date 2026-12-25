from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

root = Path("/mnt/c/Dev/skin-lesion-ensemble")
df = pd.read_csv(root / "data/processed/ph2_metadata.csv")

sample_ids = ["IMD003", "IMD092", "IMD411", "IMD424"]
df = df.set_index("image_id").loc[sample_ids].reset_index()

W, H = 600, 470
canvas = Image.new("RGB", (W * 2, H * len(df)), "white")
draw = ImageDraw.Draw(canvas)

for i, row in enumerate(df.itertuples(index=False)):
    ip = Path(row.image_path.replace("\\", "/").replace("C:/", "/mnt/c/"))
    mp = Path(row.mask_path.replace("\\", "/").replace("C:/", "/mnt/c/"))

    image = Image.open(ip).convert("RGB")
    mask = np.asarray(Image.open(mp).convert("L")) > 127

    # Extract the boundary of the foreground mask.
    interior = (
        mask[1:-1, 1:-1] &
        mask[:-2, 1:-1] &
        mask[2:, 1:-1] &
        mask[1:-1, :-2] &
        mask[1:-1, 2:]
    )
    boundary = mask.copy()
    boundary[1:-1, 1:-1] &= ~interior

    overlay = np.asarray(image).copy()
    overlay[boundary] = [255, 0, 0]

    mask_image = Image.fromarray(mask.astype(np.uint8) * 255)
    overlay_image = Image.fromarray(overlay)

    y = i * H
    draw.text((5, y + 5), f"{row.image_id} | {row.diagnosis}", fill="black")

    for j, (title, panel) in enumerate([
        ("Original image", image),
        ("Mask boundary overlay", overlay_image),
    ]):
        draw.text((j * W + 5, y + 25), title, fill="black")
        panel.thumbnail((W - 15, H - 55))
        canvas.paste(panel, (j * W + 5, y + 50))

output = root / "data/processed/ph2_mask_contour_audit.png"
canvas.save(output)
print("Saved:", output)
