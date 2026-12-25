from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

root = Path("/mnt/c/Dev/skin-lesion-ensemble")
df = pd.read_csv(root / "data/processed/ph2_metadata.csv")

sample_ids = ["IMD003", "IMD092", "IMD424", "IMD411"]
df = df[df.image_id.isin(sample_ids)]

W, H = 260, 230
canvas = Image.new("RGB", (W * 5, H * len(df)), "white")
draw = ImageDraw.Draw(canvas)

def overlay_image(image, mask):
    arr = np.asarray(image.convert("RGB")).copy()
    arr[mask] = (
        arr[mask] * 0.55 + np.array([255, 0, 0]) * 0.45
    ).astype(np.uint8)
    return Image.fromarray(arr)

for i, row in enumerate(df.itertuples(index=False)):
    image_path = Path(row.image_path.replace("\\", "/").replace("C:/", "/mnt/c/"))
    mask_path = Path(row.mask_path.replace("\\", "/").replace("C:/", "/mnt/c/"))

    image = Image.open(image_path).convert("RGB")
    raw = np.asarray(Image.open(mask_path).convert("L"))
    mask = raw > 127
    inverted = ~mask

    print(
        f"{row.image_id} | {row.diagnosis} | "
        f"raw min={raw.min()} max={raw.max()} "
        f"white={mask.mean()*100:.2f}% "
        f"inverted={inverted.mean()*100:.2f}%"
    )

    panels = [
        ("Original", image),
        ("Raw mask", Image.fromarray(mask.astype(np.uint8) * 255)),
        ("Raw overlay", overlay_image(image, mask)),
        ("Inverted mask", Image.fromarray(inverted.astype(np.uint8) * 255)),
        ("Inverted overlay", overlay_image(image, inverted)),
    ]

    y = i * H
    draw.text((5, y + 3), f"{row.image_id} | {row.diagnosis}", fill="black")

    for j, (title, panel) in enumerate(panels):
        draw.text((j * W + 5, y + 22), title, fill="black")
        panel.thumbnail((W - 10, H - 45))
        canvas.paste(panel, (j * W + 5, y + 42))

output = root / "data/processed/ph2_mask_polarity_audit.png"
canvas.save(output)
print("\nSaved:", output)
