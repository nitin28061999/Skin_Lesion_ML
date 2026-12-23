"""Random fake images, only to check that the code runs."""
import numpy as np, pandas as pd
from pathlib import Path
from PIL import Image, ImageDraw
from common import CLASSES
root = Path("smoke"); root.mkdir(exist_ok=True)
rng = np.random.default_rng(0); rows = []
for i in range(280):
    k = f"ISIC_{i:07d}"
    Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(root / f"{k}.jpg")
    m = Image.new("L", (64, 64)); ImageDraw.Draw(m).ellipse((16, 16, 48, 48), fill=255)
    m.save(root / f"{k}_segmentation.png")
    rows.append((f"HAM_{i}", k, CLASSES[i % 7]))
pd.DataFrame(rows, columns=["lesion_id", "image_id", "dx"]).to_csv(root / "HAM10000_metadata.csv", index=False)
