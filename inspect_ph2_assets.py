from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd

csv_path = Path("/mnt/c/Dev/skin-lesion-ensemble/data/processed/ph2_metadata.csv")
df = pd.read_csv(csv_path)

dimension_errors = []
empty_masks = []
full_masks = []
mask_modes = {}
image_modes = {}

for row in df.itertuples(index=False):
    image_path = Path(row.image_path.replace("\\", "/").replace("C:/", "/mnt/c/"))
    mask_path = Path(row.mask_path.replace("\\", "/").replace("C:/", "/mnt/c/"))

    with Image.open(image_path) as img:
        image_size = img.size
        image_mode = img.mode

    with Image.open(mask_path) as mask:
        mask_size = mask.size
        mask_mode = mask.mode
        mask_array = np.asarray(mask)

    image_modes[image_mode] = image_modes.get(image_mode, 0) + 1
    mask_modes[mask_mode] = mask_modes.get(mask_mode, 0) + 1

    if image_size != mask_size:
        dimension_errors.append((row.image_id, image_size, mask_size))

    foreground = np.any(mask_array > 0, axis=2) if mask_array.ndim == 3 else mask_array > 0
    foreground_pixels = int(foreground.sum())
    total_pixels = foreground.size

    if foreground_pixels == 0:
        empty_masks.append(row.image_id)

    if foreground_pixels == total_pixels:
        full_masks.append(row.image_id)

    if row.image_id in ["IMD002", "IMD003", "IMD004", "IMD006", "IMD008"]:
        print({
            "ID": row.image_id,
            "Image size": image_size,
            "Mask size": mask_size,
            "Image mode": image_mode,
            "Mask mode": mask_mode,
            "Mask unique values": np.unique(mask_array).size,
            "Foreground %": round(foreground_pixels / total_pixels * 100, 2)
        })

print("\nTOTAL RECORDS:", len(df))
print("IMAGE MODES:", image_modes)
print("MASK MODES:", mask_modes)
print("DIMENSION MISMATCHES:", len(dimension_errors))
print("EMPTY MASKS:", len(empty_masks))
print("FULL IMAGE MASKS:", len(full_masks))

if dimension_errors:
    print("DIMENSION ERRORS:", dimension_errors[:10])

if empty_masks:
    print("EMPTY MASK IDS:", empty_masks)

if full_masks:
    print("FULL MASK IDS:", full_masks)
