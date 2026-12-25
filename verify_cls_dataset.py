import sys
sys.path.insert(0, "/mnt/c/Dev/skin-lesion-ensemble")

from common import load_splits, ClsData

splits = load_splits("data")

train_ds = ClsData(splits["train"], size=224, train=True)
val_ds = ClsData(splits["val"], size=224, train=False)
test_ds = ClsData(splits["test"], size=224, train=False)

for name, ds in [
    ("TRAIN", train_ds),
    ("VAL", val_ds),
    ("TEST", test_ds),
]:
    image, label = ds[0]

    print(
        f"{name}: samples={len(ds)}, "
        f"image_shape={tuple(image.shape)}, "
        f"label={label}, "
        f"tensor_dtype={image.dtype}"
    )

    assert image.shape == (3, 224, 224)
    assert label in (0, 1, 2)

print("FULL-IMAGE CLASSIFICATION DATASET PASS")
