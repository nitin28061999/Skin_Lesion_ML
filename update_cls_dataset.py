from pathlib import Path
import re

path = Path("/mnt/c/Dev/skin-lesion-ensemble/common.py")
source = path.read_text(encoding="utf-8")

replacement = '''class ClsData(Dataset):
    """PH2 classification dataset using complete dermoscopic images."""

    def __init__(self, df, size, train=False):
        self.df = df.reset_index(drop=True)

        augmentations = (
            [
                v2.RandomHorizontalFlip(),
                v2.RandomVerticalFlip(),
                v2.RandomRotation(30),
                v2.ColorJitter(0.15, 0.15, 0.1),
            ]
            if train else []
        )

        self.tf = v2.Compose(
            [v2.Resize((size, size))] + augmentations
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]

        with Image.open(row["image"]) as source:
            image = source.convert("RGB")

        image = self.tf(image)

        return tensor(image), int(row["y"])


'''

pattern = r"class ClsData\(Dataset\):.*?(?=\ndef loader\()"
updated, count = re.subn(pattern, replacement.rstrip(), source, count=1, flags=re.S)

if count != 1:
    raise RuntimeError(
        f"Expected exactly one ClsData class before loader(); found {count}. No changes saved."
    )

path.write_text(updated, encoding="utf-8")
print("Updated ClsData successfully.")
