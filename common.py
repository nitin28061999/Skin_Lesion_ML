"""Shared config, data split and datasets."""
import random, numpy as np, pandas as pd, torch
from pathlib import Path
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
SEG_NAMES = ["unet_resnet34", "unetpp_effb0", "deeplab_resnet50"]
CLS_NAMES = ["efficientnet_b0", "resnet50", "densenet121"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

def seed(n=42):
    random.seed(n); np.random.seed(n); torch.manual_seed(n)

def load_splits(data):
    """~70/15/15, grouped by lesion so photos of one lesion never cross splits."""
    data = Path(data)
    df = pd.read_csv(next(data.rglob("HAM10000_metadata*")))
    images = {p.stem: str(p) for p in data.rglob("ISIC_*.jpg")}
    masks = {p.stem.replace("_segmentation", ""): str(p) for p in data.rglob("*_segmentation.png")}
    df["image"], df["mask"] = df.image_id.map(images), df.image_id.map(masks)
    df = df.dropna(subset=["image", "mask"]).reset_index(drop=True)
    df["y"] = df.dx.map(CLASSES.index)
    folds = StratifiedGroupKFold(20, shuffle=True, random_state=42)
    for i, (_, idx) in enumerate(folds.split(df, df.y, df.lesion_id)):
        df.loc[idx, "split"] = "test" if i < 3 else "val" if i < 6 else "train"
    return {s: df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test")}

def tensor(img):
    x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255
    return (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]

class SegData(Dataset):
    def __init__(s, df, size, train=False): s.df, s.size, s.train = df, size, train
    def __len__(s): return len(s.df)
    def __getitem__(s, i):
        r = s.df.iloc[i]
        x = tensor(Image.open(r["image"]).convert("RGB").resize((s.size, s.size)))
        m = Image.open(r["mask"]).convert("L").resize((s.size, s.size), Image.NEAREST)
        m = torch.from_numpy((np.array(m) > 127).astype("float32"))[None]
        if s.train:
            for dim in (1, 2):
                if random.random() < .5: x, m = x.flip(dim), m.flip(dim)
        return x, m

class ClsData(Dataset):
    """Crops around the lesion using the predicted masks."""
    def __init__(s, df, size, crops, train=False):
        s.df, s.crops = df, crops
        aug = [v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(), v2.RandomRotation(30),
               v2.ColorJitter(.15, .15, .1)] if train else []
        s.tf = v2.Compose([v2.Resize((size, size))] + aug)
    def __len__(s): return len(s.df)
    def __getitem__(s, i):
        r = s.df.iloc[i]
        img = Image.open(r["image"]).convert("RGB")
        w, h = img.size
        x0, y0, x1, y1 = s.crops[r["image_id"]]
        img = img.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))
        return tensor(s.tf(img)), int(r["y"])

def loader(ds, batch, train=False):
    return DataLoader(ds, batch_size=batch, shuffle=train, num_workers=2, drop_last=train and len(ds) > batch)
