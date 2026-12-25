from pathlib import Path

path = Path("/mnt/c/Dev/skin-lesion-ensemble/train.py")
source = path.read_text(encoding="utf-8")

replacements = [
    (
        'ap.add_argument("--batch", type=int, default=24)',
        'ap.add_argument("--batch", type=int, default=8)'
    ),
    (
        '    crops = {i: box(p[0].numpy()) for s in d for i, p in zip(d[s].image_id, total[s])}\n',
        ''
    ),
    (
        'counts = np.bincount(d["train"].y, minlength=7)',
        'counts = np.bincount(d["train"].y, minlength=3)'
    ),
    (
        'tr = loader(ClsData(d["train"], csize, crops, True), bs, True)',
        'tr = loader(ClsData(d["train"], csize, True), bs, True)'
    ),
    (
        'ev = {s: loader(ClsData(d[s], csize, crops), bs) for s in ("val", "test")}',
        'ev = {s: loader(ClsData(d[s], csize), bs) for s in ("val", "test")}'
    ),
    (
        'best = max(weight_grid(), key=lambda wt: f1_score(d["val"].y, mix("val", wt).argmax(1), average="macro"))',
        'best = np.full(len(CLS_NAMES), 1.0 / len(CLS_NAMES), dtype=np.float32)'
    ),
]

for old, new in replacements:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"Expected exactly one occurrence, found {count}: {old!r}. "
            "No changes saved."
        )
    source = source.replace(old, new)

path.write_text(source, encoding="utf-8")
print("Updated train.py successfully.")
