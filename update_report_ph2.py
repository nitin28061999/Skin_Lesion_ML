from pathlib import Path

path = Path("/mnt/c/Dev/skin-lesion-ensemble/report.py")

source = '''import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    recall_score,
    roc_auc_score,
)

from common import CLASSES


def scores(name, y, p):
    labels = list(range(len(CLASSES)))
    pred = p.argmax(axis=1)

    pr, rc, f1, _ = precision_recall_fscore_support(
        y,
        pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    probabilities = p / np.clip(
        p.sum(axis=1, keepdims=True),
        1e-12,
        None,
    )

    try:
        auc = roc_auc_score(
            y,
            probabilities,
            multi_class="ovr",
            labels=labels,
        )
    except ValueError:
        auc = np.nan

    melanoma_index = CLASSES.index("melanoma")

    return {
        "Model": name,
        "Accuracy": accuracy_score(y, pred),
        "Balanced accuracy": balanced_accuracy_score(y, pred),
        "Precision": pr,
        "Recall": rc,
        "F1": f1,
        "ROC AUC": auc,
        "Melanoma recall": recall_score(
            y,
            pred,
            labels=[melanoma_index],
            average="macro",
            zero_division=0,
        ),
    }


def write(seg_rows, names, probs, ensemble, y, weights):
    seg = pd.DataFrame(
        seg_rows,
        columns=["Model", "Dice", "IoU"],
    )

    cls = pd.DataFrame(
        [scores(n, y, p) for n, p in zip(names, probs)]
        + [scores("Ensemble", y, ensemble)]
    )

    Path("runs").mkdir(exist_ok=True)

    seg.to_csv("runs/seg_scores.csv", index=False)
    cls.to_csv("runs/cls_scores.csv", index=False)

    table = lambda d: d.to_html(
        index=False,
        float_format=lambda v: f"{v:.3f}",
        border=0,
    )

    Path("docs").mkdir(exist_ok=True)

    class_text = ", ".join(CLASSES)

    Path("docs/index.html").write_text(
        f"""<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PH2 Skin Lesion Ensemble Results</title>
<style>
:root{{color-scheme:light dark}}
body{{font:16px system-ui;max-width:60rem;margin:auto;padding:1rem}}
div{{overflow-x:auto}}
th,td{{padding:.5rem .8rem;border-bottom:1px solid gray;text-align:right}}
</style>
<h1>PH2 Skin Lesion Ensemble Results</h1>
<p>Dataset classes: {class_text}</p>
<h2>Segmentation</h2>
<div>{table(seg)}</div>
<h2>Classification (3 classes, macro average)</h2>
<div>{table(cls)}</div>
<p>Ensemble weights: {dict(zip(names, weights.round(3).tolist()))}.
Test images: {len(y)}.</p>
<p>Research and educational project only. Not for clinical diagnosis.</p>
""",
        encoding="utf-8",
    )

    print(seg.round(3).to_string(index=False))
    print(cls.round(3).to_string(index=False))
'''

path.write_text(source, encoding="utf-8")
print("Updated report.py successfully.")
