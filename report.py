import numpy as np
import pandas as pd

from pathlib import Path
from common import CLASSES


def scores(name, y, p):
    labels = list(range(len(CLASSES)))
    pred = p.argmax(axis=1)
    precisions, recalls, f1s, aucs = [], [], [], []
    for label in labels:
        tp = np.sum((y == label) & (pred == label))
        fp = np.sum((y != label) & (pred == label))
        fn = np.sum((y == label) & (pred != label))
        precisions.append(tp / (tp + fp) if tp + fp else 0.0)
        recalls.append(tp / (tp + fn) if tp + fn else 0.0)
        f1s.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)

    probabilities = p / np.clip(
        p.sum(axis=1, keepdims=True),
        1e-12,
        None,
    )

    # Macro one-vs-rest AUC using the rank statistic (average ranks for ties).
    for label in labels:
        positive = y == label
        n_pos, n_neg = int(positive.sum()), int((~positive).sum())
        if not n_pos or not n_neg:
            continue
        order = np.argsort(probabilities[:, label], kind="mergesort")
        values = probabilities[order, label]
        ranks = np.empty(len(values), dtype=float)
        i = 0
        while i < len(values):
            j = i + 1
            while j < len(values) and values[j] == values[i]:
                j += 1
            ranks[i:j] = (i + 1 + j) / 2
            i = j
        sorted_positive = positive[order]
        aucs.append((ranks[sorted_positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
    auc = float(np.mean(aucs)) if aucs else np.nan

    melanoma_index = CLASSES.index("melanoma")

    return {
        "Model": name,
        "Accuracy": float(np.mean(y == pred)),
        "Balanced accuracy": float(np.mean(recalls)),
        "Precision": float(np.mean(precisions)),
        "Recall": float(np.mean(recalls)),
        "F1": float(np.mean(f1s)),
        "ROC AUC": auc,
        "Melanoma recall": recalls[melanoma_index],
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
