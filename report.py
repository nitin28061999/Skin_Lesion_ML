import numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
                             recall_score, roc_auc_score)
from common import CLASSES

def scores(name, y, p):
    pred = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=range(7), average="macro", zero_division=0)
    try: auc = roc_auc_score(y, p / p.sum(1, keepdims=True), multi_class="ovr", labels=range(7))
    except ValueError: auc = np.nan          # a class is absent from the test set
    return {"Model": name, "Accuracy": accuracy_score(y, pred), "Balanced accuracy": balanced_accuracy_score(y, pred),
            "Precision": pr, "Recall": rc, "F1": f1, "ROC AUC": auc,
            "Melanoma recall": recall_score(y, pred, labels=[CLASSES.index("mel")], average="macro", zero_division=0)}

def write(seg_rows, names, probs, ensemble, y, weights):
    seg = pd.DataFrame(seg_rows, columns=["Model", "Dice", "IoU"])
    cls = pd.DataFrame([scores(n, y, p) for n, p in zip(names, probs)] + [scores("Ensemble", y, ensemble)])
    Path("runs").mkdir(exist_ok=True)
    seg.to_csv("runs/seg_scores.csv", index=False); cls.to_csv("runs/cls_scores.csv", index=False)
    table = lambda d: d.to_html(index=False, float_format=lambda v: f"{v:.3f}", border=0)
    Path("docs").mkdir(exist_ok=True)
    Path("docs/index.html").write_text(f"""<!doctype html><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Skin lesion ensemble results</title>
<style>:root{{color-scheme:light dark}}body{{font:16px system-ui;max-width:60rem;margin:auto;padding:1rem}}
div{{overflow-x:auto}}th,td{{padding:.5rem .8rem;border-bottom:1px solid gray;text-align:right}}</style>
<h1>Skin lesion ensemble results</h1>
<h2>Segmentation</h2><div>{table(seg)}</div>
<h2>Classification (7 classes, macro average)</h2><div>{table(cls)}</div>
<p>Ensemble weights: {dict(zip(names, weights.round(1).tolist()))}. Test images: {len(y)}.</p>
<p>Research project only. Not for diagnosis.</p>""", encoding="utf-8")
    print(seg.round(3).to_string(index=False)); print(cls.round(3).to_string(index=False))
