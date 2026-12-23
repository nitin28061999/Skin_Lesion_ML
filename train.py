"""python train.py --data data   (add --smoke for a quick code check)"""
import argparse, copy, json, numpy as np, torch, mlflow
from pathlib import Path
from sklearn.metrics import f1_score
from common import *
from models import seg_model, cls_model

def fit(model, tr, va, loss_fn, score_fn, epochs, lr, name):
    model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    best, state, wait = -1, None, 0
    with mlflow.start_run(run_name=name):
        for ep in range(epochs):
            model.train()
            for x, y in tr:
                x, y = x.to(DEVICE), y.to(DEVICE)
                opt.zero_grad()
                with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                    loss = loss_fn(model(x), y)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            sch.step()
            score = score_fn(predict(model, va), va)
            mlflow.log_metric("val_score", score, step=ep)
            print(f"{name} epoch {ep+1}: val {score:.4f}")
            if score > best: best, state, wait = score, copy.deepcopy(model.state_dict()), 0
            else: wait += 1
            if wait >= 4: break
    model.load_state_dict(state)
    torch.save(state, f"runs/{name}.pt")
    return model

@torch.no_grad()
def predict(model, dl):
    model.eval()
    out = []
    for x, _ in dl:
        p = model(x.to(DEVICE)).float()
        out.append((p.sigmoid() if p.ndim == 4 else p.softmax(1)).cpu())
    return torch.cat(out)

def dice_iou(prob, dl):
    m = torch.cat([y for _, y in dl])
    p = (prob > .5).float()
    inter = (p * m).sum((1, 2, 3)); total = p.sum((1, 2, 3)) + m.sum((1, 2, 3))
    return (((2 * inter + 1) / (total + 1)).mean().item(),
            ((inter + 1) / (total - inter + 1)).mean().item())

def seg_loss(logit, m):
    p = logit.sigmoid()
    dice = 1 - (2 * (p * m).sum() + 1) / (p.sum() + m.sum() + 1)
    return torch.nn.functional.binary_cross_entropy_with_logits(logit, m) + dice

def box(mask, pad=.1):
    ys, xs = np.where(mask > .5)
    if len(xs) == 0: return (0, 0, 1, 1)          # nothing found: keep whole image
    n = mask.shape[0]
    return (max(xs.min() / n - pad, 0), max(ys.min() / n - pad, 0),
            min((xs.max() + 1) / n + pad, 1), min((ys.max() + 1) / n + pad, 1))

def weight_grid(n=3, steps=10):
    for a in range(steps + 1):
        for b in range(steps + 1 - a):
            yield np.array([a, b, steps - a - b]) / steps

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=24); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    seed(); Path("runs").mkdir(exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///mlflow.db"); mlflow.set_experiment("skin-lesion-ensemble")
    d = load_splits(a.data)
    size, epochs, pre = (64, 1, False) if a.smoke else (256, a.epochs, True)
    bs = 4 if a.smoke else a.batch

    # 1. Segmentation ensemble
    tr = loader(SegData(d["train"], size, True), bs, True)
    ev = {s: loader(SegData(d[s], size), bs) for s in d}
    total = {s: 0 for s in d}; seg_rows = []
    for n in SEG_NAMES:
        m = fit(seg_model(n, pre), tr, ev["val"], seg_loss, lambda p, dl: dice_iou(p, dl)[0], epochs, 3e-4, n)
        for s in d:
            p = predict(m, ev[s]); total[s] = total[s] + p / len(SEG_NAMES)
            if s == "test": seg_rows.append((n, *dice_iou(p, ev[s])))
        del m; torch.cuda.empty_cache()
    seg_rows.append(("Ensemble", *dice_iou(total["test"], ev["test"])))
    crops = {i: box(p[0].numpy()) for s in d for i, p in zip(d[s].image_id, total[s])}

    # 2. Classification ensemble
    csize = 64 if a.smoke else 224
    counts = np.bincount(d["train"].y, minlength=7)
    w = torch.tensor(1 / np.sqrt(np.maximum(counts, 1)), dtype=torch.float32)
    loss = torch.nn.CrossEntropyLoss(weight=(w / w.mean()).to(DEVICE))
    tr = loader(ClsData(d["train"], csize, crops, True), bs, True)
    ev = {s: loader(ClsData(d[s], csize, crops), bs) for s in ("val", "test")}
    macro = lambda p, dl: f1_score(dl.dataset.df.y, p.argmax(1), average="macro")
    probs = {"val": [], "test": []}
    for n in CLS_NAMES:
        m = fit(cls_model(n, pre), tr, ev["val"], loss, macro, epochs, 1e-4, n)
        for s in probs: probs[s].append(predict(m, ev[s]).numpy())
        del m; torch.cuda.empty_cache()
    mix = lambda s, wt: sum(k * p for k, p in zip(wt, probs[s]))
    best = max(weight_grid(), key=lambda wt: f1_score(d["val"].y, mix("val", wt).argmax(1), average="macro"))

    from report import write
    write(seg_rows, CLS_NAMES, probs["test"], mix("test", best), d["test"].y.to_numpy(), best)
    Path("runs/ensemble.json").write_text(json.dumps({"cls_weights": best.tolist(), "seg_size": size, "cls_size": csize}))

if __name__ == "__main__":
    main()
