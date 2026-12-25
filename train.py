"""python train.py --data data   (add --smoke for a quick code check)"""
import argparse, copy, json, numpy as np, torch, mlflow
from pathlib import Path
from common import *
from models import seg_model, cls_model

def macro_f1(y_true, y_pred, n_classes):
    scores = []
    for label in range(n_classes):
        tp = np.sum((y_true == label) & (y_pred == label))
        fp = np.sum((y_true != label) & (y_pred == label))
        fn = np.sum((y_true == label) & (y_pred != label))
        denom = 2 * tp + fp + fn
        scores.append((2 * tp / denom) if denom else 0.0)
    return float(np.mean(scores))

def fit(model, tr, va, loss_fn, score_fn, epochs, lr, name, resume_completed=False):
    checkpoint = Path(f"runs/{name}.pt")
    if resume_completed and checkpoint.is_file():
        model.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))
        return model.to(DEVICE)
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
            if score >= best:
                torch.save(state, f"runs/{name}.best.pt")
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
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume-completed", action="store_true")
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
        m = fit(seg_model(n, pre), tr, ev["val"], seg_loss, lambda p, dl: dice_iou(p, dl)[0], epochs, 3e-4, n, a.resume_completed)
        for s in d:
            p = predict(m, ev[s]); total[s] = total[s] + p / len(SEG_NAMES)
            if s == "test": seg_rows.append((n, *dice_iou(p, ev[s])))
        del m; torch.cuda.empty_cache()
    seg_rows.append(("Ensemble", *dice_iou(total["test"], ev["test"])))

    # 2. Classification ensemble
    csize = 64 if a.smoke else 224
    counts = np.bincount(d["train"].y, minlength=3)
    w = torch.tensor(1 / np.sqrt(np.maximum(counts, 1)), dtype=torch.float32)
    loss = torch.nn.CrossEntropyLoss(weight=(w / w.mean()).to(DEVICE))
    tr = loader(ClsData(d["train"], csize, True), bs, True)
    ev = {s: loader(ClsData(d[s], csize), bs) for s in ("val", "test")}
    macro = lambda p, dl: macro_f1(
        dl.dataset.df.y.to_numpy(), p.argmax(1).cpu().numpy(), len(CLASSES)
    )
    probs = {"val": [], "test": []}
    for n in CLS_NAMES:
        m = fit(cls_model(n, pre), tr, ev["val"], loss, macro, epochs, 1e-4, n, a.resume_completed)
        for s in probs: probs[s].append(predict(m, ev[s]).numpy())
        del m; torch.cuda.empty_cache()
    mix = lambda s, wt: sum(k * p for k, p in zip(wt, probs[s]))
    best = np.full(len(CLS_NAMES), 1.0 / len(CLS_NAMES), dtype=np.float32)

    from report import write
    write(seg_rows, CLS_NAMES, probs["test"], mix("test", best), d["test"].y.to_numpy(), best)
    Path("runs/ensemble.json").write_text(json.dumps({"cls_weights": best.tolist(), "seg_size": size, "cls_size": csize}))

if __name__ == "__main__":
    main()
