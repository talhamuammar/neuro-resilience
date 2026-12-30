"""Data loading (GPU resident) and baseline training.

    python train.py                 # all 3 architectures x 3 training seeds, 30 epochs
    python train.py --smoke         # 1 epoch on a small subset, separate output folder
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.datasets import CIFAR10

from models import MODELS, n_params

ROOT = Path(__file__).parent
RECORDS = Path("private", "records")  # raw per-run records, git-ignored
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SPLIT_SEED, N_VAL, N_CALIB, BATCH = 42, 5000, 2000, 256
LR = {"cnn": 3e-3, "resnet18": 3e-3, "vit": 1e-3}
WD = 0.05
MEAN = torch.tensor([0.4914, 0.4822, 0.4465], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616], device=DEVICE).view(1, 3, 1, 1)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_data():
    """uint8 image tensors on the device: train (45k), val (5k), calib (train subset), test."""
    def get(train):
        d = CIFAR10(ROOT / "data", train=train, download=True)
        return (torch.from_numpy(d.data).permute(0, 3, 1, 2).to(DEVICE),
                torch.tensor(d.targets, device=DEVICE))

    x, y = get(True)
    perm = torch.from_numpy(np.random.default_rng(SPLIT_SEED).permutation(len(x))).to(DEVICE)
    val, tr = perm[:N_VAL], perm[N_VAL:]
    cal = tr[:N_CALIB]  # random because perm is random; disjoint from val and test
    return {"train": (x[tr], y[tr]), "val": (x[val], y[val]),
            "calib": (x[cal], y[cal]), "test": get(False)}


def normalize(x):
    return (x.float() / 255 - MEAN) / STD


def augment(x, cut=8):
    """Vectorised pad-4 random crop, horizontal flip and cutout on normalised images."""
    B, C, H, W = x.shape
    d = x.device
    padded = F.pad(x, (4, 4, 4, 4))
    oy, ox = torch.randint(0, 9, (2, B), device=d)
    rows = oy[:, None] + torch.arange(H, device=d)
    cols = ox[:, None] + torch.arange(W, device=d)
    flip = torch.rand(B, device=d) < 0.5
    cols = torch.where(flip[:, None], cols.flip(1), cols)
    b = torch.arange(B, device=d)[:, None, None]
    x = padded[b, :, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2)
    cy, cx = torch.randint(0, H, (2, B), device=d)
    r = torch.arange(H, device=d)
    my = (r[None] - cy[:, None] + cut // 2).clamp(min=-1)
    mx = (r[None] - cx[:, None] + cut // 2).clamp(min=-1)
    hole = ((my >= 0) & (my < cut))[:, :, None] & ((mx >= 0) & (mx < cut))[:, None, :]
    return x.masked_fill(hole[:, None], 0.0)


def train_epoch(model, data, opt, sched, scaler):
    x, y = data
    model.train()
    perm = torch.randperm(len(x), device=x.device)
    loss_sum = correct = seen = 0
    for i in range(0, len(x) - BATCH + 1, BATCH):
        idx = perm[i:i + BATCH]
        xb, yb = augment(normalize(x[idx])), y[idx]
        with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
            out = model(xb)
            loss = F.cross_entropy(out, yb)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        loss_sum += loss.detach() * len(idx)
        correct += (out.detach().argmax(1) == yb).sum()
        seen += len(idx)
    return (loss_sum / seen).item(), (correct / seen).item()


@torch.no_grad()
def predict(model, x, batch=1000):
    """Full-precision logits in evaluation mode."""
    model.eval()
    return torch.cat([model(normalize(x[i:i + batch])) for i in range(0, len(x), batch)])


def evaluate(model, data):
    out = predict(model, data[0])
    return F.cross_entropy(out, data[1]).item(), (out.argmax(1) == data[1]).float().mean().item()


def make_optim(model, lr, steps_per_epoch, epochs, warmup_epochs):
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": WD},
                             {"params": no_decay, "weight_decay": 0.0}], lr=lr)
    total, warm = steps_per_epoch * epochs, steps_per_epoch * warmup_epochs

    def factor(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    return opt, sched, torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")


def train_one(name, seed, data, epochs, out_ckpt, out_res):
    seed_all(seed)
    model = MODELS[name]().to(DEVICE)
    opt, sched, scaler = make_optim(model, LR[name], len(data["train"][0]) // BATCH,
                                    epochs, min(3, epochs - 1))
    history, best = [], (-1.0, -1)
    start = time.time()
    for ep in range(epochs):
        t = time.time()
        tr_loss, tr_acc = train_epoch(model, data["train"], opt, sched, scaler)
        va_loss, va_acc = evaluate(model, data["val"])
        history.append(dict(epoch=ep + 1, train_loss=tr_loss, train_acc=tr_acc,
                            val_loss=va_loss, val_acc=va_acc, seconds=time.time() - t))
        if va_acc > best[0]:
            best = (va_acc, ep + 1)
            torch.save(model.state_dict(), out_ckpt / f"{name}_s{seed}.pt")
        print(f"{name} s{seed} ep{ep+1:02d} train {tr_acc:.4f} val {va_acc:.4f} "
              f"({history[-1]['seconds']:.1f}s)", flush=True)
    info = dict(model=name, seed=seed, params=n_params(model), epochs=epochs,
                best_val_acc=best[0], best_epoch=best[1], train_seconds=time.time() - start,
                history=history)
    (out_res / f"train_{name}_s{seed}.json").write_text(json.dumps(info, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    data = load_data()
    base = ROOT / "smoke" if a.smoke else ROOT
    if a.smoke:
        a.seeds, a.epochs = [0], 2
        data["train"] = tuple(t[:2560] for t in data["train"])
    ckpt, res = base / "checkpoints", base / RECORDS
    ckpt.mkdir(parents=True, exist_ok=True)
    res.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        for name in a.models:
            if (res / f"train_{name}_s{seed}.json").exists() and not a.smoke:
                print("skip existing", name, seed)
                continue
            train_one(name, seed, data, a.epochs, ckpt, res)


if __name__ == "__main__":
    main()
