"""Structural damage, layer sensitivity and recovery experiments.

    python experiments.py             # everything, on all checkpoints
    python experiments.py --smoke     # quick pipeline check on the smoke checkpoints
"""
import argparse
import csv
import json
import time

import numpy as np
import torch
from sklearn.metrics import f1_score

from models import MODELS, activation_stats, damaged, make_masks, unit_orders
from train import (BATCH, DEVICE, LR, RECORDS, ROOT, evaluate, load_data, make_optim, normalize,
                   predict, seed_all, train_epoch)

LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9]
MASK_SEEDS = [0, 1, 2, 3, 4]
LAYER_LEVELS = [0.3, 0.5, 0.7, 0.9]
RECOVERY_LEVELS = [0.3, 0.5]
RECOVERY_EPOCHS = 5
RECOVERY_MASK_SEED = 0


def metrics(logits, y):
    prob = logits.softmax(1)
    conf, pred = prob.max(1)
    wrong = pred != y
    return dict(
        acc=(~wrong).float().mean().item(),
        f1=f1_score(y.cpu(), pred.cpu(), average="macro", labels=range(10), zero_division=0),
        conf=conf.mean().item(),
        conf_wrong=conf[wrong].mean().item() if wrong.any() else float("nan"),
    )


def eval_damage(model, sites, masks, test):
    with damaged(sites, masks):
        return metrics(predict(model, test[0]), test[1])


def verify_masking(model, sites, x):
    """0% damage and mask removal must reproduce the baseline logits and weights."""
    before = {k: v.clone() for k, v in model.state_dict().items()}
    base = predict(model, x)
    orders = unit_orders(sites, "random")
    with damaged(sites, make_masks(sites, orders, 0.0, DEVICE)):
        assert torch.equal(predict(model, x), base), "0% damage differs from baseline"
    with damaged(sites, make_masks(sites, orders, 0.5, DEVICE)):
        assert not torch.equal(predict(model, x), base), "mask had no effect"
    assert torch.equal(predict(model, x), base), "removing masks did not restore outputs"
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    # nesting: units removed at 30% stay removed at 50%
    lo, hi = (make_masks(sites, orders, f, DEVICE) for f in (0.3, 0.5))
    assert all((hi[k] <= lo[k]).all() for k in lo)


def damage_experiments(model, sites, data, stats, tag, rows, mask_seeds, levels):
    """Experiments 1 and 2: all layers damaged at the same per-layer fraction."""
    runs = [("random", s) for s in mask_seeds] + [("high", -1), ("low", -1)]
    for strategy, mseed in runs:
        orders = unit_orders(sites, strategy, mseed, stats)
        for frac in levels:
            m = eval_damage(model, sites, make_masks(sites, orders, frac, DEVICE), data["test"])
            rows.append({**tag, "strategy": strategy, "mask_seed": mseed, "frac": frac, **m})


def layer_experiment(model, sites, data, tag, rows, mask_seeds, levels):
    """Experiment 3: damage one layer/block at a time."""
    for depth, group in enumerate(dict.fromkeys(s.group for s in sites)):
        sub = [s for s in sites if s.group == group]
        for mseed in mask_seeds:
            orders = unit_orders(sites, "random", mseed)
            for frac in levels:
                m = eval_damage(model, sub, make_masks(sub, orders, frac, DEVICE), data["test"])
                rows.append({**tag, "layer": group, "depth": depth, "mask_seed": mseed,
                             "units": sum(int(round(frac * s.size)) for s in sub),
                             "frac": frac, **m})


@torch.no_grad()
def recalibrate_bn(model, x):
    """Re-estimate BatchNorm running statistics with the masks active; no gradient steps."""
    bns = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # cumulative average
    model.train()
    perm = torch.randperm(len(x), device=x.device)
    for i in range(0, 40 * BATCH, BATCH):
        model(normalize(x[perm[i:i + BATCH]]))
    model.eval()


def recovery_experiment(name, seed, ckpt, data, epochs, levels, rows):
    """Experiment 4. frac=0 is the matched undamaged fine-tuning control."""
    for frac in [0.0] + levels:
        def fresh():
            seed_all(1000 + seed)  # identical data order/augmentation for damaged and control
            model = MODELS[name]().to(DEVICE)
            model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
            sites = model.sites()
            orders = unit_orders(sites, "random", RECOVERY_MASK_SEED)
            return model, sites, make_masks(sites, orders, frac, DEVICE)

        row = dict(model=name, train_seed=seed, frac=frac)
        model, sites, masks = fresh()
        row["base_acc"] = metrics(predict(model, data["test"][0]), data["test"][1])["acc"]
        row["damaged_acc"] = eval_damage(model, sites, masks, data["test"])["acc"]

        if name != "vit":  # normalisation-statistics-only control
            with damaged(sites, masks):
                recalibrate_bn(model, data["train"][0])
                row["bnrecal_acc"] = metrics(predict(model, data["test"][0]), data["test"][1])["acc"]
            model, sites, masks = fresh()

        t = time.time()
        opt, sched, scaler = make_optim(model, LR[name] / 10, len(data["train"][0]) // BATCH,
                                        epochs, 0)
        with damaged(sites, masks):
            curve = [evaluate(model, data["val"])[1]]
            for _ in range(epochs):
                train_epoch(model, data["train"], opt, sched, scaler)
                curve.append(evaluate(model, data["val"])[1])
            # disabled units must still emit exactly zero after training
            seen = {}
            probes = [s.module.register_forward_hook(
                lambda _m, _i, out, s=s: seen.__setitem__(
                    s.name, out.movedim(s.dim, -1).reshape(-1, s.size).abs().amax(0)))
                for s in sites]
            predict(model, data["val"][0][:64])
            for p in probes:
                p.remove()
            assert all((seen[s.name][masks[s.name] == 0] == 0).all() for s in sites)
            final = metrics(predict(model, data["test"][0]), data["test"][1])
        row.update(recovered_acc=final["acc"], recovered_f1=final["f1"],
                   val_curve=curve, seconds=time.time() - t)
        rows.append(row)
        print(f"recovery {name} s{seed} {frac:.0%}: {row['damaged_acc']:.4f} -> "
              f"{row['recovered_acc']:.4f}", flush=True)


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    base = ROOT / "smoke" if a.smoke else ROOT
    res = base / RECORDS
    data = load_data()
    seeds, mask_seeds, levels, layer_levels = [0, 1, 2], MASK_SEEDS, LEVELS, LAYER_LEVELS
    rec_levels, rec_epochs = RECOVERY_LEVELS, RECOVERY_EPOCHS
    if a.smoke:
        seeds, mask_seeds, levels, layer_levels = [0], [0], [0.0, 0.5], [0.5]
        rec_levels, rec_epochs = [0.5], 1
        data["train"] = tuple(t[:10240] for t in data["train"])

    damage, layer, secondary, recovery, runtime = [], [], [], [], {}
    for name in MODELS:
        for seed in seeds:
            t = time.time()
            ckpt = base / "checkpoints" / f"{name}_s{seed}.pt"
            seed_all(seed)
            model = MODELS[name]().to(DEVICE)
            model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
            model.eval()
            sites = model.sites()
            tag = dict(model=name, train_seed=seed)
            verify_masking(model, sites, data["test"][0][:1000])
            stats = activation_stats(model, sites, normalize(data["calib"][0]))
            damage_experiments(model, sites, data, stats, tag, damage, mask_seeds, levels)
            layer_experiment(model, sites, data, tag, layer, mask_seeds, layer_levels)
            extra = {"vit": ("attention_head", "head_sites"),
                     "resnet18": ("residual_stream", "stream_sites")}.get(name)
            if extra:
                esites = getattr(model, extra[1])()
                verify_masking(model, esites, data["test"][0][:1000])
                for mseed in mask_seeds:
                    orders = unit_orders(esites, "random", mseed)
                    for frac in levels:
                        masks = make_masks(esites, orders, frac, DEVICE)
                        secondary.append({
                            **tag, "variant": extra[0], "mask_seed": mseed, "frac": frac,
                            "removed": int(sum((m == 0).sum() for m in masks.values())),
                            "total": sum(s.size for s in esites),
                            **eval_damage(model, esites, masks, data["test"])})
            runtime[f"damage_{name}_s{seed}"] = time.time() - t
            print(f"damage {name} s{seed} done in {runtime[f'damage_{name}_s{seed}']:.0f}s",
                  flush=True)
            write_csv(res / "damage.csv", damage)
            write_csv(res / "layers.csv", layer)
            write_csv(res / "secondary.csv", secondary)

            t = time.time()
            recovery_experiment(name, seed, ckpt, data, rec_epochs, rec_levels, recovery)
            runtime[f"recovery_{name}_s{seed}"] = time.time() - t
            (res / "recovery.json").write_text(json.dumps(recovery, indent=1))
            (res / "runtime.json").write_text(json.dumps(runtime, indent=1))


if __name__ == "__main__":
    main()
