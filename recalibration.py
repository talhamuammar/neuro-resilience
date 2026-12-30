"""Damage curves with and without BatchNorm statistics recalibration (CNN and ResNet-18).

Reuses the checkpoints, removal orders, levels and test protocol of experiments.py.
Only BatchNorm running statistics change, estimated from a fixed set of unaugmented
training images with the mask active; no gradients, no weight updates.

    python recalibration.py
"""
import csv
import time

import torch

from experiments import LEVELS, MASK_SEEDS, metrics, write_csv
from models import MODELS, activation_stats, damaged, make_masks, unit_orders
from train import BATCH, DEVICE, RECORDS, ROOT, load_data, normalize, predict, seed_all

N_RECAL = 40 * BATCH  # 10,240 images, the same for every condition


@torch.no_grad()
def recalibrate(model, x):
    bns = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # exact cumulative average over all batches
    model.train()
    for i in range(0, len(x), BATCH):
        model(normalize(x[i:i + BATCH]))
    model.eval()


def main():
    start = time.time()
    res = ROOT / RECORDS
    data = load_data()
    recal_x = data["train"][0][:N_RECAL]  # the training split is already in random order
    x_test, y_test = data["test"]
    with open(res / "damage.csv", newline="") as f:
        original = {(r["model"], int(float(r["train_seed"])), r["strategy"],
                     int(float(r["mask_seed"])), float(r["frac"])): float(r["acc"])
                    for r in csv.DictReader(f)}
    rows, worst = [], 0.0
    for name in ("cnn", "resnet18"):
        for seed in (0, 1, 2):
            seed_all(seed)
            model = MODELS[name]().to(DEVICE)
            ckpt = ROOT / "checkpoints" / f"{name}_s{seed}.pt"
            saved = torch.load(ckpt, map_location=DEVICE, weights_only=True)
            model.load_state_dict(saved)
            model.eval()
            sites = model.sites()
            params = dict(model.named_parameters())
            stats = activation_stats(model, sites, normalize(data["calib"][0]))
            for strategy, mseed in [("random", s) for s in MASK_SEEDS] + [("high", -1), ("low", -1)]:
                orders = unit_orders(sites, strategy, mseed, stats)
                for frac in LEVELS:
                    masks = make_masks(sites, orders, frac, DEVICE)
                    for recal in (0, 1):
                        model.load_state_dict(saved)  # restore original statistics
                        model.eval()
                        with damaged(sites, masks):
                            if recal:
                                recalibrate(model, recal_x)
                            m = metrics(predict(model, x_test), y_test)
                        if not recal:  # must reproduce the original experiment
                            gap = abs(m["acc"] - original[name, seed, strategy, mseed, frac])
                            worst = max(worst, gap)
                            assert gap <= 5e-4, (name, seed, strategy, mseed, frac, gap)
                        assert all(torch.equal(p, saved[k]) for k, p in params.items())
                        rows.append(dict(model=name, train_seed=seed, strategy=strategy,
                                         mask_seed=mseed, frac=frac, recal=recal, **m))
            write_csv(res / "recalibration.csv", rows)
            print(f"{name} s{seed} done ({time.time() - start:.0f}s)", flush=True)
    print(f"largest gap to original damage.csv: {worst:.6f}; total {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
