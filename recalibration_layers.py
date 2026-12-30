"""Layer sensitivity and the ResNet-18 residual-stream variant with recalibrated BatchNorm.

Same checkpoints, masks, levels and test protocol as experiments.py. Every configuration
is evaluated with the stored statistics (checked against the original CSV files) and with
statistics re-estimated as in recalibration.py. No gradient steps, no weight updates.

    python recalibration_layers.py
"""
import csv
import time

import torch

from experiments import LAYER_LEVELS, LEVELS, MASK_SEEDS, metrics, write_csv
from models import MODELS, damaged, make_masks, unit_orders
from recalibration import N_RECAL, recalibrate
from train import DEVICE, RECORDS, ROOT, load_data, predict, seed_all


def original(path, keys):
    with open(path, newline="") as f:
        return {tuple(r[k] if k in ("model", "layer", "variant") else float(r[k]) for k in keys):
                float(r["acc"]) for r in csv.DictReader(f)}


def both(model, saved, sites, masks, data, recal_x, expected):
    """Metrics with stored (recal=0) and re-estimated (recal=1) statistics."""
    params = dict(model.named_parameters())
    for recal in (0, 1):
        model.load_state_dict(saved)
        model.eval()
        with damaged(sites, masks):
            if recal:
                recalibrate(model, recal_x)
            m = metrics(predict(model, data["test"][0]), data["test"][1])
        if not recal:
            assert abs(m["acc"] - expected) <= 5e-4, (m["acc"], expected)
        assert all(torch.equal(p, saved[k]) for k, p in params.items())
        yield recal, m


def main():
    start = time.time()
    res = ROOT / RECORDS
    data = load_data()
    recal_x = data["train"][0][:N_RECAL]
    lay = original(res / "layers.csv", ("model", "train_seed", "layer", "mask_seed", "frac"))
    sec = original(res / "secondary.csv", ("model", "train_seed", "variant", "mask_seed", "frac"))
    layer_rows, stream_rows = [], []
    for name in ("cnn", "resnet18"):
        for seed in (0, 1, 2):
            seed_all(seed)
            model = MODELS[name]().to(DEVICE)
            saved = torch.load(ROOT / "checkpoints" / f"{name}_s{seed}.pt", map_location=DEVICE,
                               weights_only=True)
            model.load_state_dict(saved)
            sites = model.sites()
            tag = dict(model=name, train_seed=seed)
            for depth, group in enumerate(dict.fromkeys(s.group for s in sites)):
                sub = [s for s in sites if s.group == group]
                for mseed in MASK_SEEDS:
                    orders = unit_orders(sites, "random", mseed)
                    for frac in LAYER_LEVELS:
                        masks = make_masks(sub, orders, frac, DEVICE)
                        key = (name, float(seed), group, float(mseed), frac)
                        for recal, m in both(model, saved, sub, masks, data, recal_x, lay[key]):
                            layer_rows.append({**tag, "layer": group, "depth": depth,
                                               "mask_seed": mseed, "frac": frac, "recal": recal, **m})
            write_csv(res / "recalibration_layers.csv", layer_rows)
            if name == "resnet18":
                ssites = model.stream_sites()
                for mseed in MASK_SEEDS:
                    orders = unit_orders(ssites, "random", mseed)
                    for frac in LEVELS:
                        masks = make_masks(ssites, orders, frac, DEVICE)
                        key = (name, float(seed), "residual_stream", float(mseed), frac)
                        for recal, m in both(model, saved, ssites, masks, data, recal_x, sec[key]):
                            stream_rows.append({**tag, "variant": "residual_stream",
                                                "mask_seed": mseed, "frac": frac,
                                                "recal": recal, **m})
                write_csv(res / "recalibration_stream.csv", stream_rows)
            print(f"{name} s{seed} done ({time.time() - start:.0f}s)", flush=True)
    print(f"total {time.time() - start:.0f}s; all stored-statistics values matched the originals")


if __name__ == "__main__":
    main()
