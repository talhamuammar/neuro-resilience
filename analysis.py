"""Aggregate the raw records in private/records/ into results/summary.json, LaTeX tables and figures.

Two sources of variability are kept separate:
  train std : std across training seeds (each value already averaged over mask seeds)
  mask std  : std across mask seeds within one checkpoint, averaged over checkpoints
"Stored" means the BatchNorm statistics saved in the checkpoint; "recalibrated" means
re-estimated on training data with the mask active (CNN and ResNet-18 only).
"""
import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).parent
PRIVATE = ROOT / "private"              # git-ignored local outputs
RES, FIG = PRIVATE / "records", PRIVATE / "figures"
SUMMARY = ROOT / "results" / "summary.json"  # processed results (tracked)
TAB = PRIVATE / "tables"                # complete result tables
PAPER_TAB = PRIVATE / "manuscript" / "tables"  # condensed tables of the paper
MODELS, BN = ["cnn", "resnet18", "vit"], ["cnn", "resnet18"]
NAMES = {"cnn": "CNN", "resnet18": "ResNet-18", "vit": "ViT"}
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#666666"
COLOR = dict(zip(MODELS, [BLUE, ORANGE, AQUA]))
MARK = dict(zip(MODELS, ["o", "s", "^"]))
STRAT = {"random": (BLUE, "o", "Random"), "high": (ORANGE, "s", "High-activation first"),
         "low": (AQUA, "^", "Low-activation first")}
REPS = {"cnn": [0, 2, 5], "resnet18": [1, 4, 8], "vit": [0, 4, 8]}  # early, middle, late
TEXT_WIDTH = 6.27  # inches: text width of the paper (A4, 1 in margins), so figures are not rescaled
# Figures are typeset by LaTeX in Latin Modern, like the paper. Without LaTeX on PATH they
# fall back to matplotlib's Computer Modern, which looks almost identical.
USETEX = bool(shutil.which("latex") and shutil.which("dvipng"))
PCT = r"\%" if USETEX else "%"
BOLD = (lambda t: rf"\textbf{{{t}}}") if USETEX else (lambda t: t)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "lines.linewidth": 1.4, "lines.markersize": 3.5,
    "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42, "font.family": "serif",
})
if USETEX:
    plt.rcParams.update({"text.usetex": True,
                         "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}"})
else:
    plt.rcParams.update({"font.serif": ["cmr10"], "mathtext.fontset": "cm",
                         "axes.formatter.use_mathtext": True})


# ------------------------------------------------------------------ data helpers
def read_csv(name):
    with open(RES / f"{name}.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k not in ("model", "strategy", "layer", "variant"):
                r[k] = float(v)
    return rows


def sel(rows, **kv):
    return [r for r in rows if all(r[k] == v for k, v in kv.items())]


def uniq(rows, key):
    return list(dict.fromkeys(r[key] for r in rows))


def per_seed(rows, key="acc"):
    """(training seeds x damage levels) array, averaged over mask seeds."""
    return np.array([[np.mean([r[key] for r in sel(rows, train_seed=s, frac=f)])
                      for f in sorted(uniq(rows, "frac"))] for s in uniq(rows, "train_seed")])


def ms(values):
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0


def agg(rows, key="acc"):
    """(mean, train-seed std, mask-seed std) for rows of one model and condition."""
    per = [[r[key] for r in sel(rows, train_seed=s)] for s in uniq(rows, "train_seed")]
    mean, tstd = ms([np.mean(p) for p in per])
    mstd = np.mean([np.std(p, ddof=1) if len(p) > 1 else 0.0 for p in per])
    return mean, tstd, float(mstd)


def curve(rows, key="acc"):
    fr = sorted(uniq(rows, "frac"))
    v = np.array([agg(sel(rows, frac=f), key) for f in fr])
    return np.array(fr) * 100, v[:, 0], v[:, 1], v[:, 2]


def area(curves, levels):
    levels = np.asarray(levels)
    return ms(np.trapezoid(curves, levels, axis=1) / (levels[-1] - levels[0]))


def aurc(rows):
    a = per_seed(rows)
    return area(a / a[:, :1], sorted(uniq(rows, "frac")))


# ------------------------------------------------------------------ output helpers
def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)


def grid(rows, cols, height, **kw):
    return plt.subplots(rows, cols, figsize=(TEXT_WIDTH, height), layout="constrained", **kw)


def legend_below(fig, ax, ncol):
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=ncol)


def pct(m, s, d=1):
    """Two cells, mean and standard deviation, for a PM column pair."""
    return f"{100*m:.{d}f} & {100*s:.{d}f}"


def pct3(m, ts, mstd):
    """Three cells, mean, training-seed and mask-seed standard deviation, for a PM3 group."""
    return f"{100*m:.1f} & {100*ts:.1f} & {100*mstd:.1f}"


def num(fmt):
    return f"S[table-format={fmt}]"


def sd(fmt):
    """Uncertainty column: left aligned, so a wide spanning header cannot open a gap after the sign."""
    return f"S[table-format={fmt},table-number-alignment=left]"


def PM(mean_fmt, sd_fmt):
    return num(mean_fmt) + r"@{\,$\pm$\,}" + sd(sd_fmt)


def PM3(mean_fmt, sd_fmt, mask_fmt):
    return PM(mean_fmt, sd_fmt) + r"@{\,/\,}" + sd(mask_fmt)


def mc(n, text, spec="c"):
    return f"\\multicolumn{{{n}}}{{{spec}}}{{{text}}}"


def group(name, rows):
    """Label a block of rows once, in the first column."""
    first = f"\\multirow{{{len(rows)}}}{{*}}{{{name}}}"
    return [[first if i == 0 else ""] + r for i, r in enumerate(rows)]


def table(name, spec, header, body, sep=6, out=None):
    """`body` rows are lists of cell strings (a cell may hold several columns joined by &);
    a string row is inserted verbatim (rules, panel titles)."""
    lines = [f"\\setlength{{\\tabcolsep}}{{{sep}pt}}", f"\\begin{{tabular}}{{{spec}}}",
             "\\toprule", header + " \\\\", "\\midrule"]
    lines += [r if isinstance(r, str) else " & ".join(r) + " \\\\" for r in body]
    lines += ["\\bottomrule", "\\end{tabular}"]
    ((out or TAB) / f"{name}.tex").write_text("\n".join(lines) + "\n")


def level_name(f):
    return f"{int(round(100 * float(f)))}\\%"


# ------------------------------------------------------------------ sections
def baseline(summary, dmg, train):
    cols = {}
    units = {"cnn": "1,344", "resnet18": "3,904", "vit": "5,184"}
    for m in MODELS:
        runs = [t for t in train if t["model"] == m]
        base = sel(dmg, model=m, strategy="random", frac=0.0)
        acc, f1, conf, cw = (agg(base, k) for k in ("acc", "f1", "conf", "conf_wrong"))
        val = ms([r["best_val_acc"] for r in runs])
        mins = float(np.mean([r["train_seconds"] for r in runs]) / 60)
        summary["training"][m] = dict(
            params=runs[0]["params"], val=val, test_acc=acc[:2], f1=f1[:2], conf=conf[:2],
            conf_wrong=cw[:2], minutes=mins, best_epochs=[r["best_epoch"] for r in runs])
        cols[m] = [mc(2, f"{runs[0]['params']/1e6:.2f}"), mc(2, units[m]), pct(*val), pct(*acc[:2]),
                   pct(*f1[:2]), pct(*conf[:2]), pct(*cw[:2]), mc(2, f"{mins:.1f}")]
    labels = ["Parameters (millions)", "Maskable units (primary)", "Validation accuracy (\\%)",
              "Test accuracy (\\%)", "Test macro F1 (\\%)", "Mean confidence (\\%)",
              "Confidence on errors (\\%)", "Training time per run (min)"]
    table("baseline", "l" + PM("2.1", "1.1") * 3,
          "Quantity & " + " & ".join(mc(2, NAMES[m]) for m in MODELS),
          [[lab] + [cols[m][i] for m in MODELS] for i, lab in enumerate(labels)], sep=14)

    test = {(t["model"], t["seed"]): agg(sel(dmg, model=t["model"], train_seed=float(t["seed"]),
                                             strategy="random", frac=0.0))[0] for t in train}
    body = []
    for m in MODELS:
        if body:
            body.append("\\midrule")
        body += group(NAMES[m], [
            [str(t["seed"]), str(t["best_epoch"]), f"{100*t['best_val_acc']:.2f}",
             f"{100*test[t['model'], t['seed']]:.2f}", f"{t['train_seconds']/60:.1f}"]
            for t in train if t["model"] == m])
    table("per_seed", "l" + num("1.0") + num("2.0") + num("2.2") * 2 + num("1.1"),
          "Model & {Seed} & {Best epoch} & {Val.\\ acc.\\ (\\%)} & {Test acc.\\ (\\%)} & {Minutes}",
          body, sep=11)

    fig, ax = grid(2, 3, 3.3, sharey="row", sharex=True)
    for j, m in enumerate(MODELS):
        hs = [t["history"] for t in train if t["model"] == m]
        ep = [h["epoch"] for h in hs[0]]
        for i, kind in enumerate(("loss", "acc")):
            for split, col, label in (("train", BLUE, "Train (augmented)"),
                                      ("val", ORANGE, "Validation")):
                v = np.array([[h[f"{split}_{kind}"] for h in r] for r in hs])
                ax[i, j].plot(ep, v.mean(0), color=col, label=label)
                ax[i, j].fill_between(ep, v.min(0), v.max(0), color=col, alpha=0.2, lw=0)
        ax[0, j].set_title(NAMES[m])
        ax[1, j].set_xlabel("Epoch")
    ax[0, 0].set_ylabel("Cross-entropy loss")
    ax[1, 0].set_ylabel("Accuracy")
    legend_below(fig, ax[0, 0], 2)
    save(fig, "fig1_learning_curves")


def damage(summary, dmg):
    levels = sorted(uniq(dmg, "frac"))
    for m in MODELS:
        summary["damage"][m], summary["aurc"][m] = {}, {}
        for st in STRAT:
            rows = sel(dmg, model=m, strategy=st)
            base = agg(sel(rows, frac=0.0))[0]
            summary["aurc"][m][st] = aurc(rows)
            summary["damage"][m][st] = {}
            for f in levels:
                r = sel(rows, frac=f)
                a = agg(r)
                summary["damage"][m][st][f"{f:.1f}"] = dict(
                    acc=a[0], train_std=a[1], mask_std=a[2], retention=a[0] / base,
                    drop=base - a[0], f1=agg(r, "f1")[0], conf=agg(r, "conf")[0],
                    conf_wrong=agg(r, "conf_wrong")[0])

    d = summary["damage"]
    table("random", "l" + PM3("2.1", "1.1", "2.1") * 3,
          "Units masked & " + " & ".join(mc(3, NAMES[m]) for m in MODELS),
          [[level_name(f)] + [pct3(*(d[m]["random"][f"{f:.1f}"][k]
                                     for k in ("acc", "train_std", "mask_std"))) for m in MODELS]
           for f in levels], sep=14)

    body = []
    for m in MODELS:
        if body:
            body.append("\\midrule")
        rows = []
        for f in levels:
            v = d[m]["random"][f"{f:.1f}"]
            rows.append([level_name(f), f"{100*v['acc']:.1f}", f"{100*v['f1']:.1f}",
                         f"{v['retention']:.3f}", f"{100*v['drop']:.1f}", f"{100*v['conf']:.1f}",
                         f"{100*v['conf_wrong']:.1f}"])
        body += group(NAMES[m], rows)
    table("metrics", "ll" + num("2.1") * 2 + num("1.3") + num("2.1") * 3,
          "Model & Masked & {Acc.} & {F1} & {Retention} & {Drop} & {Conf.} & {Conf.\\ (err.)}",
          body, sep=9)

    fig, ax = plt.subplots(figsize=(4.6, 3.0), layout="constrained")
    for m in MODELS:
        x, y, ts, mstd = curve(sel(dmg, model=m, strategy="random"))
        ax.errorbar(x, y / y[0], np.hypot(ts, mstd) / y[0], color=COLOR[m], marker=MARK[m],
                    capsize=2, label=NAMES[m])
    ax.axhline(0.1 / 0.92, color=GREY, ls=":", lw=1)
    ax.text(1, 0.13, "chance level", color=GREY, fontsize=8)
    ax.set(xlabel=f"Units masked per layer ({PCT})", ylabel="Accuracy retention", ylim=(0, 1.04))
    ax.legend()
    save(fig, "fig2_retention")

    fig, ax = grid(1, 3, 2.3, sharey=True)
    for a, m in zip(ax, MODELS):
        for st, (col, mk, lab) in STRAT.items():
            x, y, ts, mstd = curve(sel(dmg, model=m, strategy=st))
            a.errorbar(x, 100 * y, 100 * np.hypot(ts, mstd), color=col, marker=mk, capsize=2,
                       label=lab)
        a.set(title=NAMES[m], xlabel=f"Units masked ({PCT})")
    ax[0].set_ylabel(f"Test accuracy ({PCT})")
    legend_below(fig, ax[0], 3)
    save(fig, "fig3_targeted")


def recalibration(summary, dmg, cal):
    """All-layer damage with stored vs recalibrated statistics, and the loss decomposition."""
    out = summary["recalibration"] = {}
    levels = sorted(uniq(cal, "frac"))
    for m in BN:
        out[m] = {}
        for st in STRAT:
            stale, fixed = (sel(cal, model=m, strategy=st, recal=float(k)) for k in (0, 1))
            a, b = per_seed(stale), per_seed(fixed)
            a0 = a[:, :1]  # original undamaged accuracy of each checkpoint
            total, mismatch = a0 - a, b - a
            residual, offset = b[:, :1] - b, a0 - b[:, :1]
            assert np.allclose(total, mismatch + residual + offset)
            d = out[m][st] = {"aurc_stale": area(a / a0, levels), "aurc_recal": area(b / a0, levels),
                              "aurc_recal_self": area(b / b[:, :1], levels), "levels": {}}
            for j, f in enumerate(levels):
                d["levels"][f"{f:.1f}"] = dict(
                    stale=ms(a[:, j]), recal=ms(b[:, j]),
                    stale_mask_std=agg(sel(stale, frac=f))[2],
                    recal_mask_std=agg(sel(fixed, frac=f))[2],
                    retention_stale=float(np.mean(a[:, j] / a0[:, 0])),
                    retention_recal=float(np.mean(b[:, j] / a0[:, 0])),
                    total_loss=float(total[:, j].mean()), mismatch=float(mismatch[:, j].mean()),
                    share=float(mismatch[:, j].mean() / total[:, j].mean()) if f else 0.0,
                    residual=float(residual[:, j].mean()), offset=float(offset[:, 0].mean()),
                    f1_stale=agg(sel(stale, frac=f), "f1")[0],
                    f1_recal=agg(sel(fixed, frac=f), "f1")[0],
                    conf_stale=agg(sel(stale, frac=f), "conf")[0],
                    conf_recal=agg(sel(fixed, frac=f), "conf")[0],
                    conf_wrong_recal=agg(sel(fixed, frac=f), "conf_wrong")[0])

    body = []
    for f in levels:
        cells = [level_name(f)]
        for m in BN:
            v = out[m]["random"]["levels"][f"{f:.1f}"]
            cells += [pct3(*v["stale"], v["stale_mask_std"]), pct3(*v["recal"], v["recal_mask_std"])]
        body.append(cells)
    table("recal_random", "l" + PM3("2.1", "1.1", "2.1") * 4,
          "& " + mc(6, "CNN") + " & " + mc(6, "ResNet-18") + " \\\\\n"
          "\\cmidrule(lr){2-7}\\cmidrule(lr){8-13}\nUnits masked & " +
          " & ".join([mc(3, "Stored"), mc(3, "Recalibrated")] * 2), body, sep=8)

    body = []
    for m in MODELS:
        rows = []
        for label, key in (("stored", "aurc_stale"), ("recalibrated", "aurc_recal")):
            if m == "vit":
                if key == "aurc_recal":
                    continue
                label, vals = "n/a (LayerNorm)", [summary["aurc"][m][s] for s in STRAT]
            else:
                vals = [out[m][s][key] for s in STRAT]
            rows.append([label] + [f"{x[0]:.3f} & {x[1]:.3f}" for x in vals])
        if body:
            body.append("\\midrule")
        body += group(NAMES[m], rows) if len(rows) > 1 else [[NAMES[m]] + rows[0]]
    table("recal_aurc", "ll" + PM("1.3", "1.3") * 3,
          "Model & BN statistics & " + " & ".join(mc(2, t) for t in ("Random", "High first", "Low first")),
          body, sep=10)

    # every strategy, level and statistics condition (appendix)
    body = []
    for m in MODELS:
        body.append(("\\midrule\n" if body else "") + mc(13, f"\\textit{{{NAMES[m]}}}", "l") + " \\\\")
        for f in levels:
            k = f"{f:.1f}"
            cells = [level_name(f)]
            cells += [pct(summary["damage"][m][s][k]["acc"], summary["damage"][m][s][k]["train_std"])
                      for s in STRAT]
            cells += ([pct(*out[m][s]["levels"][k]["recal"]) for s in STRAT] if m in BN
                      else [mc(2, "--")] * 3)
            body.append(cells)
    table("all_conditions", "l" + PM("2.1", "2.1") * 6,
          "& " + mc(6, "Stored statistics") + " & " + mc(6, "Recalibrated") + " \\\\\n"
          "\\cmidrule(lr){2-7}\\cmidrule(lr){8-13}\nMasked & " +
          " & ".join([mc(2, "Random"), mc(2, "High"), mc(2, "Low")] * 2), body, sep=5)

    body = []
    for m in BN:
        if body:
            body.append("\\midrule")
        rows = []
        for f in levels:
            v = out[m]["random"]["levels"][f"{f:.1f}"]
            rows.append([level_name(f), f"{100*v['total_loss']:.1f}",
                         f"{100*v['mismatch']:.1f}", f"{100*v['residual']:.1f}",
                         f"{100*v['offset']:.1f}", f"{100*v['share']:.0f}" if f else "{--}",
                         f"{100*v['f1_recal']:.1f}", f"{100*v['conf_recal']:.1f}",
                         f"{100*v['conf_wrong_recal']:.1f}"])
        body += group(NAMES[m], rows)
    table("decomposition", "ll" + num("2.1") + num("-2.1") + num("2.1") + num("1.1") + num("2.0")
          + num("2.1") * 3,
          "& & " + mc(5, "Lost accuracy (points)") + " & " + mc(3, "Recalibrated model (\\%)") + " \\\\\n"
          "\\cmidrule(lr){3-7}\\cmidrule(lr){8-10}\n"
          "Model & Masked & {Total} & {Removed} & {Residual} & {Offset} & {Share} & {F1} & {Conf.} & {Err.\\ conf.}",
          body, sep=7)

    fig, ax = grid(2, 3, 3.6, sharex=True, sharey=True)
    for i, m in enumerate(BN):
        for j, (st, (_, _, lab)) in enumerate(STRAT.items()):
            a = ax[i, j]
            y0 = curve(sel(cal, model=m, strategy=st, recal=0.0))[1][0]
            for k, col, mk, name in ((0, ORANGE, "s", "Stored BN statistics"),
                                     (1, BLUE, "o", "Recalibrated")):
                x, y, ts, mstd = curve(sel(cal, model=m, strategy=st, recal=float(k)))
                a.errorbar(x, y / y0, np.hypot(ts, mstd) / y0, color=col, marker=mk, capsize=2,
                           label=name)
            x, y, _, _ = curve(sel(dmg, model="vit", strategy=st))
            a.plot(x, y / y[0], color=GREY, ls="--", lw=1.1, label="ViT (different units)")
            a.set_title(f"{NAMES[m]}, {st}" + ("" if st == "random" else " first"))
            a.set_ylim(0, 1.05)
        ax[i, 0].set_ylabel("Accuracy retention")
    for a in ax[1]:
        a.set_xlabel(f"Units masked ({PCT})")
    legend_below(fig, ax[0, 0], 3)
    save(fig, "fig8_bn_recalibration")


def layers(summary, lay, lay_cal):
    """Single-layer damage, stored vs recalibrated; drops relative to the original accuracy."""
    a0 = {m: summary["training"][m]["test_acc"][0] for m in MODELS}
    fr = sorted(uniq(lay, "frac"))
    mats, stds = {}, {}
    for m in MODELS:
        for cond in ("stored", "recalibrated"):
            if cond == "recalibrated" and m == "vit":
                continue
            rows = (sel(lay, model=m) if cond == "stored"
                    else sel(lay_cal, model=m, recal=1.0))
            if cond == "recalibrated":  # the stored-statistics reruns must equal the originals
                for r in sel(lay_cal, model=m, recal=0.0):
                    o = sel(lay, model=m, train_seed=r["train_seed"], layer=r["layer"],
                            mask_seed=r["mask_seed"], frac=r["frac"])
                    assert abs(o[0]["acc"] - r["acc"]) <= 5e-4
            groups = uniq(rows, "layer")
            vals = [[agg(sel(rows, layer=g, frac=f)) for f in fr] for g in groups]
            mats[m, cond] = np.array([[100 * (a0[m] - v[0]) for v in row] for row in vals])
            stds[m, cond] = [[(100 * v[1], 100 * v[2]) for v in row] for row in vals]
            summary["layers"].setdefault(m, {})[cond] = {
                g: {f"{f:.1f}": dict(drop=float(mats[m, cond][i, j]) / 100,
                                     train_std=stds[m, cond][i][j][0] / 100,
                                     mask_std=stds[m, cond][i][j][1] / 100)
                    for j, f in enumerate(fr)} for i, g in enumerate(groups)}

    names = {m: list(summary["layers"][m]["stored"]) for m in MODELS}
    cell = lambda x: f"{x:.1f}".replace("-0.0", "0.0")
    for cond, file in (("stored", "layers_stored"), ("recalibrated", "layers_recal")):
        body = []
        for m in MODELS:
            if (m, cond) not in mats:
                continue
            if body:
                body.append("\\midrule")
            body += group(NAMES[m], [[g] + [
                f"{cell(mats[m, cond][i, j])} & {stds[m, cond][i][j][0]:.1f} & "
                f"{stds[m, cond][i][j][1]:.1f}" for j in range(len(fr))]
                for i, g in enumerate(names[m])])
        table(file, "ll" + PM3("-2.1", "2.1", "2.1") * len(fr),
              "Model & Layer & " + " & ".join(mc(3, level_name(f)) for f in fr), body, sep=4.5)

    body = []
    for m in MODELS:
        if body:
            body.append("\\midrule")
        rows = []
        for tag, i in zip(("early", "middle", "late"), REPS[m]):
            for cond in ("stored", "recalibrated"):
                if (m, cond) in mats:
                    rows.append([tag, names[m][i], cond]
                                + [cell(mats[m, cond][i, j]) for j in range(len(fr))])
        body += group(NAMES[m], rows)
    table("layers_reps", "llll" + num("2.1") * len(fr),
          "& & & & " + mc(len(fr), "Units masked in the layer") + " \\\\\n"
          f"\\cmidrule(lr){{5-{4+len(fr)}}}\n"
          "Model & Position & Layer & Statistics & " + " & ".join("{" + level_name(f) + "}" for f in fr),
          body, sep=10)

    cmap = LinearSegmentedColormap.from_list("b", ["#f2f7fe", "#84b9f3", "#257de0", "#0e3d7e"])
    fig, ax = grid(2, 3, 4.5)
    ax[1, 2].axis("off")
    for i, cond in enumerate(("stored", "recalibrated")):
        for j, m in enumerate(MODELS):
            if (m, cond) not in mats:
                continue
            a, mat = ax[i, j], mats[m, cond]
            im = a.imshow(mat, cmap=cmap, vmin=0, vmax=90, aspect="auto")
            for r in range(mat.shape[0]):
                for c in range(mat.shape[1]):
                    a.text(c, r, f"{int(round(mat[r, c]))}", ha="center", va="center",
                           fontsize=7.5, color="white" if mat[r, c] > 40 else "#191919")
            a.set_xticks(range(len(fr)), [f"{int(100*f)}" for f in fr])
            a.set_yticks(range(mat.shape[0]),
                         [BOLD(n) if k in REPS[m] else n for k, n in enumerate(names[m])])
            a.set_title(f"{NAMES[m]}, {cond}")
            a.set_xlabel(f"Units masked ({PCT})")
            a.grid(False)
            if not USETEX:
                for k in REPS[m]:
                    a.get_yticklabels()[k].set_fontweight("bold")
    cax = ax[1, 2].inset_axes([0.1, 0.1, 0.1, 0.8])
    fig.colorbar(im, cax=cax, label="Accuracy drop (points)")
    cax.grid(False)
    save(fig, "fig4_layer_heatmap")


def confidence(dmg, cal):
    fig, ax = grid(1, 3, 2.5, sharey=True)
    for a, m in zip(ax, MODELS):
        rows = sel(dmg, model=m, strategy="random")
        for key, col, mk, lab in (("acc", BLUE, "o", "Accuracy"),
                                  ("conf", ORANGE, "s", "Mean confidence"),
                                  ("conf_wrong", AQUA, "^", "Confidence on errors")):
            x, y, _, _ = curve(rows, key)
            a.plot(x, 100 * y, color=col, marker=mk, label=lab)
        if m != "vit":
            fixed = sel(cal, model=m, strategy="random", recal=1.0)
            for key, col, lab in (("acc", BLUE, "Accuracy, recalibrated"),
                                  ("conf", ORANGE, "Confidence, recalibrated")):
                x, y, _, _ = curve(fixed, key)
                a.plot(x, 100 * y, "--", color=col, label=lab)
        a.set(title=NAMES[m], xlabel=f"Units masked ({PCT})", ylim=(0, 102))
    ax[0].set_ylabel("Percent")
    legend_below(fig, ax[0], 3)
    save(fig, "fig5_confidence")


def recovery(summary, rec, cal):
    """Fine-tuning with fixed masks, compared with recalibration on the identical mask."""
    body, extra = [], []
    for m in MODELS:
        summary["recovery"][m] = {}
        ctrl = {r["train_seed"]: r for r in sel(rec, model=m, frac=0.0)}
        if body:
            body.append("\\midrule")
            extra.append("\\midrule")
        for frac in (0.0, 0.3, 0.5):
            runs = sel(rec, model=m, frac=frac)
            vals = dict(base=[r["base_acc"] for r in runs], damaged=[r["damaged_acc"] for r in runs],
                        fine_tuned=[r["recovered_acc"] for r in runs],
                        fine_tuned_f1=[r["recovered_f1"] for r in runs])
            if m in BN:  # same checkpoints and mask (seed 0), from the controlled sweep
                pick = [[sel(cal, model=m, train_seed=r["train_seed"], strategy="random",
                             mask_seed=0.0, frac=frac, recal=k)[0]["acc"] for r in runs]
                        for k in (0.0, 1.0)]
                assert np.allclose(pick[0], vals["damaged"], atol=5e-4)
                vals["recal"] = pick[1]
            if frac:
                lost = [r["base_acc"] - r["damaged_acc"] for r in runs]
                vals["share_ft"] = [(r["recovered_acc"] - r["damaged_acc"]) / l
                                    for r, l in zip(runs, lost)]
                vals["share_ft_vs_control"] = [
                    (r["recovered_acc"] - r["damaged_acc"])
                    / (ctrl[r["train_seed"]]["recovered_acc"] - r["damaged_acc"]) for r in runs]
                if m in BN:
                    vals["share_recal"] = [(c - r["damaged_acc"]) / l
                                           for c, r, l in zip(vals["recal"], runs, lost)]
            d = summary["recovery"][m][f"{frac:.1f}"] = {k: ms(v) for k, v in vals.items()}
            get = lambda k: pct(*d[k]) if k in d else mc(2, "--")
            label = "control" if frac == 0 else level_name(frac)
            body.append([NAMES[m] if frac == 0 else "", label, get("damaged"), get("recal"),
                         get("fine_tuned"), get("share_recal"), get("share_ft")])
            extra.append([NAMES[m] if frac == 0 else "", label, get("base"), get("fine_tuned_f1"),
                          get("share_ft_vs_control")])
    pair = PM("2.1", "1.1")
    table("recovery", "ll" + pair * 5,
          "& & " + mc(6, "Test accuracy (\\%)") + " & " + mc(4, "Lost accuracy regained (\\%)") + " \\\\\n"
          "\\cmidrule(lr){3-8}\\cmidrule(lr){9-12}\n"
          "Model & Damage & " + " & ".join(mc(2, t) for t in
                                           ("Damaged", "Recal.", "Fine-tuned", "Recal.", "Fine-tuned")),
          body, sep=7)
    table("recovery_extra", "ll" + pair * 3,
          "Model & Damage & " + mc(2, "Baseline (\\%)") + " & " + mc(2, "F1 (\\%)")
          + " & " + mc(2, "Regained (\\%)"), extra, sep=8)

    fig, ax = grid(1, 3, 2.3, sharey=True)
    for a, m in zip(ax, MODELS):
        for frac, col, mk in ((0.0, GREY, "o"), (0.3, BLUE, "s"), (0.5, ORANGE, "^")):
            v = 100 * np.array([r["val_curve"] for r in sel(rec, model=m, frac=frac)])
            a.errorbar(range(v.shape[1]), v.mean(0), v.std(0, ddof=1), color=col, marker=mk,
                       capsize=2, label="Undamaged control" if frac == 0 else f"{int(100*frac)}{PCT} masked")
        a.set(title=NAMES[m], xlabel="Recovery epoch")
    ax[0].set_ylabel(f"Validation accuracy ({PCT})")
    legend_below(fig, ax[0], 3)
    save(fig, "fig6_recovery")

    # decomposition (random, five masks) and recovery comparison (mask seed 0)
    fig = plt.figure(figsize=(TEXT_WIDTH, 4.6), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 0.95])
    ax = top.subplots(1, 2, sharey=True)
    order = list(summary["recalibration"]["cnn"]["random"]["levels"])
    x = np.arange(len(order))
    for a, m in zip(ax, BN):
        d = summary["recalibration"][m]["random"]["levels"]
        mism = np.array([100 * d[f]["mismatch"] for f in order])
        rest = np.array([100 * (d[f]["residual"] + d[f]["offset"]) for f in order])
        a.bar(x, rest, color=GREY, width=0.75, label="Remaining after recalibration")
        a.bar(x, mism, bottom=rest, color=ORANGE, width=0.75, edgecolor="white", lw=0.8,
              label="Removed by recalibration")
        a.set_xticks(x, [f"{int(100*float(f))}" for f in order])
        a.set(title=f"(a) {NAMES[m]}: lost accuracy" if m == "cnn" else f"(b) {NAMES[m]}: lost accuracy",
              xlabel=f"Units masked ({PCT})", ylim=(0, 100))
        a.grid(axis="x", visible=False)
    ax[0].set_ylabel("Accuracy points")
    ax[0].legend(loc="upper left", fontsize=8)
    a = bottom.subplots()
    ticks, labels = [], []
    for i, (m, frac) in enumerate((m, f) for m in BN for f in ("0.3", "0.5")):
        for k, (key, col, lab) in enumerate((("damaged", ORANGE, "Damaged, stored statistics"),
                                             ("recal", BLUE, "Recalibrated"),
                                             ("fine_tuned", AQUA, "Fine-tuned"))):
            mean, std = summary["recovery"][m][frac][key]
            a.bar(i + 0.27 * (k - 1), 100 * mean, 0.25, yerr=100 * std, capsize=2, color=col,
                  label=lab if i == 0 else None)
        ticks.append(i)
        labels.append(f"{NAMES[m]}\n{int(100*float(frac))}{PCT} masked")
    a.set_xticks(ticks, labels)
    a.set(ylabel=f"Test accuracy ({PCT})", ylim=(0, 100), title="(c) Recovery on the same mask (mask seed 0)")
    a.grid(axis="x", visible=False)
    legend_below(bottom, a, 3)
    save(fig, "fig9_decomposition_recovery")


def architecture(summary, dmg, sec, stream):
    """AURC comparison and the effect of the damage-unit definition."""
    levels = sorted(uniq(sec, "frac"))
    out = summary["secondary"]
    for name, rows in (("residual_stream", sel(sec, variant="residual_stream")),
                       ("attention_head", sel(sec, variant="attention_head")),
                       ("residual_stream_recal", sel(stream, recal=1.0))):
        d = {}
        for f in levels:
            r = sel(rows, frac=f)
            a = agg(r)
            d[f"{f:.1f}"] = dict(acc=a[0], train_std=a[1], mask_std=a[2])
            if "removed" in r[0]:
                d[f"{f:.1f}"].update(removed=int(r[0]["removed"]), total=int(r[0]["total"]))
        curves = per_seed(rows)
        if name == "residual_stream_recal":  # same denominator as the stored-statistics curve
            base = per_seed(sel(sec, variant="residual_stream"))[:, :1]
        else:
            base = curves[:, :1]
        out[name] = dict(levels=d, aurc=area(curves / base, levels))
    for r in sel(stream, recal=0.0):
        o = sel(sec, variant="residual_stream", train_seed=r["train_seed"],
                mask_seed=r["mask_seed"], frac=r["frac"])
        assert abs(o[0]["acc"] - r["acc"]) <= 5e-4

    body = []
    for f in levels:
        k = f"{f:.1f}"
        cells = [level_name(f)]
        for name in ("residual_stream", "residual_stream_recal", "attention_head"):
            v = out[name]["levels"][k]
            cells.append(pct3(v["acc"], v["train_std"], v["mask_std"]))
        heads = out["attention_head"]["levels"][k]
        cells.append(f"{heads['removed']}/{heads['total']}")
        body.append(cells)
    table("secondary", "l" + PM3("2.1", "1.1", "2.1") * 3 + "c",
          "Requested & " + " & ".join(mc(3, t) for t in
                                      ("Stream, stored", "Stream, recal.", "Attention heads"))
          + " & Heads removed", body, sep=9)

    fig, (a1, a2) = grid(2, 1, 5.4, height_ratios=[1, 1.15])
    bars = [("CNN, stored", BLUE, 0.4, [summary["aurc"]["cnn"][s] for s in STRAT]),
            ("CNN, recalibrated", BLUE, 1.0, [summary["recalibration"]["cnn"][s]["aurc_recal"] for s in STRAT]),
            ("ResNet-18, stored", ORANGE, 0.4, [summary["aurc"]["resnet18"][s] for s in STRAT]),
            ("ResNet-18, recalibrated", ORANGE, 1.0,
             [summary["recalibration"]["resnet18"][s]["aurc_recal"] for s in STRAT]),
            ("ViT", AQUA, 1.0, [summary["aurc"]["vit"][s] for s in STRAT])]
    for i, (lab, col, alpha, v) in enumerate(bars):
        a1.bar(np.arange(3) + (i - 2) * 0.17, [x[0] for x in v], 0.155, yerr=[x[1] for x in v],
               color=col, alpha=alpha, label=lab, capsize=1.5)
    a1.set_xticks(range(3), ["Random", "High-activation first", "Low-activation first"])
    a1.set(ylabel="Area under retention curve", ylim=(0, 1.25), title="(a) Primary damage units")
    a1.set_yticks(np.arange(0, 1.01, 0.2))
    a1.grid(axis="x", visible=False)
    a1.legend(ncol=3, loc="upper left", fontsize=8)

    res = sel(dmg, model="resnet18", strategy="random")
    cal = read_csv("recalibration")
    lines = [("ResNet-18 branch, stored", res, ORANGE, "-", "s"),
             ("ResNet-18 branch, recalibrated", sel(cal, model="resnet18", strategy="random", recal=1.0),
              ORANGE, "-", "o"),
             ("ResNet-18 stream, stored", sel(sec, variant="residual_stream"), ORANGE, ":", "s"),
             ("ResNet-18 stream, recalibrated", sel(stream, recal=1.0), ORANGE, ":", "o"),
             ("ViT MLP neurons", sel(dmg, model="vit", strategy="random"), AQUA, "-", "^"),
             ("ViT attention heads", sel(sec, variant="attention_head"), AQUA, "--", "^")]
    base_res = curve(res)[1][0]
    for lab, rows, col, ls, mk in lines:
        x, y, _, _ = curve(rows)
        if "heads" in lab:  # whole heads round coarsely: plot the realised fraction
            x = np.array([100 * sel(rows, frac=f / 100)[0]["removed"] / rows[0]["total"] for f in x])
        base = base_res if "ResNet" in lab else y[0]
        a2.plot(x, y / base, ls=ls, color=col, marker=mk, label=lab,
                alpha=0.55 if "stored" in lab else 1.0)
    a2.set(xlabel=f"Units actually masked per layer ({PCT})", ylabel="Accuracy retention", ylim=(0, 1.04),
           title="(b) Effect of the damage-unit definition (random masks)")
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    save(fig, "fig7_architecture")


def paper_tables(summary):
    """The four condensed tables of the manuscript."""
    out = dict(out=PAPER_TAB)
    acc = lambda m: f"{100*summary['training'][m]['test_acc'][0]:.1f} & {100*summary['training'][m]['test_acc'][1]:.1f}"
    params = lambda m: f"{summary['training'][m]['params']/1e6:.2f}"
    table("models", "l" + num("2.2") + PM("2.1", "1.1") + "l" + num("4.0"),
          "Model & {Param.\\ (M)} & " + mc(2, "Test acc.\\ (\\%)") + " & Masked unit & {Units}",
          [["CNN", params("cnn"), acc("cnn"), "convolutional channel", "1344"],
           ["ResNet-18", params("resnet18"), acc("resnet18"), "stem and branch channel", "3904"],
           ["ViT", params("vit"), acc("vit"), "MLP hidden neuron", "5184"]], sep=9, **out)

    cal = summary["recalibration"]
    body = []
    for f in (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
        k, cells = f"{f:.1f}", [level_name(f)]
        for m in BN:
            v = cal[m]["random"]["levels"][k]
            cells += [pct(*v["stale"]), pct(*v["recal"]), f"{100*v['share']:.0f}" if f else "{--}"]
        v = summary["damage"]["vit"]["random"][k]
        cells.append(pct(v["acc"], v["train_std"]))
        body.append(cells)
    one = PM("2.1", "1.1") * 2 + num("2.0")
    table("accuracy", "l" + one * 2 + PM("2.1", "1.1"),
          "& " + mc(5, "CNN") + " & " + mc(5, "ResNet-18") + " & " + mc(2, "ViT") + " \\\\\n"
          "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}\\cmidrule(lr){12-13}\nMasked & " +
          " & ".join([mc(2, "Stored"), mc(2, "Recal."), "{Share}"] * 2) + " & " + mc(2, "Acc."), body,
          sep=4.5, **out)

    three = lambda values: [f"{x:.3f}" for x in values]
    rows = [["CNN channels", "stored"] + three(summary["aurc"]["cnn"][s][0] for s in STRAT),
            ["", "recalibrated"] + three(cal["cnn"][s]["aurc_recal"][0] for s in STRAT),
            ["ResNet-18 branch channels", "stored"] + three(summary["aurc"]["resnet18"][s][0] for s in STRAT),
            ["", "recalibrated"] + three(cal["resnet18"][s]["aurc_recal"][0] for s in STRAT),
            ["ViT MLP neurons", "--"] + three(summary["aurc"]["vit"][s][0] for s in STRAT),
            "\\midrule"]
    sec = summary["secondary"]
    for label, cond, key in (("ResNet-18 residual stream", "stored", "residual_stream"),
                             ("", "recalibrated", "residual_stream_recal"),
                             ("ViT attention heads", "--", "attention_head")):
        rows.append([label, cond] + three([sec[key]["aurc"][0]]) + ["{--}", "{--}"])
    table("aurc", "ll" + num("1.3") * 3,
          "Damaged units & BN statistics & {Random} & {High first} & {Low first}", rows, sep=10, **out)

    body = []
    for m in MODELS:
        if body:
            body.append("\\midrule")
        for frac in ("0.3", "0.5"):
            d = summary["recovery"][m][frac]
            get = lambda k: pct(*d[k]) if k in d else mc(2, "--")
            body.append([NAMES[m] if frac == "0.3" else "", level_name(frac), get("damaged"), get("recal"),
                         get("fine_tuned"), get("share_recal"), get("share_ft")])
    pair = PM("2.1", "1.1")
    table("recovery", "ll" + pair * 5,
          "& & " + mc(6, "Test accuracy (\\%)") + " & " + mc(4, "Lost accuracy regained (\\%)") + " \\\\\n"
          "\\cmidrule(lr){3-8}\\cmidrule(lr){9-12}\n"
          "Model & Masked & " + " & ".join(mc(2, t) for t in
                                           ("Damaged", "Recal.", "Fine-tuned", "Recal.", "Fine-tuned")),
          body, sep=6, **out)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    SUMMARY.parent.mkdir(exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    PAPER_TAB.mkdir(parents=True, exist_ok=True)
    dmg, lay, sec, cal, lay_cal, stream = (read_csv(n) for n in (
        "damage", "layers", "secondary", "recalibration", "recalibration_layers",
        "recalibration_stream"))
    rec = json.loads((RES / "recovery.json").read_text())
    runtime = json.loads((RES / "runtime.json").read_text())
    train = [json.loads(p.read_text()) for p in sorted(RES.glob("train_*.json"))]
    summary = {k: {} for k in ("training", "damage", "aurc", "layers", "recovery", "secondary")}

    baseline(summary, dmg, train)
    damage(summary, dmg)
    recalibration(summary, dmg, cal)
    layers(summary, lay, lay_cal)
    confidence(dmg, cal)
    recovery(summary, rec, cal)
    architecture(summary, dmg, sec, stream)

    paper_tables(summary)

    summary["runtime_seconds"] = dict(
        training=sum(t["train_seconds"] for t in train),
        damage=sum(v for k, v in runtime.items() if k.startswith("damage")),
        recovery=sum(v for k, v in runtime.items() if k.startswith("recovery")))
    SUMMARY.write_text(json.dumps(summary, indent=1))
    print("results/summary.json, private/figures/ and private tables written")


if __name__ == "__main__":
    main()
