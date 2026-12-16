"""Figure 8: NR amplitudes look like draws from the amplitude prior.

For two mass-ratio bins (q in [1, 1.05] and [2.9, 3.1]) and ten modes: violins of the prior predictive of |C_lmn|,
pooled over the SXS runs of the bin (each run drawn from its own prior), and dots for the amplitude jaxqualin fits to
each run that lists the mode (Cheung et al. 2023), coloured by chi_+. Overtones have one violin per e_OT = 5, 10, 20.
The coverage (the fraction of runs inside the central 95% of their own prior) is written to <stem>.txt. PN prior.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mqnm import io
from mqnm import prior as priors
from mqnm.injection import JAXQUALIN, coverage, jaxqualin
from mqnm.plots import save
from mqnm.spectrum import Label

NAME = "fig08_prior_vs_nr"
# the jaxqualin amplitudes of the SXS aligned-spin runs ship in mqnm/data/jaxqualin/
CONFIG = dict(modes=["220", "210", "320", "330", "440", "550", "221", "211", "200", "220'"], e_ot=[5.0, 10.0, 20.0],
              n_draw=4000, seed=1, bins={"1": [1.0, 1.05], "3": [2.9, 3.1]}, prior=dict(preset="pn"))
FLOOR = -6.0  # prior draws below 10^FLOOR are clipped (odd m at equal masses and spins has zero width)


def columns(catalogue=JAXQUALIN, cfg=CONFIG):
    """Everything the figure draws, per bin: the runs, and per violin its position, width, e_OT, the pooled prior draws
    of log10 |C|, the NR points (jittered x, log10 |C|, chi_+) and the coverage. Each bin has its own random generator,
    seeded with the bin's q, used in the order of the violins."""
    runs = jaxqualin(catalogue)
    subs, ticks, x = [], [], 0.0
    for name in cfg["modes"]:
        lab = Label.parse(name)
        if lab.n > 0:
            x += 0.25
            subs += [(x + 0.36 * (j - 1), 0.34, e, lab) for j, e in enumerate(cfg["e_ot"])]
            ticks.append((x, name))
            x += 1.25
        else:
            subs.append((x, 0.8, 10.0, lab))
            ticks.append((x, name))
            x += 1.0
    bins = []
    for q, (lo, hi) in cfg["bins"].items():
        sel = [r for r in runs if lo <= r["binary"].q <= hi]
        rng = np.random.default_rng(int(q))
        cols = []
        for x0, wv, e, lab in subs:
            pr = priors.get(cfg["prior"]["preset"], e_ot=e)
            s = np.array([pr.width(lab, r["binary"]) for r in sel])
            pool = (s[:, None] * np.sqrt(rng.exponential(size=(len(sel), cfg["n_draw"] // len(sel) + 1)))).ravel()
            listed = [r for r in sel if lab in r["C"]]
            pts = np.array([(np.log10(abs(r["C"][lab])), r["binary"].chi_plus) for r in listed]).reshape(-1, 2)
            jit = x0 + rng.uniform(-0.27, 0.27, len(pts)) * wv
            cols.append(dict(x=x0, width=wv, e_ot=e, label=lab, prior=np.log10(np.clip(pool, 10 ** FLOOR, None)),
                             nr=np.column_stack([jit, pts]), coverage=coverage(sel, lab, pr)))
        bins.append(dict(q=int(q), lo=lo, hi=hi, runs=len(sel), cols=cols))
    return bins, ticks


def coverage_table(bins) -> str:
    rows = ["q bin, mode, e_OT, runs in bin, runs listing the mode, fraction inside the central 95% of own prior"]
    for b in bins:
        rows += [f"{b['q']} {str(c['label']):5s} {c['e_ot']:4.0f} {b['runs']:3d} {c['coverage'][0]:3d} "
                 f"{c['coverage'][1]:.3f}" for c in b["cols"] if c["coverage"][0]]
    return "\n".join(rows) + "\n"


def compute(stem, catalogue=JAXQUALIN):
    """columns() -> <stem>.npz: arrays prior_<b>_<c> and nr_<b>_<c> per bin b and violin c, the rest in the record."""
    bins, ticks = columns(catalogue)
    arrays = {f"{k}_{i}_{j}": c[k] for i, b in enumerate(bins) for j, c in enumerate(b["cols"]) for k in ("prior", "nr")}
    meta = dict(ticks=ticks, bins=[dict({k: v for k, v in b.items() if k != "cols"}, cols=[
        dict(x=c["x"], width=c["width"], e_ot=c["e_ot"], label=str(c["label"]), coverage=list(c["coverage"]))
        for c in b["cols"]]) for b in bins])
    return io.save(stem, arrays, meta, CONFIG, sources=[catalogue])


def read(data):
    """The columns() structure back from a compute() file."""
    z, meta = io.load(data)
    bins = [dict(b, cols=[dict(c, label=Label.parse(c["label"]), prior=z[f"prior_{i}_{j}"], nr=z[f"nr_{i}_{j}"])
                          for j, c in enumerate(b["cols"])]) for i, b in enumerate(meta["bins"])]
    return bins, [tuple(t) for t in meta["ticks"]]


def plot(data, out):
    bins, ticks = read(data)
    Path(f"{out}.txt").write_text(coverage_table(bins))
    ecol = {5.0: "C2", 10.0: "C4", 20.0: "C1"}
    fig, axes = plt.subplots(2, 1, sharex=True, sharey=True, layout="constrained", figsize=(12, 7))
    for ax, b, t in zip(axes, bins, "ab"):
        for c in b["cols"]:
            col = ecol[c["e_ot"]] if c["label"].n > 0 else "C0"
            v = ax.violinplot([c["prior"]], positions=[c["x"]], widths=c["width"], showextrema=False)
            for body in v["bodies"]:
                body.set_facecolor(col), body.set_alpha(0.3), body.set_edgecolor(col)
            ax.plot([c["x"] - c["width"] / 2, c["x"] + c["width"] / 2], [np.median(c["prior"])] * 2, color=col)
            sc = ax.scatter(c["nr"][:, 0], c["nr"][:, 1], c=c["nr"][:, 2], cmap="coolwarm", vmin=-1, vmax=1, s=5,
                            zorder=3)
        ax.set(ylim=(-5, 2), ylabel=r"$\log_{10}|C_{\ell m n}|$")
        ax.set_title(f"({t}) $q \\in [{b['lo']:g}, {b['hi']:g}]$, {b['runs']} runs", loc="left")
    axes[1].set_xticks([x for x, _ in ticks], [f"${n}$" for _, n in ticks])
    axes[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ecol[e], alpha=0.4) for e in ecol],
                   labels=[rf"$e_{{\rm OT}} = {e:g}$" for e in ecol], loc="upper left", ncol=3)
    fig.colorbar(sc, ax=axes, label=r"$\chi_+$ of the run", shrink=0.8)
    save(fig, out)
    plt.close(fig)
    return out
