"""Figure 6: what the detected channel pairs are made of.

The channels are the singular vectors of the whitened, prior-weighted design (paper Sec. III C). One bar per channel
pair detected at the source's own rho_220 (pair E_d[ln B] >= 3), split into the share f_{X,K} of each mode: colour
for l, lighter shades for lower m, hatching for the overtone index n. The pair SNR is on the right. Two sources seen by ET-D, one panel each, stacked in the order of CONFIG: (a) a
vanilla equal-mass merger, q = 1 with equal spins giving chi_f = 0.7; (b) q = 3, chi1 = chi2 = 0.9. Both have
source-frame mass 65.8 Msun; the distances (367.2 and 440 Mpc) give the same rho_220 = 378. t0 = 10 M_f, PN prior,
e_OT = 10.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

from mqnm.plots import save
from mqnm.runs import channels, load_channels

NAME = "fig06_channels"
# mass: source-frame total mass in Msun; z, or distance in Mpc
CONFIG = dict(source=[dict(label=r"$q = 1$, $\chi_f = 0.7$", network="ET-D", q=1.0, chi_f=0.7, mass=65.8,
                           distance=367.2),
                      dict(label=r"$q = 3$, $\chi_{1,2} = 0.9$", network="ET-D", q=3.0, chi=0.9, mass=65.8,
                           distance=440.0)])
HATCH = {0: "", 1: "...", 2: "+++", 3: "////", 4: "xx", 5: "oo", 6: "--", 7: "**"}
M_STEP = 0.21    # white mixed into the l colour per step of l - m; l - m >= 4 share the lightest shade
MIN_SHARE = 1e-4  # shares below this are not drawn


def compute(stem):
    return channels(CONFIG, stem)


def shade(color, l, m):
    w = M_STEP * min(l - m, 4)
    return tuple(w + (1 - w) * x for x in to_rgb(color))


def ink(rgb):
    """A hatch colour that stays visible on this face colour."""
    return "white" if 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2] < 0.55 else "0.1"


def bars(ax, shares, labels, colors, height=0.8):
    """Stacked horizontal bars, one per row of shares (rows, modes), modes ordered by (l, -m, n). A mirror mode is drawn
    like its prograde partner."""
    order = sorted(range(len(labels)), key=lambda j: (labels[j].l, -labels[j].m, labels[j].n, labels[j].mirror))
    for k, row in enumerate(shares):
        left = 0.0
        for j in order:
            f, lab = row[j], labels[j]
            if f >= MIN_SHARE:
                face = shade(colors[lab.l], lab.l, lab.m)
                ax.barh(k, f, left=left, height=height, color=face, edgecolor="white", linewidth=0.3)
                if lab.n:
                    ax.barh(k, f, left=left, height=height, color="none", hatch=HATCH[lab.n], edgecolor=ink(face),
                            linewidth=0)
            left += f
    ax.set(xlim=(0, 1), ylim=(len(shares) - 0.4, -0.6))
    ax.set_yticks(range(len(shares)), [str(k + 1) for k in range(len(shares))])


def legend_handles(shares, labels, colors, cut=1e-2):
    used = [labels[j] for j in range(len(labels)) if np.any(shares[:, j] > cut)]
    h = [Patch(facecolor=colors[l], label=rf"$\ell = {l}$") for l in sorted({x.l for x in used})]
    rel = {True: "=", False: r"\leq"}
    h += [Patch(facecolor=shade("0", 2 + d, 2), label=r"$m = \ell$" if d == 0 else
                rf"$m {rel[d < 4]} \ell - {d}$") for d in sorted({min(x.l - x.m, 4) for x in used})]
    h += [Patch(facecolor="white", edgecolor="0.1", hatch=HATCH[n], label=rf"$n = {n}$") for n in sorted({x.n for x in used})]
    return h


def plot(data, out, pairs=True):
    colors = {l: f"C{i}" for i, l in enumerate(range(2, 10))}
    rows = []
    for p, snr, shares in load_channels(data):
        if pairs:
            snr, shares = np.hypot(snr[0::2], snr[1::2]), 0.5 * (shares[0::2] + shares[1::2])
        rows.append((p, snr, shares))
    sizes = [len(sh) for _, _, sh in rows]
    fig, axes = plt.subplots(len(rows), 1, layout="constrained", sharex=True, squeeze=False,
                             figsize=(6, 1.6 + 0.6 * len(rows) + 0.25 * sum(sizes)),
                             gridspec_kw=dict(height_ratios=[n + 1.5 for n in sizes]))
    for k, (ax, (p, snr, shares)) in enumerate(zip(axes[:, 0], rows)):
        bars(ax, shares, p["labels"], colors)
        tag = f"({chr(97 + k)}) " if len(rows) > 1 else ""
        ax.set(ylabel="channel pair" if pairs else "channel",
               title=rf"{tag}{p['label']}, $\rho_{{220}} = {p['rho_220']:.0f}$")
        sec = ax.secondary_yaxis("right")
        sec.set_yticks(range(len(snr)), [f"{s:.3g}" for s in snr])
        sec.set_ylabel("pair SNR" if pairs else "channel SNR")
    ax.set_xlabel("share of each mode")
    labels = rows[0][0]["labels"]
    every = np.vstack([sh for _, _, sh in rows])
    fig.legend(handles=legend_handles(every, labels, colors), ncol=4, fontsize=7, loc="outside lower center",
               frameon=False)
    save(fig, str(out))
    plt.close(fig)
    return str(out)
