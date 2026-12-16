"""Figure 4: how many modes are detected across binaries, at rho_220 = 500.

Number of modes with E_d[ln B] >= 3 over mass ratio q and equal aligned spins chi1 = chi2, one panel per inclination
(pi/4 above, pi/2 below). ET-D, t0 = 10 M_f, PN prior, e_OT = 10. The sweep covers -0.8 <= chi <= 0.95; the figure shows the
non-negative spins (CHI_MIN). plot(..., chi_min=-1) shows the whole grid, where grey cells have a remnant spin opposite
to the orbital angular momentum, outside the model.
"""

import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm

from mqnm.plots import save
from mqnm.runs import load, sweep

NAME = "fig04_binary_parameters"
CONFIG = dict(network=["ET-D"], criteria=["loo"], settings=dict(iota=[math.pi / 4, math.pi / 2]),
              source=[dict(q={"logspace": [0, 1, 15]}, chi={"linspace": [-0.8, 0.95, 15]})])
RHO = 500
CHI_MIN = 0.0
IOTA_LABELS = {math.pi / 4: r"$\iota = \pi/4$", math.pi / 2: r"$\iota = \pi/2$"}

def compute(stem):
    return sweep(CONFIG, stem)


def counts(data, rho=RHO, chi_min=-1.0):
    """{iota: (q, chi, count)}, count of shape (n_q, n_chi), for chi >= chi_min; -1 where the remnant spin is
    negative."""
    rows = load(data)
    out = {}
    for iota in sorted({p["settings"]["iota"] for p, _ in rows}):
        sel = [(p, fc) for p, fc in rows if p["settings"]["iota"] == iota]
        q = np.unique([p["source"]["q"] for p, _ in sel])
        chi = np.unique([p["source"]["chi"] for p, _ in sel])
        loo = np.array([fc.entry["loo"] for _, fc in sel]).reshape(len(q), len(chi), -1)
        bad = np.isnan(loo).all(-1)
        n = np.where(bad, -1, (np.nan_to_num(loo, nan=np.inf) <= rho).sum(-1))
        keep = chi >= chi_min
        out[iota] = q, chi[keep], n[:, keep]
    return out


def plot(data, out, chi_min=CHI_MIN):
    panels = counts(data, chi_min=chi_min)
    lo = min(int(n[n >= 0].min()) for _, _, n in panels.values())
    hi = max(int(n.max()) for _, _, n in panels.values())
    cmap = plt.get_cmap("viridis").with_extremes(bad="0.85")
    norm = BoundaryNorm(np.arange(lo - 0.5, hi + 1.5), cmap.N)
    n_chi = len(next(iter(panels.values()))[1])
    fig, axes = plt.subplots(len(panels), 1, sharex=True, layout="constrained",
                             figsize=(6.4, 1.0 + len(panels) * min(0.4 * n_chi, 4.0)))
    for ax, (iota, (q, chi, n)) in zip(axes, panels.items()):
        im = ax.pcolormesh(q, chi, np.ma.masked_less(n, 0).T, shading="nearest", cmap=cmap, norm=norm,
                           rasterized=True)
        for (a, b), v in np.ndenumerate(n):
            if v >= 0:
                ax.text(q[a], chi[b], f"{v:d}", ha="center", va="center", fontsize=6,
                        color="white" if v < lo + 0.5 * (hi - lo) else "black")
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 3, 5, 10], ["1", "2", "3", "5", "10"])
        ax.minorticks_off()
        ax.set_ylabel(r"$\chi_1 = \chi_2$")
        ax.set_title(IOTA_LABELS.get(iota, rf"$\iota = {iota:.2f}$"))
    axes[-1].set_xlabel(r"$q$")
    fig.colorbar(im, ax=axes, ticks=np.arange(lo, hi + 1, 1 if hi - lo <= 12 else 2), label="detected modes")
    save(fig, out)
    plt.close(fig)
    return out
