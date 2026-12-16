"""Figure 5: the number of detected modes grows as the logarithm of rho_220.

Modes with E_d[ln B] >= 3 against rho_220, one panel per start time t0 = 5, 10, 20 M_f; colour by source, line style
by the overtone scale e_OT = 5, 10, 20. The thin line is a fit N = b ln(rho_220 / rho_0) to the e_OT = 10 curve over
[rho_0, 5000], with rho_0 = 0.9 times the first entry; the fitted values are written to <stem>.fits.txt. The vertical
line marks rho_220 = 342, a GW250114-like event in ET-D. ET-D, PN prior.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from mqnm.plots import save
from mqnm.runs import load, sweep

NAME = "fig05_snr_scaling"
CONFIG = dict(network=["ET-D"], criteria=["loo"], settings=dict(t0=[5.0, 10.0, 20.0]),
              prior=dict(preset="pn", e_ot=[5.0, 10.0, 20.0]),
              source=[dict(label=r"$q = 1$, $\chi_f = 0.69$", q=1.0),
                      dict(label=r"$q = 3$, $\chi_f = 0.95$", q=3.0, chi_f=0.95)])
LS = {5.0: "--", 10.0: "-", 20.0: ":"}
RHO = np.logspace(0, np.log10(5000), 2000)


def ln_fit(entries):
    """(rho_0, b, rms) of N = b ln(rho/rho_0)."""
    rho0 = 0.9 * np.min(entries)
    r = RHO[RHO >= rho0]
    n, L = np.sum(entries[:, None] <= r, axis=0), np.log(r / rho0)
    b = n @ L / (L @ L)
    return rho0, b, np.sqrt(np.mean((b * L - n) ** 2))


def compute(stem):
    return sweep(CONFIG, stem)


def plot(data, out, rho_fid=342.0):
    rows = load(data)
    sources = list(dict.fromkeys(p["label"] for p, _ in rows))
    t0s = sorted({p["settings"]["t0"] for p, _ in rows})
    fig, axes = plt.subplots(1, len(t0s), sharey=True, layout="constrained", figsize=(4 * len(t0s), 3.5))
    fits = []
    for ax, t0 in zip(axes, t0s):
        for i, src in enumerate(sources):
            for p, fc in rows:
                if p["label"] != src or p["settings"]["t0"] != t0:
                    continue
                e = p["prior"]["e_ot"]
                ax.step(RHO, fc.count(RHO), where="post", color=f"C{i}", ls=LS[e])
                if e == 10:
                    rho0, b, rms = ln_fit(fc.entry["loo"])
                    fits.append(f"{src}, t0 = {t0:g}: b = {b:.3f}, rho_0 = {rho0:.2f}, rms = {rms:.2f}")
                    r = RHO[RHO >= rho0]
                    ax.plot(r, b * np.log(r / rho0), color="0.5", lw=0.8, zorder=0)
        ax.axvline(rho_fid, color="0.8", lw=0.8, zorder=0)
        ax.set(xscale="log", xlim=(1, 5000), ylim=(0, 25), xlabel=r"$\rho_{220}$", title=f"$t_0 = {t0:g}\\,M$")
    axes[0].set_ylabel("detected modes")
    handles = ([Line2D([], [], color=f"C{i}") for i in range(len(sources))]
               + [Line2D([], [], color="k", ls=s) for s in LS.values()] + [Line2D([], [], color="0.5", lw=0.8)])
    labels = sources + [rf"$e_{{\rm OT}} = {e:g}$" for e in LS] + [r"$\propto \ln \rho_{220}$"]
    axes[0].legend(handles, labels, loc="upper left")
    save(fig, out)
    plt.close(fig)
    open(f"{out}.fits.txt", "w").write("\n".join(fits) + "\n")
    return out
