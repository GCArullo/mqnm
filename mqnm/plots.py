"""Plots with matplotlib's defaults: the mode diagram (paper Fig. 3; Forecast.plot) and save()."""

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle


def save(fig, stem):
    """Write <stem>.pdf and <stem>.png."""
    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=200)


def _fmt(r):
    """A short label for an entry rho_220: 140, 2.6k, 84k."""
    return f"{r:.0f}" if r < 1e3 else f"{r / 1e3:.1f}k" if r < 1e4 else f"{r / 1e3:.0f}k"


def mode_diagram(forecasts, criterion="loo", n_max=2, rho_max=1e6, path=None, show=True):
    """The rho_220 at which each prograde mode (l, m, n) is detected: one row per forecast, one column per overtone
    index n, one cell per (l, m). Hatched cells have zero prior width (odd m for equal masses and equal spins); empty
    cells enter only above rho_max."""
    norm, cmap = LogNorm(1, rho_max), plt.get_cmap("viridis")
    fig, axes = plt.subplots(len(forecasts), n_max + 1, sharex=True, sharey=True, squeeze=False, layout="constrained",
                             figsize=(3.2 * (n_max + 1) + 1, 3 * len(forecasts)))
    for row, fc in zip(axes, forecasts):
        idx = {tuple(lab): j for j, lab in enumerate(fc.labels)}
        l_max = max(lab[0] for lab in fc.labels)
        for n, ax in enumerate(row):
            for l in range(2, l_max + 1):
                for m in range(l + 1):
                    j = idx[(l, m, n, False)]
                    r, cell = fc.entry[criterion][j], dict(xy=(l - 0.5, m - 0.5), width=1, height=1, lw=0.5)
                    if fc.widths[j] == 0:
                        ax.add_patch(Rectangle(**cell, fc="none", ec="0.6", hatch="////"))
                    elif r <= rho_max:
                        c = cmap(norm(max(r, 1.0)))
                        ax.add_patch(Rectangle(**cell, fc=c, ec="0.35"))
                        dark = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2] < 0.5
                        ax.text(l, m, _fmt(r), ha="center", va="center", fontsize=6, color="white" if dark else "black")
                    else:
                        ax.add_patch(Rectangle(**cell, fc="none", ec="0.6"))
            ax.set(xlim=(1.5, l_max + 0.5), ylim=(-0.5, l_max + 0.5), xticks=range(2, l_max + 1),
                   yticks=range(l_max + 1), title=f"$n = {n}$")
        b = fc.inputs.get("binary", {})
        spins = (f"$\\chi_f = {b['chi_f']:g}$" if "chi_f" in b
                 else f"$\\chi_1 = {b.get('chi1', 0):g}$, $\\chi_2 = {b.get('chi2', 0):g}$")
        if b:
            row[0].text(1.75, l_max + 0.2, f"$q = {b['q']:g}$\n{spins}", ha="left", va="top")
    for ax in axes[-1]:
        ax.set_xlabel(r"$\ell$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$m$")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, aspect=50)
    cb.set_label(rf"$\rho_{{220}}$ at which the mode is detected ({criterion})")
    if path:
        save(fig, path)
    if show:
        plt.show()
    return fig
