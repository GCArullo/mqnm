"""Figure 9: the rho_220 at which each mode is detected under the three amplitude priors (PN, PennState, jaxqualin).

ET-D, t0 = 10 M_f, Bayes criterion (E_d[ln B] >= 3). One panel per source (equal masses with chi_f = 0.7; q = 2 with
chi_f = 0.95); one row per prior for every mode that enters below RMAX under at least one prior, modes in order of
their earliest entry.
"""

import matplotlib.pyplot as plt
import numpy as np

from mqnm import io
from mqnm.forecast import forecast
from mqnm.plots import save
from mqnm.runs import binary_from

NAME = "fig09_prior_comparison"
CONFIG = dict(network=["ET-D"], criteria=["loo"], prior=dict(preset=["pn", "ps", "jaxqualin"]),
              source=[dict(label="q = 1, chi_f = 0.7", q=1.0, chi_f=0.7),
                      dict(label="q = 2, chi_f = 0.95", q=2.0, chi_f=0.95)])
PRIORS = {"pn": "PN", "ps": "PS", "jaxqualin": "jaxqualin"}
RMAX = 1000


def compute(stem):
    """entry_<i> (one row per prior, in PRIORS order) and widths_<i> for source i."""
    arrays, rows = {}, []
    for i, src in enumerate(CONFIG["source"]):
        b = binary_from({k: v for k, v in src.items() if k != "label"})
        fcs = [forecast(b, CONFIG["network"], prior=p, criteria=tuple(CONFIG["criteria"])) for p in PRIORS]
        arrays[f"entry_{i}"] = np.array([fc.entry["loo"] for fc in fcs])
        arrays[f"widths_{i}"] = np.array([fc.widths for fc in fcs])
        rows.append(dict(src, chi1=b.chi1, chi2=b.chi2))
        for p, fc in zip(PRIORS, fcs):
            print(src["label"], p, "first entries:", ", ".join(f"{lab} {r:.0f}" for lab, r in fc.order()[:8]),
                  flush=True)
    arrays["labels"] = np.array([str(x) for x in fcs[0].labels])
    return io.save(stem, arrays, dict(rows=rows, priors=list(PRIORS)), CONFIG)


def modes(entry, rmax=RMAX):
    """indices of the modes that enter below rmax under some prior, by earliest entry."""
    first = entry.min(axis=0)
    return [j for j in np.argsort(first, kind="stable") if first[j] <= rmax]


COLORS = {"pn": "#c0394b", "ps": "#3a6ea5", "jaxqualin": "#c08a3e"}  # the Fig. 1 flowchart's red, blue, ochre
XLIM = (2.0, RMAX)


def plot(data, out):
    """The flowchart's ladder: one group of rows per mode (in order of earliest entry), one thin row per prior with
    a dot at the entry rho_220 and a faint bar from there to the right edge; no row where the mode enters above
    RMAX under that prior."""
    z, meta = io.load(data)
    labels = [str(x) for x in z["labels"]]
    groups = [modes(z[f"entry_{i}"]) for i in range(len(meta["rows"]))]
    fig, axes = plt.subplots(len(groups), 1, figsize=(7.0, 0.9 + 0.068 * 3 * sum(map(len, groups))),
                             layout="constrained", sharex=True,
                             gridspec_kw={"height_ratios": [len(g) + 0.8 for g in groups]})
    for i, (ax, idx, src) in enumerate(zip(np.atleast_1d(axes), groups, meta["rows"])):
        e = z[f"entry_{i}"]
        for g, j in enumerate(idx):
            first = e[:, j].min()
            for k, name in enumerate(meta["priors"]):
                y, r = g + (k - 1) * 0.27, e[k, j]
                if r > RMAX:
                    continue
                ax.plot([r, XLIM[1]], [y, y], color=COLORS[name], alpha=0.3, lw=1.9, solid_capstyle="butt")
                ax.plot(r, y, "o", color=COLORS[name], ms=2.8, mew=0)
            ax.text(first / 1.12, g, labels[j], ha="right", va="center", fontsize=7)
        for x in (10, 100, 1000):
            ax.axvline(x, color="0.82", lw=0.6, zorder=0)
        ax.set(xscale="log", xlim=XLIM, ylim=(len(idx) - 0.5, -0.5), yticks=[])
        for side in ("left", "right", "top"):
            ax.spines[side].set_visible(False)
        ax.set_title(rf"({'ab'[i]}) $(q,\,\chi_f) = ({src['q']:g},\,{src['chi_f']:g})$", loc="left",
                     color="0.3", fontsize=8)
    fig.legend(handles=[plt.Line2D([], [], color=COLORS[n], marker="o", ms=2.8, lw=1.9, label=PRIORS[n])
                        for n in meta["priors"]], loc="outside upper right", ncol=3, frameon=False,
               handlelength=1.6)
    ax = axes[-1]
    ax.set_xticks([3, 10, 30, 100, 300, 1000], ["3", "10", "30", "100", "300", "1000"])
    ax.set_xlabel(r"$\rho_{220}$")
    save(fig, out)
    plt.close(fig)
    return out
