"""Figure 7: how many events per year show k or more detected modes, per detector.

Outline: events detected (network SNR >= 8). Shaded: ringdown events (SNR >= 8 both before and after the merger, the
selection of the LVK pSEOBNR analysis). Markers: ringdown events with at least 2, 3, 4, 5 and 10 modes passing
E_d[ln B] >= 3 at their own rho_220, with the 5-95% range of the count in one year. Ground-based detectors (A+, ET,
CE 40 km) see the GWTC-5 population; LISA the three massive black hole models of Klein et al. 2016. t0 = 10 M_f by
default (the data also hold 5 and 20 M_f), PN prior, e_OT = 10. A table of all counts is written to <stem>.md.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import poisson

from mqnm import io
from mqnm.plots import save
from mqnm.population import table
from mqnm.runs import population_chunk, population_merge

NAME = "fig07_population_forecast"
# Ground: the packaged event pools (A+, ET, CE 40 km; main pool plus a loud pool above its SNR cut) reweighted to
# n_draws draws of the GWTC-5 Madau-Dickinson hyperposterior; LISA: the merger lists of the three Klein et al. 2016
# models (arXiv:1511.05581), one fixed weight per event per year. Pools: mqnm/data/populations/ (README there).
CONFIG = dict(population=dict(pools=["Aplus", "ET", "CE40km", "LISA_popIII", "LISA_Q3-d", "LISA_Q3-nod"],
                              hyper="gwtc5_md", years=1.0, n_draws=500),
              settings=dict(t0=[5.0, 10.0, 20.0]), prior=dict(preset="pn"))
# chunks per pool: about 1000 ground events (1-2 s each) or 500 LISA events (about 5 s each), each under an hour
N_CHUNKS = {"Aplus": 10, "ET": 19, "CE40km": 19, "Aplus_loud": 6, "ET_loud": 12, "CE40km_loud": 13,
            "LISA_popIII": 3, "LISA_Q3-d": 6, "LISA_Q3-nod": 6}


def chunks():
    return [(pool, i, n) for pool, n in N_CHUNKS.items() for i in range(n)]


def compute_chunk(i, run_dir):
    pool, k, n = chunks()[i]
    return population_chunk(CONFIG, pool, (k, n), run_dir)


def merge(run_dir, stem):
    return population_merge(CONFIG, run_dir, stem)


CUT, KS, YMIN, YMAX = "pseob8", (2, 3, 4, 5, 10), 0.1, 1e6
COLS = [("Aplus", "A+"), ("ET", "ET"), ("CE40km", "CE 40 km"),
        ("LISA_popIII", "popIII"), ("LISA_Q3-d", "Q3-d"), ("LISA_Q3-nod", "Q3-nod")]


def per_year(d, years):
    """(mean, 5%, 95%) of the count in one year (a run of another length: Poisson at the yearly mean)."""
    if years == 1:
        return d["mean"], d["counts_90"][0], d["counts_90"][2]
    lam = d["mean"] / years
    return lam, poisson.ppf(0.05, lam), poisson.ppf(0.95, lam)


def rows(results):
    return {n: dict(det=per_year(r["none"]["detections"], r["years"]), rd=per_year(r[CUT]["detections"], r["years"]),
                    k={k: per_year(r[CUT]["n_ge_k"][str(k)], r["years"]) for k in KS})
            for n, r in results.items()}


def plot(data, out, t0=10.0):
    results = io.load(data)[1]["results"][f"{t0:g}"]
    Path(f"{out}.md").write_text(f"t0 = {t0:g} M\n\n" + "\n\n".join(f"### cut: {c}\n\n" + table(results, c)
                                                                    for c in ("none", CUT)) + "\n")
    R = rows(results)
    fig, ax = plt.subplots(layout="constrained", figsize=(9, 4))
    w, offs, labelled = 0.8, np.linspace(-0.3, 0.3, len(KS)), set()
    for x, (name, _) in enumerate(COLS):
        r = R[name]
        ax.bar(x, r["rd"][0] - YMIN, w, bottom=YMIN, color="0.85", label="ringdown SNR > 8" if x == 0 else None)
        ax.bar(x, r["det"][0] - YMIN, w, bottom=YMIN, fill=False, edgecolor="k", label="detected" if x == 0 else None)
        for i, k in enumerate(KS):
            m, lo, hi = r["k"][k]
            if m >= YMIN:
                ax.errorbar(x + offs[i], m, yerr=[[m - max(lo, YMIN)], [max(hi - m, 0)]], color=f"C{i}",
                            marker="sD^ov"[i], ms=4, capsize=1.5,
                            label=None if k in labelled else rf"$\geq {k}$ modes")
                labelled.add(k)
    ax.axvline(2.5, color="k", lw=0.7)
    ax.text(0.01, 0.97, "ground (GWTC-5)", transform=ax.transAxes, va="top")
    ax.text(2.6, YMAX / 1.6, "LISA (Klein+16)", va="top")
    ax.set(yscale="log", ylim=(YMIN, YMAX), xlim=(-0.6, len(COLS) - 0.4), ylabel="events per year")
    ax.set_xticks(range(len(COLS)), [lab for _, lab in COLS])
    ax.legend(loc="upper right", ncol=2, fontsize=8)
    save(fig, out)
    plt.close(fig)
    return out
