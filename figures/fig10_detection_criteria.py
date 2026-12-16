"""Figure 10: the three detection criteria compared.

For seven modes, the rho_220 at which each passes the information criterion (I >= 2 bits), the Bayes criterion
(E_d[ln B] >= 3) and the amplitude criterion (zero excluded at 3 sigma with probability >= 1/2). Source: q = 3,
remnant spin chi_f = 0.95 from equal aligned spins, ET-D, iota = 0.78, M_f = 68.1 Msun in the detector frame,
t0 = 10 M_f, PN prior, e_OT = 10. Modes are ordered by their Bayes-criterion entry.
"""

import matplotlib.pyplot as plt
import numpy as np

from mqnm.plots import save
from mqnm.runs import load, sweep

NAME = "fig10_detection_criteria"
CONFIG = dict(network=["ET-D"], criteria=["loo", "bits", "exclude"], source=[dict(q=3.0, chi_f=0.95)])
MODES = ("220", "221", "330", "210", "440", "331", "200")
RMAX = 5000
CRITERIA = {"bits": r"$I = 2$ bits", "loo": r"$\ln B = 3$", "exclude": r"$A \neq 0$ ($3\sigma$)"}


def compute(stem):
    return sweep(CONFIG, stem)


def plot(data, out):
    (_, fc), = load(data)
    names = [str(x) for x in fc.labels]
    idx = sorted((names.index(m) for m in MODES), key=lambda j: fc.entry["loo"][j])
    fig, ax = plt.subplots(layout="constrained", figsize=(5, 4))
    for i, (k, lab) in enumerate(CRITERIA.items()):
        ax.bar(np.arange(len(idx)) + (i - 1) * 0.26, [fc.entry[k][j] - 1 for j in idx], 0.26, bottom=1, label=lab)
    ax.set_xticks(range(len(idx)), [f"${names[j]}$" for j in idx])
    ax.set(yscale="log", ylim=(1, RMAX), ylabel=r"entry $\rho_{220}$")
    ax.legend(loc="upper left")
    save(fig, out)
    plt.close(fig)
    return out
