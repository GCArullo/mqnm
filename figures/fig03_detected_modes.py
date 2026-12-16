"""Figure 3: which modes are detected, and at what rho_220.

One row per source, one column per overtone index n = 0, 1, 2. Each cell is a prograde mode (l, m, n), coloured by
the rho_220 at which it passes the Bayes criterion E_d[ln B] >= 3. Hatched cells have zero prior width (odd m for
equal masses and equal spins); empty cells enter only above rho_220 = 10^4. ET-D, t0 = 10 M_f, PN prior, e_OT = 10.
"""

from mqnm.plots import mode_diagram
from mqnm.runs import load, sweep

NAME = "fig03_detected_modes"
CONFIG = dict(network=["ET-D"], criteria=["loo"], prior=dict(preset="pn", e_ot=10.0),
              source=[dict(label="equal mass", q=1.0, chi_f=0.7),
                      dict(label="unequal mass, rapid remnant", q=2.0, chi_f=0.95)])
RHO_MAX = 1e4


def compute(stem):
    return sweep(CONFIG, stem)


def plot(data, out):
    mode_diagram([fc for _, fc in load(data)], rho_max=RHO_MAX, path=str(out), show=False)
    return out
