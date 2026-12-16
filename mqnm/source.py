"""The binary: aligned-spin component masses and spins, its remnant (UIB2016) and the orbital velocity at the peak."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.optimize import brentq

# UIB2016 remnant fits, Jimenez-Forteza et al. arXiv:1611.00332v2 (ancillary FinalStateUIB2016.py, full precision)
SPIN_PADE = dict(a20=5.24, a30=1.3, a50=2.88, b10=-0.194, b20=0.0851, b30=0.00954, b50=-0.579)  # Eqs. (7), (8)
SPIN = dict(a2=3.8326341618708577, a3=-9.487364155598392, a5=2.5134875145648374, b1=1.0009563702914628,
            b2=0.7877509372255369, b3=0.6540138407185817, b5=0.8396665722805308, f21=8.77367320110712,
            f31=22.830033250479833, f50=1.8804718791591157, f11=4.409160174224525, f52=0.0,
            d10=0.3223660562764661, d11=9.332575956437443, d20=-0.059808322561702126, d30=2.3170397514509933,
            d31=-3.2624649875884852, f12=0.5118334706832706, f22=-32.060648277652994, f32=-153.83722669033995,
            f51=-4.770246856212403)
ERAD_PADE = dict(b10=0.346, b20=0.211, b30=0.128, b50=-0.212)  # Eq. (22)
ERAD = dict(a2=0.5609904135313374, a3=-0.84667563764404, a4=3.145145224278187, b1=-0.2091189048177395,
            b2=-0.19709136361080587, b3=-0.1588185739358418, b5=2.9852925538232014, f20=4.271313308472851,
            f30=31.08987570280556, f50=1.5673498395263061, f10=1.8083565298668276, f21=0.0,
            d10=-0.09803730445895877, d11=-3.2283713377939134, d20=0.01118530335431078, d30=-0.01978238971523653,
            d31=-4.91667749015812, f11=15.738082204419655, f31=-243.6299258830685, f51=-0.5808669012986468)
# M omega_22 at the peak of |h_22|, Bohe et al. arXiv:1611.03703 Eq. (A8)
PEAK_OMEGA = dict(p0=0.562679, p1=-0.087062, p2=0.001743, p3_tpl=25.850378, p4_tpl=25.819795,
                  p3_eq=10.262073, p4_eq=7.629922)


@dataclass(frozen=True)
class Binary:
    """q = m1/m2 >= 1 (body 1 the heavier), aligned spins chi1, chi2; total mass M = 1."""
    q: float
    chi1: float = 0.0
    chi2: float = 0.0

    @classmethod
    def with_chi_f(cls, q: float, chi_f: float) -> "Binary":
        """Equal aligned spins chosen so that the remnant spin is chi_f."""
        chi = brentq(lambda x: cls(q, x, x).chi_f - chi_f, -0.99, 1.0, xtol=1e-12)
        return cls(q, chi, chi)

    @property
    def masses(self) -> tuple[float, float]:
        return self.q / (1 + self.q), 1 / (1 + self.q)

    @property
    def nu(self) -> float:
        """Symmetric mass ratio."""
        return self.q / (1 + self.q) ** 2

    @property
    def delta(self) -> float:
        """(m1 - m2) / M."""
        m1, m2 = self.masses
        return m1 - m2

    @property
    def chi_plus(self) -> float:
        """chi_+ = (m1 chi1 + m2 chi2) / M, the effective spin of the mirror-mode prior."""
        m1, m2 = self.masses
        return m1 * self.chi1 + m2 * self.chi2

    @property
    def chi_p(self) -> float:
        """The symmetric spin combination of the jaxqualin fits (equal to chi_plus)."""
        m1, m2 = self.masses
        return (m1 * self.chi1 + m2 * self.chi2) / (m1 + m2)

    @property
    def chi_m(self) -> float:
        """The antisymmetric spin combination of the jaxqualin fits, (m1 chi1 - m2 chi2) / M."""
        m1, m2 = self.masses
        return (m1 * self.chi1 - m2 * self.chi2) / (m1 + m2)

    @cached_property
    def chi_f(self) -> float:
        """The remnant spin (UIB2016 fit)."""
        return float(final_spin(*self.masses, self.chi1, self.chi2))

    @cached_property
    def m_f(self) -> float:
        """The remnant mass in units of the total mass (UIB2016 fit)."""
        m1, m2 = self.masses
        return float(1 - radiated_energy(m1, m2, self.chi1, self.chi2))

    @cached_property
    def v(self) -> float:
        """Orbital velocity at the peak, v = (M omega_22^peak / 2)^(1/3)."""
        p, nu = PEAK_OMEGA, self.nu
        chi = (self.chi1 + self.chi2) / 2 + (self.chi1 - self.chi2) / 2 * np.sqrt(max(0.0, 1 - 4 * nu)) / (1 - 2 * nu)
        a3 = p["p3_eq"] + 4 * (p["p3_eq"] - p["p3_tpl"]) * (nu - 0.25)
        a4 = p["p4_eq"] + 4 * (p["p4_eq"] - p["p4_tpl"]) * (nu - 0.25)
        return float(((p["p0"] + (p["p1"] + p["p2"] * chi) * np.log(a3 - a4 * chi)) / 2) ** (1 / 3))


def _uib_inputs(m1, m2, chi1, chi2):
    """The variables of the UIB2016 fits, with body 1 the heavier."""
    m1, m2, chi1, chi2 = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (m1, m2, chi1, chi2)))
    swap = m2 > m1
    m1, m2, chi1, chi2 = np.where(swap, m2, m1), np.where(swap, m1, m2), np.where(swap, chi2, chi1), np.where(swap, chi1, chi2)
    m = m1 + m2
    eta = np.clip(m1 * m2 / m ** 2, 0.0, 0.25)
    s_tot = (chi1 * m1 ** 2 + chi2 * m2 ** 2) / m ** 2
    s_hat = (chi1 * m1 ** 2 + chi2 * m2 ** 2) / (m1 ** 2 + m2 ** 2)
    return eta, s_tot, s_hat, chi1 - chi2, np.sqrt(1 - 4 * eta)


def final_spin(m1, m2, chi1, chi2):
    """chi_f = L_orb + S_tot, Eq. (16) of arXiv:1611.00332v2."""
    eta, s_tot, s, dchi, root = _uib_inputs(m1, m2, chi1, chi2)
    p, c = SPIN_PADE, SPIN
    e2, e3 = eta ** 2, eta ** 3
    nonspin = (2 * np.sqrt(3) * eta + p["a20"] * c["a2"] * e2 + p["a30"] * c["a3"] * e3) / (1 + p["a50"] * c["a5"] * eta)

    def term(k, fa, fb):
        return p[f"b{k}0"] * c[f"b{k}"] * s ** k * (fa * eta + fb * e2 + (64 - 16 * fa - 4 * fb) * e3)

    num = term(1, c["f11"], c["f12"]) + term(2, c["f21"], c["f22"]) + term(3, c["f31"], c["f32"])
    den = 1 + p["b50"] * c["b5"] * s * (c["f50"] + c["f51"] * eta + c["f52"] * e2
                                          + (64 - 64 * c["f50"] - 16 * c["f51"] - 4 * c["f52"]) * e3)
    unequal = (c["d10"] * root * e2 * (1 + c["d11"] * eta) * dchi + c["d30"] * s * root * e3 * (1 + c["d31"] * eta) * dchi
               + c["d20"] * e3 * dchi ** 2)
    return nonspin + num / den + unequal + s_tot


def radiated_energy(m1, m2, chi1, chi2):
    """E_rad / (m1 + m2), Eq. (27) of arXiv:1611.00332v2."""
    eta, _, s, dchi, root = _uib_inputs(m1, m2, chi1, chi2)
    p, c = ERAD_PADE, ERAD
    e2 = eta ** 2
    nonspin = (1 - 2 * np.sqrt(2) / 3) * eta + c["a2"] * e2 + c["a3"] * eta ** 3 + c["a4"] * eta ** 4

    def term(k, fa, fb):
        return p[f"b{k}0"] * c[f"b{k}"] * s ** k * (fa + fb * eta + (16 - 16 * fa - 4 * fb) * e2)

    spin = 1 + term(1, c["f10"], c["f11"]) + term(2, c["f20"], c["f21"]) + term(3, c["f30"], c["f31"])
    den = 1 + p["b50"] * c["b5"] * s * (c["f50"] + c["f51"] * eta + (16 - 16 * c["f50"] - 4 * c["f51"]) * e2)
    unequal = (c["d10"] * root * e2 * (1 + c["d11"] * eta) * dchi + c["d30"] * s * root * eta * (1 + c["d31"] * eta) * dchi
               + c["d20"] * eta ** 3 * dchi ** 2)
    return nonspin * spin / den + unequal
