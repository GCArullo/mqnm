"""The PN ratio of the amplitude prior: |w_lm| = |h_lm / h_22| = A_lm / A_22 at the peak velocity (paper Eq. (28)).

    h_lm ~ n_lm^(eps) c_{l+eps}(nu) v^(l+eps) Y^{l-eps,-m}(pi/2, 0)       Damour, Iyer & Nagar, arXiv:0811.2069, Eqs. 4-7
    c_{l+eps}  ->  B_lm = [ c_{l+eps}^2 exp(2 k_lm v^2) + s_lm^2 v^(2 p_lm) ]^(1/2)

eps = 0 for even l + m (mass multipoles), 1 for odd (current multipoles). k_lm is the 1PN amplitude coefficient
(Blanchet, arXiv:1310.1528, Eqs. 491-519) and s_lm v^p_lm the leading spin-orbit term (Henry, Marsat & Khalil,
arXiv:2209.00374, supplementary file), both relative to the Newtonian amplitude; paper Table II lists them. The two are
added in quadrature, so that they cannot cancel. Harmonics with l <= 7: for l = 8 Blanchet gives the Newtonian
amplitude only.
"""

from math import exp, hypot, pi, prod, sqrt

from .source import Binary
from .spectrum import ylm

# k_lm(nu), with the equation number in Blanchet's review. 76, 74, 72 have no 1PN term (Eqs. 514, 516, 518): k = 0.
K1PN = {
    (2, 2): lambda n: -107 / 42 + 55 * n / 42,                                                            # 491
    (2, 1): lambda n: -17 / 28 + 5 * n / 7,                                                               # 492
    (3, 3): lambda n: -4 + 2 * n,                                                                         # 493
    (3, 2): lambda n: (-193 / 90 + 145 * n / 18 - 73 * n ** 2 / 18) / (1 - 3 * n),                       # 494
    (3, 1): lambda n: -8 / 3 - 2 * n / 3,                                                                 # 495
    (4, 4): lambda n: (-593 / 110 + 1273 * n / 66 - 175 * n ** 2 / 22) / (1 - 3 * n),                     # 497
    (4, 3): lambda n: (-39 / 11 + 1267 * n / 132 - 131 * n ** 2 / 33) / (1 - 2 * n),                      # 498
    (4, 2): lambda n: (-437 / 110 + 805 * n / 66 - 19 * n ** 2 / 22) / (1 - 3 * n),                       # 499
    (4, 1): lambda n: (-101 / 33 + 337 * n / 44 - 83 * n ** 2 / 33) / (1 - 2 * n),                        # 500
    (5, 5): lambda n: (-263 / 39 + 688 * n / 39 - 256 * n ** 2 / 39) / (1 - 2 * n),                       # 501
    (5, 4): lambda n: (-4451 / 910 + 3619 * n / 130 - 521 * n ** 2 / 13 + 339 * n ** 3 / 26) / (1 - 5 * n + 5 * n ** 2),  # 502
    (5, 3): lambda n: (-69 / 13 + 464 * n / 39 - 88 * n ** 2 / 39) / (1 - 2 * n),                         # 503
    (5, 2): lambda n: (-3911 / 910 + 3079 * n / 130 - 413 * n ** 2 / 13 + 231 * n ** 3 / 26) / (1 - 5 * n + 5 * n ** 2),  # 504
    (5, 1): lambda n: (-179 / 39 + 352 * n / 39 - 4 * n ** 2 / 39) / (1 - 2 * n),                         # 505
    (6, 6): lambda n: (-113 / 14 + 91 * n / 2 - 64 * n ** 2 + 39 * n ** 3 / 2) / (1 - 5 * n + 5 * n ** 2),       # 507
    (6, 5): lambda n: (-149 / 24 + 349 * n / 12 - 409 * n ** 2 / 12 + 29 * n ** 3 / 3) / (1 - 4 * n + 3 * n ** 2),  # 508
    (6, 4): lambda n: (-93 / 14 + 71 * n / 2 - 44 * n ** 2 + 19 * n ** 3 / 2) / (1 - 5 * n + 5 * n ** 2),        # 509
    (6, 3): lambda n: (-133 / 24 + 301 * n / 12 - 329 * n ** 2 / 12 + 7 * n ** 3) / (1 - 4 * n + 3 * n ** 2),    # 510
    (6, 2): lambda n: (-81 / 14 + 59 * n / 2 - 32 * n ** 2 + 7 * n ** 3 / 2) / (1 - 5 * n + 5 * n ** 2),         # 511
    (6, 1): lambda n: (-125 / 24 + 277 * n / 12 - 289 * n ** 2 / 12 + 17 * n ** 3 / 3) / (1 - 4 * n + 3 * n ** 2),  # 512
    (7, 7): lambda n: (-319 / 34 + 2225 * n / 51 - 2558 * n ** 2 / 51 + 230 * n ** 3 / 17) / (1 - 4 * n + 3 * n ** 2),  # 513
    (7, 5): lambda n: (-271 / 34 + 1793 * n / 51 - 1838 * n ** 2 / 51 + 134 * n ** 3 / 17) / (1 - 4 * n + 3 * n ** 2),  # 515
    (7, 3): lambda n: (-239 / 34 + 1505 * n / 51 - 1358 * n ** 2 / 51 + 70 * n ** 3 / 17) / (1 - 4 * n + 3 * n ** 2),   # 517
    (7, 1): lambda n: (-223 / 34 + 1361 * n / 51 - 1118 * n ** 2 / 51 + 38 * n ** 3 / 17) / (1 - 4 * n + 3 * n ** 2),   # 519
}

# (p_lm, s_lm(nu, delta, S, Sigma)) with S = m1^2 chi1 + m2^2 chi2, Sigma = m2 chi2 - m1 chi1, delta = m1 - m2 (M = 1).
# p = 1 for odd l + m, 3 for even l + m. 77, 75, 73, 71 have no spin term up to 3.5PN (Henry et al., Eqs. 4.4u, w, y).
SPIN = {
    (2, 2): (3, lambda n, d, S, Sg: -2 * S - 2 / 3 * d * Sg),
    (2, 1): (1, lambda n, d, S, Sg: 3 / 2 * Sg),
    (3, 3): (3, lambda n, d, S, Sg: -7 / 2 * d * S - 3 / 2 * (1 - 3 * n) * Sg),
    (3, 2): (1, lambda n, d, S, Sg: 2 * (S + d * Sg)),
    (3, 1): (3, lambda n, d, S, Sg: 1 / 2 * d * S + 5 / 2 * (1 - 3 * n) * Sg),
    (4, 4): (3, lambda n, d, S, Sg: -76 / 15 * (1 - 3 * n) * S - 12 / 5 * d * (1 - 2 * n) * Sg),
    (4, 3): (1, lambda n, d, S, Sg: 5 / 2 * (d * S + (1 - 3 * n) * Sg)),
    (4, 2): (3, lambda n, d, S, Sg: -4 / 15 * (1 - 3 * n) * S + 12 / 5 * d * (1 - 2 * n) * Sg),
    (4, 1): (1, lambda n, d, S, Sg: 5 / 2 * (d * S + (1 - 3 * n) * Sg)),
    (5, 5): (3, lambda n, d, S, Sg: -20 / 3 * d * (1 - 2 * n) * S - 10 / 3 * (1 - 5 * n + 5 * n ** 2) * Sg),
    (5, 4): (1, lambda n, d, S, Sg: 3 * ((1 - 3 * n) * S + d * (1 - 2 * n) * Sg)),
    (5, 3): (3, lambda n, d, S, Sg: -4 / 3 * d * (1 - 2 * n) * S + 2 * (1 - 5 * n + 5 * n ** 2) * Sg),
    (5, 2): (1, lambda n, d, S, Sg: 3 * ((1 - 3 * n) * S + d * (1 - 2 * n) * Sg)),
    (5, 1): (3, lambda n, d, S, Sg: 4 / 3 * d * (1 - 2 * n) * S + 14 / 3 * (1 - 5 * n + 5 * n ** 2) * Sg),
    (6, 6): (3, lambda n, d, S, Sg: -58 / 7 * (1 - 5 * n + 5 * n ** 2) * S - 30 / 7 * d * (1 - 4 * n + 3 * n ** 2) * Sg),
    (6, 5): (1, lambda n, d, S, Sg: 7 / 2 * (d * (1 - 2 * n) * S + (1 - 5 * n + 5 * n ** 2) * Sg)),
    (6, 4): (3, lambda n, d, S, Sg: -18 / 7 * (1 - 5 * n + 5 * n ** 2) * S + 10 / 7 * d * (1 - 4 * n + 3 * n ** 2) * Sg),
    (6, 3): (1, lambda n, d, S, Sg: 7 / 2 * (d * (1 - 2 * n) * S + (1 - 5 * n + 5 * n ** 2) * Sg)),
    (6, 2): (3, lambda n, d, S, Sg: 6 / 7 * (1 - 5 * n + 5 * n ** 2) * S + 34 / 7 * d * (1 - 4 * n + 3 * n ** 2) * Sg),
    (6, 1): (1, lambda n, d, S, Sg: 7 / 2 * (d * (1 - 2 * n) * S + (1 - 5 * n + 5 * n ** 2) * Sg)),
    (7, 6): (1, lambda n, d, S, Sg: 4 * ((1 - 5 * n + 5 * n ** 2) * S + d * (1 - 4 * n + 3 * n ** 2) * Sg)),
    (7, 4): (1, lambda n, d, S, Sg: 4 * ((1 - 5 * n + 5 * n ** 2) * S + d * (1 - 4 * n + 3 * n ** 2) * Sg)),
    (7, 2): (1, lambda n, d, S, Sg: 4 * ((1 - 5 * n + 5 * n ** 2) * S + d * (1 - 4 * n + 3 * n ** 2) * Sg)),
}


def mass_factor(l: int, m: int, b: Binary) -> float:
    """c_{l+eps}(nu) = X2^(l+eps-1) + (-1)^(l+eps) X1^(l+eps-1)."""
    x1, x2 = b.masses
    le = l + (l + m) % 2
    return x2 ** (le - 1) + (-1) ** le * x1 ** (le - 1)


def newtonian(l: int, m: int, v: float) -> float:
    """|n_lm^(eps) v^(l+eps) Y^{l-eps,-m}(pi/2, 0)|: the Newtonian amplitude N_lm v^(l+eps) without its mass factor."""
    eps = (l + m) % 2
    dfact = prod(range(2 * l + 1, 0, -2))
    if eps == 0:
        n = m ** l * 8 * pi / dfact * sqrt((l + 1) * (l + 2) / (l * (l - 1)))
    else:
        n = m ** l * 16 * pi / dfact * sqrt((2 * l + 1) * (l + 2) * (l * l - m * m) / ((2 * l - 1) * (l + 1) * l * (l - 1)))
    return n * v ** (l + eps) * abs(ylm(0, l - eps, -m, pi / 2))


def bracket(l: int, m: int, b: Binary, order: str = "1pn", spin: bool = True) -> float:
    """|B_lm|: the mass factor with its 1PN correction, and the leading spin-orbit term added in quadrature.
    order="newtonian" drops the 1PN correction; spin=False drops the spin term."""
    k = K1PN.get((l, m), lambda n: 0.0)(b.nu) if order == "1pn" else 0.0
    B = abs(mass_factor(l, m, b)) * exp(k * b.v ** 2)
    if spin and (l, m) in SPIN:
        p, s = SPIN[(l, m)]
        m1, m2 = b.masses
        B = hypot(B, abs(s(b.nu, b.delta, m1 ** 2 * b.chi1 + m2 ** 2 * b.chi2, m2 * b.chi2 - m1 * b.chi1)) * b.v ** p)
    return B


def w(l: int, m: int, b: Binary, order: str = "1pn", spin: bool = True) -> float:
    """|w_lm| = |h_lm / h_22| at v = b.v; 1 for the 22, 0 for m = 0."""
    if m == 0:
        return 0.0
    v = b.v
    return newtonian(l, m, v) * bracket(l, m, b, order, spin) / (newtonian(2, 2, v) * bracket(2, 2, b, order, spin))


def leading_order_basis(l: int, m: int, b: Binary) -> tuple[float, float]:
    """(c_{l+eps}(nu), s_lm): the leading-order mass and spin structures of h_lm / h_22 without their powers of v.

    The PS (PennState) ratio (Caceres-Barbosa, arXiv:2508.21216, Eqs. 7, 9) replaces each power of v by a fitted
    coefficient: R_lm = hypot(a c, b s). s is the SPIN combination above; for the odd-m harmonics without one
    (77, 75, 73, 71) it is Sigma = m2 chi2 - m1 chi1. For odd m both vanish at q = 1, chi1 = chi2.
    """
    c = mass_factor(l, m, b)
    m1, m2 = b.masses
    if (l, m) in SPIN:
        s = SPIN[(l, m)][1](b.nu, b.delta, m1 ** 2 * b.chi1 + m2 ** 2 * b.chi2, m2 * b.chi2 - m1 * b.chi1)
    elif m % 2:
        s = m2 * b.chi2 - m1 * b.chi1
    else:
        s = 0.0
    return c, s
