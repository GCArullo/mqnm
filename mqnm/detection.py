"""When is a mode detected? The detection criteria of paper Sec. II B.

The whitened, prior-weighted design is N^(-1/2) G P^(1/2) = U S W^T; its singular values s_k are the strengths of the
channels. For mode X, with prior width sigma_X and principal posterior errors delta_j (j = 1, 2: the two real
directions of a complex amplitude), every criterion is a function of the contractions lambda_j = sigma_X^2 / delta_j^2
- 1 (lambda_X = 0: the data say nothing about X). The three criteria per mode, and the one for channels:

    name       paper                  statistic                                                         threshold
    "bits"     information            I_X = 1/2 sum_j log2(1 + lambda_j)                                 2 bits
    "loo"      Bayes (leave one out)  E_d[ln B_X] = 1/2 sum_j [lambda_j - ln(1 + lambda_j)]              3
    "exclude"  amplitude              P_d(zero excluded at 3 sigma), C_j / delta_j ~ N(0, lambda_j / 2)  1/2
    pairs      channel count          E_d[ln B] of a channel pair, 1/2 sum_{k in pair} [s_k^2 - ln(1 + s_k^2)]   3

A new criterion is any statistic of lambda that grows with the signal, plus a threshold: a Criterion, passed to
forecast() or added to CRITERIA.

Numerics. The prior widths span ten decades, so neither a Gram matrix nor P^-1 is ever formed. With R_X the two rows
of P^(1/2) for mode X and M_X = P_X^(-1/2) R_X W,

    D = M_X diag(s^2 / (1 + s^2)) M_X^T  (the variance the data remove),   A = I - D  (what remains),

and lambda_j = d_j / a_j in the common eigenbasis of D and A. A louder source multiplies s by a scale alpha and changes
nothing else, so one SVD gives every criterion at every loudness.
"""

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import erfc

ZETA_3SIGMA = -math.log(erfc(3 / math.sqrt(2)))  # -ln(1 - 0.9973) = 5.915


def sym_sqrt(A: np.ndarray) -> np.ndarray:
    """The symmetric square root of a positive semi-definite matrix (cheap when it is diagonal)."""
    if np.count_nonzero(A - np.diag(np.diag(A))) == 0:
        return np.diag(np.sqrt(np.clip(np.diag(A), 0.0, None)))
    ev, V = np.linalg.eigh(A)
    return (V * np.sqrt(np.clip(ev, 0.0, None))) @ V.T


@dataclass(frozen=True)
class Problem:
    """One design and prior, decomposed: everything the criteria and the injections need."""
    s: np.ndarray    # channel strengths, descending
    M: np.ndarray    # (J, 2, k): the rows M_X of each mode
    full_rank: bool  # W is square, so that M_X M_X^T = I
    L: list          # Cholesky factors, L_a L_a^T = N_a, one per interferometer
    U: np.ndarray    # left singular vectors, to project whitened data onto the channels

    @property
    def J(self) -> int:
        return self.M.shape[0]


_CHOL = {}  # id(N) -> (N, its Cholesky factor); noise blocks are cached arrays, shared between calls


def _cholesky(N):
    """The lower Cholesky factor of N, computed once for each noise block."""
    if id(N) not in _CHOL or _CHOL[id(N)][0] is not N:
        if len(_CHOL) > 32:
            _CHOL.clear()
        _CHOL[id(N)] = (N, cholesky(N, lower=True))
    return _CHOL[id(N)][1]


def whiten(L: list, x: np.ndarray) -> np.ndarray:
    """N^(-1/2) x for a block-diagonal N, with the rows of x stacked in the order of the blocks."""
    rows = np.cumsum([0] + [len(b) for b in L])
    return np.concatenate([solve_triangular(b, x[i:k], lower=True) for b, i, k in zip(L, rows, rows[1:])])


def problem(G: np.ndarray, N, P: np.ndarray) -> Problem:
    """Decompose the design G for prior covariance P and noise N (the covariance, or a list of its diagonal blocks,
    one per interferometer)."""
    J = G.shape[1] // 2
    L = [_cholesky(b) for b in (N if isinstance(N, list) else [N])]
    R = sym_sqrt(P)
    U, s, Wt = np.linalg.svd(whiten(L, G) @ R, full_matrices=False)
    M = np.zeros((J, 2, len(s)))
    for j in range(J):
        RX = R[[j, J + j], :]
        ev, V = np.linalg.eigh(RX @ RX.T)
        if ev.min() > 1e-300 and ev.min() > 1e-24 * ev.max():  # a mode of zero prior width keeps M_X = 0
            M[j] = (V / np.sqrt(ev)) @ V.T @ RX @ Wt.T
    return Problem(s, M, Wt.shape[0] == G.shape[1], L, U)


def eigenbasis(pb: Problem, alpha=1.0):
    """(V, d, a): per mode, the common eigenbasis of D and A (the columns of V, shape (J, 2, 2)) and the eigenvalues of
    D and of A in it, at amplitude scale alpha."""
    s2 = (np.reshape(alpha, (-1, 1)) * pb.s) ** 2 * np.ones((pb.J, 1))
    D = np.einsum("jak,jk,jbk->jab", pb.M, s2 / (1 + s2), pb.M)
    A = np.einsum("jak,jk,jbk->jab", pb.M, 1 / (1 + s2), pb.M)
    if not pb.full_rank:
        A = A + np.eye(2) - np.einsum("jak,jbk->jab", pb.M, pb.M)
    _, V = np.linalg.eigh(D)
    return V, np.einsum("jak,jab,jbk->jk", V, D, V), np.einsum("jak,jab,jbk->jk", V, A, V)


def contractions(pb: Problem, alpha=1.0) -> np.ndarray:
    """The contractions lambda, shape (J, 2), at amplitude scale alpha (a number, or one per mode)."""
    _, d, a = eigenbasis(pb, alpha)
    return np.where(d > 0, d / np.maximum(a, 1e-300), 0.0)


def info_bits(lam):
    """The information criterion: bits gained on the amplitude."""
    return 0.5 * np.sum(np.log1p(lam), axis=-1) / math.log(2)


def expected_lnB(lam):
    """The Bayes criterion: the expected leave-one-out ln B, mode against the model without it."""
    return 0.5 * np.sum(lam - np.log1p(lam), axis=-1)


def p_exclude(lam, zeta=ZETA_3SIGMA, n_quad=256):
    """The amplitude criterion: the probability that the posterior excludes zero at the credibility 1 - e^-zeta (3 sigma
    by default), (2/pi) int_0^(pi/2) exp(-zeta / (lambda_1 cos^2 t + lambda_2 sin^2 t)) dt, by quadrature."""
    lam = np.asarray(lam, dtype=float)
    t = (np.arange(n_quad) + 0.5) * (np.pi / 2) / n_quad
    q = lam[..., 0, None] * np.cos(t) ** 2 + lam[..., 1, None] * np.sin(t) ** 2
    return np.mean(np.exp(-zeta / np.where(q > 0, q, 1.0)) * (q > 0), axis=-1)


@dataclass(frozen=True)
class Criterion:
    """A detection criterion: the mode is detected when statistic(lambda) >= threshold."""
    statistic: Callable  # lambda, shape (..., 2) -> value; must increase with the loudness
    threshold: float


CRITERIA = {
    "loo": Criterion(expected_lnB, 3.0),
    "bits": Criterion(info_bits, 2.0),
    "exclude": Criterion(p_exclude, 0.5),
}


def criterion(c) -> Criterion:
    """A Criterion from its name in CRITERIA, or the Criterion itself."""
    return CRITERIA[c] if isinstance(c, str) else c


def entry_scale(pb: Problem, crit="loo", lo=1e-2, hi=1e10, iters=80) -> np.ndarray:
    """The amplitude scale at which each mode passes the criterion (inf if not by hi), by bisection in ln alpha."""
    c = criterion(crit)
    met = lambda alpha: c.statistic(contractions(pb, alpha)) >= c.threshold
    return _bisect(met, pb.J, lo, hi, iters)


def pair_lnB(s) -> np.ndarray:
    """The expected ln B of each consecutive pair of channels."""
    per = 0.5 * (s ** 2 - np.log1p(s ** 2))
    n = per.shape[-1] // 2 * 2
    return per[..., :n:2] + per[..., 1:n:2]


def pair_entry_scale(s, threshold=3.0, lo=1e-2, hi=1e10, iters=80) -> np.ndarray:
    """The amplitude scale at which each channel pair passes the Bayes criterion."""
    pairs = np.stack([s[0:len(s) // 2 * 2:2], s[1:len(s) // 2 * 2:2]], axis=1)
    met = lambda alpha: pair_lnB(np.reshape(alpha, (-1, 1)) * pairs)[:, 0] >= threshold
    return _bisect(met, len(pairs), lo, hi, iters)


def _bisect(met, n, lo, hi, iters):
    """For n monotonic conditions met(alpha), the alpha at which each first holds."""
    a, b = np.full(n, math.log(lo)), np.full(n, math.log(hi))
    never = ~met(np.full(n, hi))
    for _ in range(iters):
        mid = 0.5 * (a + b)
        above = met(np.exp(mid))
        a, b = np.where(above, a, mid), np.where(above, mid, b)
    return np.where(never, np.inf, np.exp(0.5 * (a + b)))
