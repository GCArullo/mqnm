"""The design matrix G of the linear model d = G theta + n (paper Sec. II A), theta = (Re C_1..C_J, Im C_1..C_J).

Mode j enters h = h_+ - i h_x as C_j S_j e^{-i omega_j t} + conj(C_j) S~_j e^{+i conj(omega_j) t}. The second term is
the same mode seen in the harmonics with -m, by reflection across the orbital plane, h_{l,-m} = (-1)^l conj(h_lm);
its angular factor is S~_j = sum_l' (-1)^l' conj(c_l') -2Y_{l',-m}. An interferometer records Re[(F_+ + i F_x) h].
Times are in M_f after the peak of |h_22|.
"""

from dataclasses import dataclass

import numpy as np

from .spectrum import ylm


@dataclass(frozen=True)
class TimeGrid:
    """The sampled analysis window, in M_f: t0, t0 + dt, ..., up to t0 + duration."""
    t0: float
    duration: float
    dt: float

    @property
    def times(self) -> np.ndarray:
        return self.t0 + self.dt * np.arange(int(round(self.duration / self.dt)))


def angular(md, iota: float, phi: float) -> tuple[complex, complex]:
    """(S_j, S~_j): the angular factors of a mode for an observer at inclination iota and azimuth phi."""
    m = md.label.m
    S = sum(c * ylm(-2, l, m, iota, phi) for l, c in md.mixing)
    S_refl = sum((-1) ** l * np.conj(c) * ylm(-2, l, -m, iota, phi) for l, c in md.mixing)
    return S, S_refl


def columns(modes, grid: TimeGrid, iota: float, phi: float = 0.0) -> np.ndarray:
    """The complex matrix K with h(t_k) = sum_p K[k, p] theta_p, before the antenna patterns."""
    t = grid.times[:, None]
    omega = np.array([md.omega for md in modes])
    S, S_refl = np.array([angular(md, iota, phi) for md in modes]).T
    direct, refl = S * np.exp(-1j * omega * t), S_refl * np.exp(1j * np.conj(omega) * t)
    return np.hstack([direct + refl, 1j * (direct - refl)])


def real_covariance(sigma_C: np.ndarray) -> np.ndarray:
    """P = Cov(theta) for circular complex amplitudes C ~ CN(0, Sigma_C); a vector of widths means a diagonal
    Sigma_C = diag(widths^2)."""
    if sigma_C.ndim == 1:
        sigma_C = np.diag(sigma_C ** 2).astype(complex)
    R, I = sigma_C.real, sigma_C.imag
    return 0.5 * np.block([[R, -I], [I, R]])


def build(modes, network, grid: TimeGrid, iota: float, phi: float = 0.0, sky=(0.0, 0.0, 0.0),
          m_f_det: float = 68.1) -> tuple[np.ndarray, list]:
    """(G, [N_a]): the design for the stacked data of a co-located network, and the noise covariance as one block per
    interferometer. sky = (theta, phi, psi) in the detector frame; m_f_det in M_sun converts M_f to seconds."""
    K = columns(modes, grid, iota, phi)
    n = len(grid.times)
    G = np.vstack([((complex(*det.pattern(*sky))) * K).real for det in network])
    N = [det.noise_covariance(n, grid.dt, m_f_det) for det in network]
    return G, N
