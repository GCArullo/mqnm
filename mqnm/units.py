"""Conversions between geometric units (G = c = M = 1) and SI, and cosmological distances."""

import math

from scipy.integrate import quad
from scipy.optimize import brentq

MSUN_SECONDS = 4.925490947641267e-6
MSUN_METERS = 1476.6250385063112
MPC_METERS = 3.0856775814913673e22
H0_KM_S_MPC, OMEGA_M = 67.66, 0.3097  # Planck 2018, flat LambdaCDM
C_KM_S = 299792.458


def seconds_per_mass(mass_msun: float) -> float:
    """G M / c^3 in seconds."""
    return mass_msun * MSUN_SECONDS


def strain_scale(mass_msun: float, distance_mpc: float) -> float:
    """h = strain_scale * (r h / M): detector-frame mass, luminosity distance."""
    return mass_msun * MSUN_METERS / (distance_mpc * MPC_METERS)


def luminosity_distance(z: float) -> float:
    """Luminosity distance in Mpc (flat LambdaCDM, radiation neglected)."""
    comoving = quad(lambda x: 1 / math.sqrt(OMEGA_M * (1 + x) ** 3 + 1 - OMEGA_M), 0, z)[0]
    return (1 + z) * C_KM_S / H0_KM_S_MPC * comoving


def redshift(distance_mpc: float) -> float:
    """Inverse of luminosity_distance."""
    return brentq(lambda z: luminosity_distance(z) - distance_mpc, 0.0, 1e3, xtol=1e-12)
