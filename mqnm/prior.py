"""The amplitude prior (paper Sec. II C): independent, circular C_lmn ~ CN(0, sigma_lmn^2), referenced at the peak.

    sigma_220  = 4 nu (0.8319 + 0.2783 chi_f)                  the 220 sets the scale (r h / M)
    sigma_lm0  = f |w_lm| sigma_220                            fundamental modes, m >= 1
    sigma_lmn  = e_OT |w_lm| sigma_220                         overtones, n >= 1
    sigma'_lmn = c_mir sigma_lmn,  c_mir = 1e-4 (4 nu)^-2 10^(-2 chi_+)          mirror modes
    sigma_l00  = 0.05 max_m sigma_lm0,  sigma_l0n = e_OT sigma_l00               m = 0

|w_lm| is the harmonic ratio |h_lm / h_22| at the peak. The three presets differ only in it:

    "pn"         the PN ratio (pn.w: 1PN and the leading spin-orbit term), f = 1.5
    "ps"         the PS (PennState) ratio, hypot(a_lm c, b_lm s) with a_lm, b_lm and f_lm fitted to the peak ratios
                 |h_lm / h_22| of 548 SXS runs (data/pennstate_2026-11-23.json); harmonics where the fit does no better
                 than the PN ratio (the 41) keep the PN ratio and f
    "jaxqualin"  sigma_lmn = |A_lmn / A_220| sigma_220 from the jaxqualin amplitude fits (arXiv:2310.04489 Sec. IV) for
                 the modes in JAXQUALIN_MODES, with no f or e_OT; every other mode as "pn"

Each family of modes is one method of Prior. To change a law, subclass Prior and override that method; any object
with a method widths(binary, labels) can replace Prior altogether.
"""

import json
import warnings
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import pn
from .source import Binary
from .spectrum import Label

PRIOR_TYPES = ("pn", "newtonian", "ps", "jaxqualin")
_RENAMED = {"pennstate": "ps"}  # old names, still accepted with a DeprecationWarning
# the modes with a jaxqualin amplitude fit, used by prior_type "jaxqualin"
JAXQUALIN_MODES = ((2, 2, 0), (2, 2, 1), (2, 1, 0), (2, 1, 1), (3, 3, 0), (3, 3, 1), (3, 2, 0), (4, 4, 0), (5, 5, 0))

# The jaxqualin fits ship in mqnm/data/jaxqualin and are downloaded only if that file is missing, so every machine uses
# the same fits (delete the file to fetch the newest). jaxqualin is imported only for prior_type "jaxqualin": the other
# priors need neither jax nor a network connection.
_HYPERFIT_PATH = str(Path(__file__).parent / "data" / "jaxqualin" / "hyperfit_functions_latest.json")
_INTERPOLATION_PATH = str(Path(__file__).parent / "data" / "jaxqualin" / "interpolation_functions_latest.json")

@lru_cache
def _hyperfit_functions() -> dict:
    from jaxqualin.data import download_hyperfit_data, make_hyper_fit_functions
    download_hyperfit_data(filepath=_HYPERFIT_PATH, overwrite="never")
    return make_hyper_fit_functions(_HYPERFIT_PATH)

@lru_cache
def _interpolate_functions() -> dict:
    from jaxqualin.data import download_interpolate_data, make_interpolators
    download_interpolate_data(filepath=_INTERPOLATION_PATH, overwrite="never")
    return make_interpolators(_INTERPOLATION_PATH)
@dataclass(frozen=True)
class Prior:
    """The widths sigma_lmn of every mode (see the module docstring); prior.get() builds one from a preset."""
    f: float = 1.5                  # fundamentals relative to the PN ratio; the fit to NR amplitudes gives 1.54
    e_ot: float = 10.0              # overtones relative to the PN ratio; the paper uses 5, 10 and 20
    mirror_base: float = 1e-4       # scale of the mirror modes; 0 switches them off
    m0_fraction: float = 0.05       # m = 0 modes relative to the largest fundamental of the same l; 0 switches them off
    prior_type: str = "pn"          # "pn", "newtonian" (PN ratio without the 1PN term), "ps" or "jaxqualin"
    ps_table: str = "pennstate_2026-11-23.json"  # the PS coefficients, in mqnm/data
    spin: bool = True               # include the leading spin-orbit term in |w_lm|
    c220: tuple = (0.8319, 0.2783)  # sigma_220 / (4 nu) = a + b chi_f, from the jaxqualin catalogue
    scale: dict = field(default_factory=dict)  # extra factors for single modes, e.g. {"221": 0.3}

    def __post_init__(self):
        if self.prior_type in _RENAMED:
            new = _RENAMED[self.prior_type]
            warnings.warn(f"prior_type {self.prior_type!r} is now {new!r}", DeprecationWarning, stacklevel=3)
            object.__setattr__(self, "prior_type", new)
        if self.prior_type not in PRIOR_TYPES:
            raise ValueError(f"prior_type {self.prior_type!r} is not one of {PRIOR_TYPES}")

    def w(self, l, m, b: Binary) -> float:
        """The harmonic ratio |w_lm| of this prior type."""
        if self.prior_type == "ps":
            row = _ps_table(self.ps_table).get(f"{l}{m}")
            if row and row["supported"]:
                c, s = pn.leading_order_basis(l, m, b)
                return float(np.hypot(row["a"] * c, row["b"] * s))
        return pn.w(l, m, b, "newtonian" if self.prior_type == "newtonian" else "1pn", self.spin)

    def jaxqualin_ratio(self, l, m, n, b: Binary) -> float | None:
        """|A_lmn / A_220| from the jaxqualin hyperfits, or None if prior_type is not "jaxqualin" or there is no fit."""
        if self.prior_type != "jaxqualin" or (l, m, n) not in JAXQUALIN_MODES:
            return None
        fits, x = _hyperfit_functions(), (b.nu, b.chi_p, b.chi_m)
        interp = _interpolate_functions()
        f, i = fits[f"{l}.{m}.{n}"]["A"](*x), interp[f"{l}.{m}.{n}"]["A"](*x)
        if 2 * np.abs(f - i) / (f + i) > 0.15:
            return self.w(l, m, b)
        return float(np.abs(f / fits["2.2.0"]["A"](*x)))

    def sigma_220(self, b: Binary) -> float:
        """The width of the 220, in r h / M."""
        a, c = self.c220
        return 4 * b.nu * (a + c * b.chi_f)

    def f_lm(self, l, m) -> float:
        """The factor f of the (l, m) fundamental: fitted per harmonic for "ps", the field f otherwise."""
        if self.prior_type == "ps":
            row = _ps_table(self.ps_table).get(f"{l}{m}")
            if row and row["supported"]:
                return row["f"]
        return self.f

    def fundamental(self, l, m, b: Binary) -> float:
        if (l, m) == (2, 2):
            return self.sigma_220(b)
        r = self.jaxqualin_ratio(l, m, 0, b)
        return self.sigma_220(b) * (r if r is not None else self.f_lm(l, m) * self.w(l, m, b))

    def overtone(self, l, m, n, b: Binary) -> float:
        r = self.jaxqualin_ratio(l, m, n, b)
        return self.sigma_220(b) * (r if r is not None else self.e_ot * self.w(l, m, b))

    def mirror_factor(self, b: Binary) -> float:
        """sigma'_lmn / sigma_lmn: mirror modes are suppressed when the binary co-rotates with the remnant."""
        return self.mirror_base / (4 * b.nu) ** 2 * 10 ** (-2 * b.chi_plus)

    def axisymmetric(self, l, n, b: Binary) -> float:
        """The width of the (l, 0, n) mode."""
        s = self.m0_fraction * max(self.fundamental(l, m, b) for m in range(1, l + 1))
        return s if n == 0 else self.e_ot * s

    def width(self, lab: Label, b: Binary) -> float:
        """The width of one mode, before the per-mode scale."""
        l, m, n, mirror = lab
        if m == 0:
            return self.axisymmetric(l, n, b)
        s = self.fundamental(l, m, b) if n == 0 else self.overtone(l, m, n, b)
        return self.mirror_factor(b) * s if mirror else s

    def widths(self, b: Binary, labels) -> np.ndarray:
        """The widths of the modes, in r h / M: the one method forecast() needs."""
        return np.array([self.width(Label(*lab), b) * self.scale.get(str(Label(*lab)), 1.0) for lab in labels])


@lru_cache
def _ps_table(name: str) -> dict:
    """The PS coefficients by harmonic: a, b, f, and whether the fit is used ("supported")."""
    return json.loads((Path(__file__).parent / "data" / name).read_text())["harmonics"]


PRESETS = {
    "pn": Prior(),
    "newtonian": Prior(prior_type="newtonian"),
    "ps": Prior(prior_type="ps"),
    "jaxqualin": Prior(prior_type="jaxqualin"),
    "no_spin": Prior(spin=False),
    "no_mirror": Prior(mirror_base=0.0),
    "no_m0": Prior(m0_fraction=0.0),
}


def get(prior="pn", **changes) -> Prior:
    """A preset by name (or a Prior), with fields changed: get("pn", e_ot=20)."""
    if isinstance(prior, str) and prior in _RENAMED:
        warnings.warn(f"prior {prior!r} is now {_RENAMED[prior]!r}", DeprecationWarning, stacklevel=2)
        prior = _RENAMED[prior]
    return replace(PRESETS[prior] if isinstance(prior, str) else prior, **changes)


def sample(widths: np.ndarray, rng: np.random.Generator, size: int = 1) -> np.ndarray:
    """Random draws of the complex amplitudes from the prior, shape (size, J)."""
    z = rng.standard_normal((size, len(widths))) + 1j * rng.standard_normal((size, len(widths)))
    return z * widths / np.sqrt(2)
