"""Kerr QNMs: labels, frequencies and spheroidal mixing, from the `qnm` package. Units G = c = M_f = 1, h ~ e^{-i omega t}.

A mode (l, m >= 0, n) is prograde; its mirror (counter-rotating) partner, as it appears in h_lm, has
omega' = -conj(omega_{l,-m,n}) and mixing c'_l' = (-1)^(l+l') conj(c_l'(l,-m,n)). For m = 0 the mirror is tied to the
prograde mode by reality and is not a label of its own.
"""

import hashlib
import os
import warnings
from dataclasses import dataclass
from functools import lru_cache
from math import comb, factorial, pi, sqrt
from pathlib import Path
from typing import NamedTuple

import numpy as np
import qnm
from qnm.cached import mode_pickle_path, write_mode

MIXING_TOL = 1e-8  # spheroidal coefficients below this are dropped
DISK_CACHE = True  # modes(): keep solved mode sets on disk (population runs switch it off)
CHI_SHIFTS = (1e-4, 3e-4, 1e-3)  # qnm's spin sequence fails to converge for a few modes near chi_f = 1 (212 at 0.99663)


class Label(NamedTuple):
    l: int
    m: int
    n: int
    mirror: bool = False

    def __str__(self):
        return f"{self.l}{self.m}{self.n}" + ("'" if self.mirror else "")

    @classmethod
    def parse(cls, s: str) -> "Label":
        """'221' -> (2, 2, 1); "221'" -> its mirror. Single digits only (l <= 9)."""
        return cls(int(s[0]), int(s[1]), int(s[2]), s.endswith("'"))


def mode_set(l_max: int = 7, n_max: int = 7, mirrors: bool = True) -> list[Label]:
    """l = 2..l_max, m = 0..l, n = 0..n_max, prograde and (m >= 1) mirror: 480 labels by default."""
    return [Label(l, m, n, mir) for l in range(2, l_max + 1) for m in range(l + 1) for n in range(n_max + 1)
            for mir in ((False, True) if mirrors and m > 0 else (False,))]


def ylm(s: int, l: int, m: int, theta: float, phi: float = 0.0) -> complex:
    """Spin-weighted spherical harmonic sY_lm, Goldberg et al. (1967) convention."""
    norm = (-1) ** m * sqrt(factorial(l + m) * factorial(l - m) * (2 * l + 1)
                            / (4 * pi * factorial(l + s) * factorial(l - s)))
    c, sn = np.cos(theta / 2), np.sin(theta / 2)
    total = sum(comb(l - s, r) * comb(l + s, r + s - m) * (-1) ** (l - r - s) * sn ** (2 * l - 2 * r - s + m)
                * c ** (2 * r + s - m) for r in range(l - s + 1) if 0 <= r + s - m <= l + s)
    return complex(norm * total * np.exp(1j * m * phi))


@dataclass(frozen=True)
class Mode:
    label: Label
    omega: complex
    mixing: tuple  # ((l', c_l'), ...): S = sum_l' c_l' -2Y_l'm


def _in_memory(l: int, m: int, n: int) -> bool:
    return (-2, l, m, n) in qnm.modes_cache.seq_dict


def _sequence(l: int, m: int, n: int):
    """qnm's spin sequence for (l, m, n). qnm computes a sequence it cannot find on disk (~0.4 s, more on a busy
    machine) but never saves it; here a computed sequence is written to qnm's cache directory, so each one is computed
    once per machine and loaded afterwards. The saved object is the computed one: results do not change."""
    if _in_memory(l, m, n):
        return qnm.modes_cache.seq_dict[(-2, l, m, n)]
    path = mode_pickle_path(-2, l, m, n)
    on_disk = path is not None and path.exists()
    seq = qnm.modes_cache(s=-2, l=l, m=m, n=n)
    if not on_disk and path is not None:
        tmp = path.parent / f"{path.name}.{os.getpid()}.tmp"  # atomic: parallel workers never read a partial file
        write_mode(seq, tmp)                                  # qnm logs, and does not raise, if it cannot write
        if tmp.exists():
            os.replace(tmp, path)
    return seq


def _keys(labels) -> list[tuple[int, int, int]]:
    """The qnm (l, m, n) behind each label (a mirror uses m -> -m)."""
    return sorted({(lab.l, -lab.m if lab.mirror else lab.m, lab.n) for lab in labels})


def load_sequences(labels=None, progress: bool = True):
    """Bring the spin sequences of these labels (default: the default mode set) into memory, with a progress bar when
    any is missing. Missing on disk means computed and saved (once per machine; `mqnm qnm-cache` does it in parallel)."""
    keys = [k for k in _keys(mode_set() if labels is None else [Label(*x) for x in labels]) if not _in_memory(*k)]
    if not keys:
        return
    paths = [mode_pickle_path(-2, *k) for k in keys]
    n_new = sum(p is None or not p.exists() for p in paths)
    what = (f"computing {n_new} QNM spin sequences (once per machine), loading {len(keys) - n_new}" if n_new
            else f"loading {len(keys)} QNM spin sequences")
    from tqdm import tqdm
    for k in tqdm(keys, desc=what, disable=not progress, leave=False):
        _sequence(*k)


@lru_cache(maxsize=None)
def _solve(chi: float, l: int, m: int, n: int) -> tuple[complex, tuple]:
    omega, _, coeffs = _sequence(l, m, n)(a=chi)
    l_min = max(2, abs(m))
    return complex(omega), tuple((l_min + i, complex(c)) for i, c in enumerate(coeffs) if abs(c) > MIXING_TOL)


def _solve_near(chi: float, l: int, m: int, n: int) -> tuple[complex, tuple]:
    """_solve, or at chi minus the first of CHI_SHIFTS that converges (with a warning)."""
    for shift in (0.0,) + CHI_SHIFTS:
        try:
            out = _solve(chi - shift, l, m, n)
        except (AttributeError, RuntimeError, ValueError):  # qnm raises a broken scipy NoConvergence
            if shift == CHI_SHIFTS[-1]:
                raise
            continue
        if shift:
            warnings.warn(f"qnm: mode {(l, m, n)} at chi_f = {chi!r} solved at chi_f - {shift:g}")
        return out


def clear_memory_cache():
    _solve.cache_clear()


def mode(chi_f: float, lab: Label) -> Mode:
    l, m, n, mirror = lab
    if not mirror:
        return Mode(lab, *_solve_near(chi_f, l, m, n))
    if m == 0:
        raise ValueError("m = 0 mirrors are tied by reality and are not separate modes")
    omega, mixing = _solve_near(chi_f, l, -m, n)
    return Mode(lab, -omega.conjugate(), tuple((lp, (-1) ** (l + lp) * c.conjugate()) for lp, c in mixing))


def cache_dir() -> Path:
    return Path(os.environ.get("MQNM_CACHE", Path.home() / ".cache" / "mqnm"))


def modes(chi_f: float, labels, cache: bool = True) -> list[Mode]:
    """Modes for the labels, cached on disk as plain arrays (a `qnm` solve costs ~0.4 s per mode)."""
    labels = [Label(*lab) for lab in labels]
    cache = cache and DISK_CACHE
    key = hashlib.sha1(repr((float(chi_f).hex(), [tuple(x) for x in labels], qnm.__version__, MIXING_TOL)).encode())
    path = cache_dir() / f"modes_{key.hexdigest()[:16]}.npz"
    if cache and path.exists():
        z = np.load(path)
        return [Mode(lab, complex(w), tuple((int(lp), complex(c)) for lp, c in zip(ls, cs) if lp > 0))
                for lab, w, ls, cs in zip(labels, z["omega"], z["l"], z["c"])]
    load_sequences(labels)
    out = [mode(chi_f, lab) for lab in labels]
    if cache:
        width = max(len(md.mixing) for md in out)
        ls, cs = np.zeros((len(out), width), int), np.zeros((len(out), width), complex)
        for j, md in enumerate(out):
            ls[j, :len(md.mixing)], cs[j, :len(md.mixing)] = zip(*md.mixing)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(tmp, omega=[md.omega for md in out], l=ls, c=cs)
        os.replace(tmp, path)
    return out
