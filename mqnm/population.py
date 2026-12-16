"""Populations: how many events a run sees with k or more detected modes.

Four independent parts, each usable alone:

1. Pools. A pool is a fixed set of events drawn once from a proposal density q (a mixture over hyperposterior draws,
   network IMR SNR above a cut): event arrays, `log_q`, the IMR and post-inspiral SNRs (for the ringdown cuts) and a
   `meta`. LISA pools are rows of the merger lists of the three Klein et al. 2016 models (arXiv:1511.05581; semi-
   analytic model of Barausse 2012, arXiv:1201.5888), drawn in proportion to their rate, with one fixed weight per
   event per year (data/populations/README.md says how). The paper's pools ship
   with the package (data/populations/, README there): `Pool.read("ET")`, `Pool.read("ET_loud")`, or any path.
2. The rate model. A hyperposterior draw p of the GWTC broken-power-law-two-peaks model (masses), Gaussian spins and a
   power-law or Madau-Dickinson redshift law gives the rate density R_p over one observer year; the pool is reweighted
   to it, w_i = R_p(theta_i) / (q(theta_i) N_drawn), so that sum_i w_i over detected events is the expected number of
   detections per year. `log_rate_density`, `weights`. Another population model is any function
   `log_density(events, p, z_max)` passed to `weights`.
3. Per-event forecasts. Each event is a Binary at a distance, seen by its network at its own angles; `event_entries`
   returns its rho_220 and the entry rho_220 of its modes (forecast.forecast), and `run_pool` does a chunk of a pool.
   An event's count is the number of entries at or below its own rho_220.
4. Counting. `count_ground` and `count_lisa`: expected counts of events with n >= k detected modes, mean and 90%
   intervals over hyperposterior draws (rate uncertainty), and 90% intervals of the count itself (Poisson mixture over
   draws, computed exactly), for each ringdown cut.
"""

import json
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.stats import poisson, truncnorm

from . import spectrum
from .forecast import Settings, forecast, rho_220
from .source import Binary
from .units import C_KM_S, H0_KM_S_MPC, OMEGA_M, luminosity_distance, strain_scale

SNR_DET = 8.0                                  # detection: network IMR SNR
RHO_CUT = 8.0                                  # ringdown cuts: post-inspiral (and inspiral) SNR
CUTS = ("none", "postinsp8", "pseob8")
KS = (1, 2, 3, 4, 5, 6, 8, 10, 15, 20)
DATA = Path(__file__).parent / "data" / "populations"
DETECTORS = {"ET": ("ET-D",), "CE 40 km": ("CE-40km",), "CE 20 km": ("CE-20km",)}  # pool network -> detector names


# 1. Pools ------------------------------------------------------------------------------------------------------------

@dataclass
class Pool:
    name: str
    events: dict
    meta: dict

    @classmethod
    def read(cls, pool) -> "Pool":
        """A packaged pool by name, a pool file (.npz, the packaged layout) or an unpacked pool directory (pool_t05.npz + postinsp.npz)."""
        path = Path(pool) if Path(pool).exists() else DATA / f"{pool}.npz"
        if path.is_dir():  # unpacked layout
            z, pi = np.load(path / "pool_t05.npz"), np.load(path / "postinsp.npz")
            assert np.array_equal(pi["idx"], np.arange(len(z["z"])))
            extra = {k: pi[k] for k in ("rho_imr", "rho_postinsp")}
        else:
            z, extra = np.load(path), {}
        ev = {k: z[k] for k in z.files if k != "meta"} | extra
        return cls(path.stem if path.suffix else path.name, ev, json.loads(str(z["meta"])))

    def __len__(self):
        return len(self.events["z"])

    @property
    def lisa(self) -> bool:
        return "weight_per_event" in self.meta

    @property
    def network(self) -> tuple:
        return DETECTORS.get(self.meta["network"], (self.meta["network"],))

    def binary(self, i) -> Binary:
        e = self.events
        return Binary(e["m1"][i] / e["m2"][i], e["chi1z"][i], e["chi2z"][i])

    def settings(self, i, base: Settings = Settings()) -> Settings:
        e = self.events
        return replace(base, iota=float(e["iota"][i]), phi=float(e["phi_orb"][i]),
                       sky=(float(e["theta"][i]), float(e["phi"][i]), float(e["psi"][i])),
                       m_f_det=float(e["m_f"][i] * (1 + e["z"][i])))

    def strain(self, i) -> float:
        """h / (r h / M) at the event: detector-frame total mass over luminosity distance."""
        e = self.events
        return strain_scale((e["m1"][i] + e["m2"][i]) * (1 + e["z"][i]), luminosity_distance(float(e["z"][i])))

    def cuts(self) -> dict:
        """Event masks of the ringdown cuts: none; post-inspiral SNR >= 8; and >= 8 in both parts (LVK pSEOBNR)."""
        e = self.events
        insp = np.sqrt(np.maximum(e["rho_imr"] ** 2 - e["rho_postinsp"] ** 2, 0.0))
        post = e["rho_postinsp"] >= RHO_CUT
        return {"none": np.ones(len(self), bool), "postinsp8": post, "pseob8": post & (insp >= RHO_CUT)}


# 2. The rate model (GWTC-4 arXiv:2508.18083 App. B; GWTC-5 Madau-Dickinson redshift arXiv:2605.27226 Eq. B18) --------

Z_GRID = np.concatenate([[0.0], np.geomspace(1e-5, 30.0, 6000)])
_INV_E = 1 / np.sqrt(OMEGA_M * (1 + Z_GRID) ** 3 + 1 - OMEGA_M)
_DC = C_KM_S / H0_KM_S_MPC * cumulative_trapezoid(_INV_E, Z_GRID, initial=0.0)


def read_hyperposterior(path="gwtc5_md") -> dict:
    """Hyperposterior samples, name -> array over draws: a packaged file by name (gwtc5_md: GWTC-5, Zenodo 20292639),
    an .npz of arrays, or a popsummary .h5 file."""
    path = Path(path) if Path(path).exists() else DATA / f"{path}.npz"
    if path.suffix == ".npz":
        z = np.load(path)
        return {k: z[k] for k in z.files}
    import h5py
    with h5py.File(path, "r") as f:
        names = [n.decode() if isinstance(n, bytes) else n for n in f.attrs["hyperparameters"]]
        samples = f["posterior/hyperparameter_samples"][()]
    return {n: np.asarray(samples[:, i], dtype=float) for i, n in enumerate(names)}


def draw(hyper: dict, index: int) -> dict:
    return {k: float(v[index]) for k, v in hyper.items()}


def smoothing(m, m_low, delta):
    """Low-mass taper, Eq. (B21)."""
    x = np.asarray(m, dtype=float) - m_low
    out = np.where(x >= delta, 1.0, 0.0)
    inside = (x > 0) & (x < delta)
    xi = x[inside]
    with np.errstate(over="ignore"):
        out[inside] = 1 / (1 + np.exp(delta / xi + delta / (xi - delta)))
    return out


def _truncnorm(mu, sigma, lo, hi):
    return truncnorm((lo - mu) / sigma, (hi - mu) / sigma, loc=mu, scale=sigma)


def primary_mass_pdf(m1, p: dict):
    """Eqs. (B18)-(B20), unnormalised: broken power law plus two left-truncated Gaussians, tapered."""
    m1 = np.asarray(m1, dtype=float)
    low, brk = p["mlow_1"], p["break_mass"]
    bpl = lambda m: np.where(m < brk, (m / brk) ** -p["alpha_1"], (m / brk) ** -p["alpha_2"])
    x = np.geomspace(low, p["mmax"], 4000)
    power = bpl(m1) * ((m1 >= low) & (m1 <= p["mmax"])) / np.trapezoid(bpl(x), x)
    peaks = (p["lam_1"] * _truncnorm(p["mpp_1"], p["sigpp_1"], low, np.inf).pdf(m1)
             + (1 - p["lam_0"] - p["lam_1"]) * _truncnorm(p["mpp_2"], p["sigpp_2"], low, np.inf).pdf(m1))
    return (p["lam_0"] * power + peaks) * smoothing(m1, low, p["delta_m_1"])


def _log_q_norm(p, m1):
    """log Z(m1), Z = int_{m2_low/m1}^1 q^beta S(m1 q) dq, interpolated in log m1."""
    grid = np.geomspace(max(p["mlow_1"], p["mlow_2"]) * (1 + 1e-9), p["mmax"], 300)
    u = np.linspace(0, 1, 2001)
    lo = p["mlow_2"] / grid
    q = lo[:, None] + u[None, :] * (1 - lo)[:, None]
    f = q ** p["beta"] * smoothing((grid[:, None] * q).ravel(), p["mlow_2"], p["delta_m_2"]).reshape(q.shape)
    z = np.trapezoid(f, u, axis=1) * (1 - lo)
    return np.interp(np.log(m1), np.log(grid), np.log(np.maximum(z, 1e-300)))


def rate_shape(z, p: dict):
    """R(z) / R(0): Madau-Dickinson (GWTC-5, draws with z_peak) or the power law (1 + z)^lamb (GWTC-4)."""
    z = np.asarray(z, dtype=float)
    if "z_peak" not in p:
        return (1 + z) ** p["lamb"]
    g, k, zp = p["gamma"], p["kappa"], p["z_peak"]
    return (1 + z) ** g * (1 + (1 + zp) ** -k) / (1 + ((1 + z) / (1 + zp)) ** k)


def redshift_pdf(z, p: dict):
    """dN/dz per observer year per unit R(0) [Gpc^3]: R(z)/R(0) dV_c/dz / (1 + z)."""
    dvc = 4 * np.pi * C_KM_S / H0_KM_S_MPC * np.interp(z, Z_GRID, _DC) ** 2 * np.interp(z, Z_GRID, _INV_E)
    return rate_shape(z, p) * dvc / (1 + np.asarray(z)) * 1e-9


def log_rate_density(events: dict, p: dict, z_max: float):
    """log dN/(dm1 dq da1 da2 dcos1 dcos2 dz) per observer year for draw p (angles excluded: the same for every
    draw). -inf outside the support."""
    m1, z = events["m1"], events["z"]
    q = events["m2"] / m1
    m_grid = np.geomspace(p["mlow_1"], p["mmax"], 20000)
    norm = np.trapezoid(primary_mass_pdf(m_grid, p) * (smoothing(m_grid, p["mlow_2"], p["delta_m_2"]) > 0), m_grid)
    mag = _truncnorm(p["mu_chi"], p["sigma_chi"], 0, 1)
    tilt = _truncnorm(p["mu_spin"], p["sigma_spin"], -1, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_m1 = np.log(primary_mass_pdf(m1, p) * (smoothing(m1, p["mlow_2"], p["delta_m_2"]) > 0) / norm)
        log_q = p["beta"] * np.log(q) + np.log(smoothing(m1 * q, p["mlow_2"], p["delta_m_2"])) - _log_q_norm(p, m1)
        log_q = np.where((q >= p["mlow_2"] / m1) & (q <= 1), log_q, -np.inf)
        log_spin = (mag.logpdf(events["a1"]) + mag.logpdf(events["a2"])
                    + np.log(p["xi_spin"] * tilt.pdf(events["cos1"]) * tilt.pdf(events["cos2"])
                             + (1 - p["xi_spin"]) / 4))
        log_z = np.where(z <= z_max, np.log(redshift_pdf(z, p)), -np.inf)
    return np.log(p["rate"]) + log_m1 + log_q + log_spin + log_z


def weights(pool: Pool, hyper: dict, draws, years: float = 1.0, log_density=log_rate_density) -> np.ndarray:
    """W[d, i]: expected number of events like i in `years` of observation under hyperposterior draw d."""
    if pool.lisa:
        return np.full((1, len(pool)), pool.meta["weight_per_event"] * years)
    z_max = pool.meta["redshift"][1]
    return np.array([np.exp(log_density(pool.events, draw(hyper, j), z_max) - pool.events["log_q"]
                            - np.log(pool.meta["n_drawn"])) for j in draws]) * years


def ess(w: np.ndarray) -> float:
    return float(np.sum(w) ** 2 / np.sum(w ** 2)) if np.any(w > 0) else 0.0


def choose_draws(hyper: dict, n: int = 500, seed: int = 20260929) -> np.ndarray:
    """n hyperposterior draws at random; for a Madau-Dickinson file only those whose rate falls after its peak."""
    ok = np.flatnonzero(hyper["kappa"] >= hyper["gamma"]) if "z_peak" in hyper else np.arange(len(hyper["rate"]))
    return np.sort(np.random.default_rng(seed).choice(ok, min(n, len(ok)), replace=False))


# 3. Per-event forecasts ----------------------------------------------------------------------------------------------

@contextmanager
def _memory_only_modes():
    """Population runs see a new chi_f per event: no disk cache, and the in-memory one emptied after each event."""
    keep = spectrum.DISK_CACHE
    spectrum.DISK_CACHE = False
    try:
        yield
    finally:
        spectrum.DISK_CACHE = keep


def event_entries(pool: Pool, i: int, prior="pn", settings=Settings(), t0s=(10.0,), criterion="loo",
                  n_keep: int = 40, rho_skip: float = 1.0):
    """(rho_220 of the event, the n_keep smallest entry rho_220 per t0). A retrograde remnant gives NaN; an event
    with rho_220 < rho_skip has no entries (inf)."""
    b, st = pool.binary(i), pool.settings(i, settings)
    out = np.full((len(t0s), n_keep), np.inf)
    if not 0 <= b.chi_f < 1:
        return np.nan, out * np.nan
    rho = rho_220(b, pool.network, prior, st) * pool.strain(i)
    if rho < rho_skip:
        return rho, out
    for k, t0 in enumerate(t0s):
        e = np.sort(forecast(b, pool.network, prior, replace(st, t0=t0), (criterion,)).entry[criterion])[:n_keep]
        out[k, :len(e)] = e
    return rho, out


def run_pool(pool_dir, out_dir, chunk=(0, 1), t0s=(5.0, 10.0, 20.0), prior="pn", settings=None, stride=1, **kw):
    """Entries of every chunk[1]-th event from chunk[0] (every stride-th event first) -> out_dir/entries_<i>.npz.
    Default mode set: prograde only for ground pools (counter-rotating modes never enter there), all for LISA."""
    import time
    pool = Pool.read(pool_dir)
    settings = settings or Settings(mirrors=pool.lisa)
    idx = np.arange(len(pool))[::stride][chunk[0]::chunk[1]]
    rho, ent, sec = np.zeros(len(idx)), None, np.zeros(len(idx))
    with _memory_only_modes():
        for n, i in enumerate(idx):
            t = time.time()
            rho[n], e = event_entries(pool, i, prior, settings, t0s, **kw)
            ent = np.zeros((len(t0s), len(idx), e.shape[1])) if ent is None else ent
            ent[:, n] = e
            spectrum.clear_memory_cache()
            sec[n] = time.time() - t
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"entries_{chunk[0]:03d}of{chunk[1]:03d}.npz"
    np.savez(path, index=idx, rho=rho, entries=ent, seconds=sec, t0=np.array(t0s), pool=str(pool_dir))
    return path


def read_entries(run_dir, n_events=None):
    """index-ordered (rho, entries[t0, event, k], t0) from the run_pool files of one pool."""
    parts = [np.load(f) for f in sorted(Path(run_dir).glob("entries_*.npz"))]
    idx = np.concatenate([p["index"] for p in parts])
    o = np.argsort(idx)
    if n_events is not None:
        assert np.array_equal(idx[o], np.arange(n_events)), f"{run_dir}: events missing"
    return (np.concatenate([p["rho"] for p in parts])[o], np.concatenate([p["entries"] for p in parts], axis=1)[:, o],
            parts[0]["t0"])


def n_detected(rho, entries) -> np.ndarray:
    """Modes detected per event at its own rho_220 (0 for a retrograde remnant)."""
    with np.errstate(invalid="ignore"):
        return np.where(np.isfinite(rho), np.sum(entries <= np.asarray(rho)[:, None], axis=1), 0)


# 4. Counting ---------------------------------------------------------------------------------------------------------

def mixture_quantiles(lam, q=(0.05, 0.5, 0.95)) -> list:
    """Quantiles of a count N ~ Poisson(lam_d), d uniform over the draws."""
    lam = np.atleast_1d(lam)
    n = np.arange(int(lam.max() + 10 * np.sqrt(lam.max()) + 20))
    cdf = poisson.cdf(n[:, None], lam[None, :]).mean(1)
    return [float(n[min(np.searchsorted(cdf, x), len(n) - 1)]) for x in q]


def summary(lam) -> dict:
    """Expected count (mean, and 5/50/95% over draws) and the count's 5/50/95% (Poisson mixture)."""
    return dict(mean=float(np.mean(lam)), expected_90=[float(v) for v in np.percentile(lam, [5, 50, 95])],
                counts_90=mixture_quantiles(lam))


def _count(W, n, detected, cuts, years, ks):
    out = dict(years=years)
    for c, m in cuts.items():
        sel = detected & m
        lam_k = W @ (sel[:, None] & (n[:, None] >= np.array(ks)))
        out[c] = dict(detections=summary(W @ sel),
                      n_ge_k={int(k): summary(lam_k[:, j]) for j, k in enumerate(ks)},
                      pool_events_k={int(k): int(np.sum(sel & (n >= k))) for k in ks})
    return out


def count_ground(pools, n_modes, hyper, draws, years=1.0, ks=KS) -> dict:
    """Counts for one network from a main pool, optionally stratified with a loud pool: main-pool events up to the
    loud pool's SNR cut, loud-pool events above it. pools, n_modes: lists in the same order (main first)."""
    Ws = [weights(p, hyper, draws, years) for p in pools]
    if len(pools) == 2:
        Ws[0] = Ws[0] * (pools[0].events["snr"] <= pools[1].meta["snr_cut"])
    W = np.concatenate(Ws, axis=1)
    snr = np.concatenate([p.events["snr"] for p in pools])
    detected = (snr >= SNR_DET) & W.any(axis=0)
    cuts = {c: np.concatenate([p.cuts()[c] for p in pools]) for c in CUTS}
    out = _count(W, np.concatenate(n_modes), detected, cuts, years, ks)
    e = np.array([ess(w[detected]) for w in W])
    out["ess"] = dict(median=float(np.median(e)), p5=float(np.percentile(e, 5)))
    return out


def count_lisa(pool: Pool, n_modes, years=None, ks=KS) -> dict:
    years = years or pool.meta["years"]
    return _count(weights(pool, {}, [], years), n_modes, pool.events["snr"] >= SNR_DET, pool.cuts(), years, ks)


def table(results: dict, cut="none") -> str:
    f = lambda d: f"{d['mean']:.3g} [{d['counts_90'][0]:.0f}, {d['counts_90'][2]:.0f}]"
    ks = list(next(iter(results.values()))[cut]["n_ge_k"])
    rows = ["| network | T [yr] | detections | " + " | ".join(f"N(n>={k})" for k in ks) + " |",
            "|---" * (3 + len(ks)) + "|"]
    for name, r in results.items():
        rows.append(f"| {name} | {r['years']:g} | {f(r[cut]['detections'])} | "
                    + " | ".join(f(r[cut]["n_ge_k"][k]) for k in ks) + " |")
    return "\n".join(rows)
