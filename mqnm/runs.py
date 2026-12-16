"""Computations driven by a config (a dict, or a TOML file read into one), each written with mqnm.io.save.

A sweep: every combination of sources, prior and settings, one forecast each.

    config = {
        "network": ["ET-D"], "criteria": ["loo"],
        "settings": {"t0": [5, 10, 20]},              # a list sweeps the field
        "prior": {"preset": "pn", "e_ot": [5, 10, 20]},
        "source": [{"label": "GW250114-like", "q": 1.0},     # chi1, chi2; or chi (both spins); or chi_f
                   {"label": "q3 rapid", "q": 3.0, "chi_f": 0.95}],
    }                                                  # a source field may be a list, {"linspace": [a, b, n]}
    sweep(config, "out/counts")                        #   or {"logspace": [a, b, n]}
    for params, fc in load("out/counts.npz"): ...

Also: channels (the channel make-up of sources at their physical rho_220); population_chunk / population_merge
(event pools, the cluster step and the counting); injection_chunk / injection_merge (SXS strain injections).
"""

import itertools
import json
import tomllib
from dataclasses import fields, replace
from pathlib import Path

import numpy as np

from . import io
from . import prior as priors
from .forecast import Forecast, Settings, forecast
from .source import Binary
from .spectrum import Label


def read_config(path) -> dict:
    """A TOML config file as a dict."""
    return tomllib.loads(Path(path).read_text())


def _values(v) -> list:
    """The values a config field takes: a list, a single value, or {"linspace" or "logspace": [a, b, n]}."""
    if isinstance(v, dict):
        (kind, (a, b, n)), = v.items()
        return list(getattr(np, kind)(a, b, int(n)))
    return v if isinstance(v, list) else [v]


def _sweep(table: dict) -> list[dict]:
    """Every combination of the values of the fields of table."""
    keys = list(table)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(_values(v) for v in table.values()))]


def _settings(d: dict) -> Settings:
    return Settings(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def _prior(cfg: dict, **over):
    p = cfg.get("prior", {})
    return priors.get(p.get("preset", "pn"), **({k: v for k, v in p.items() if k != "preset"} | over))


def expand(cfg: dict) -> list[dict]:
    """One dict per forecast: label, source, prior fields, settings fields."""
    settings_keys = {f.name for f in fields(Settings)}
    jobs = []
    for src in cfg["source"]:
        for s, p, st in itertools.product(_sweep({k: v for k, v in src.items() if k != "label"}),
                                          _sweep({k: v for k, v in cfg.get("prior", {}).items() if k != "preset"}),
                                          _sweep(cfg.get("settings", {}))):
            assert set(st) <= settings_keys, f"unknown settings {set(st) - settings_keys}"
            jobs.append(dict(label=src.get("label", ""), source={k: float(v) for k, v in s.items()}, prior=p,
                             settings=st))
    return jobs


def binary_from(s: dict) -> Binary:
    """A Binary from a config source: q with chi1 and chi2, or chi (both spins), or chi_f (equal spins)."""
    if "chi_f" in s:
        return Binary.with_chi_f(s["q"], s["chi_f"])
    return Binary(s["q"], s.get("chi1", s.get("chi", 0.0)), s.get("chi2", s.get("chi", 0.0)))


# 1. Sweeps of forecasts ----------------------------------------------------------------------------------------------

def sweep(cfg: dict, stem) -> Path:
    """Every forecast of the config -> <stem>.npz: one row per forecast (meta "rows": its parameters), arrays
    entry_<criterion>, pair_entry, widths (NaN rows where the remnant spin is outside [0, 1))."""
    preset = cfg.get("prior", {}).get("preset", "pn")
    rows = []
    for job in expand(cfg):
        b = binary_from(job["source"])
        if not 0 <= b.chi_f < 1:  # the qnm package covers 0 <= chi_f < 1
            print("skipped, chi_f =", b.chi_f, job["source"], flush=True)
            rows.append((job, None))
            continue
        fc = forecast(b, cfg["network"], priors.get(preset, **job["prior"]), _settings(job["settings"]),
                      cfg.get("criteria", ["loo"]))
        rows.append((job, fc))
        print(job["label"], job["source"], job["prior"], job["settings"],
              "first entries:", ", ".join(f"{lab} {r:.0f}" for lab, r in fc.order()[:6]), flush=True)
    done = [fc for _, fc in rows if fc is not None]
    J, k = len(done[0].labels), max(len(fc.pair_entry) for fc in done)
    nan = lambda n: np.full(n, np.nan)
    arrays = dict(labels=np.array([str(x) for x in done[0].labels]),
                  widths=np.array([fc.widths if fc else nan(J) for _, fc in rows]),
                  pair_entry=np.array([np.pad(fc.pair_entry, (0, k - len(fc.pair_entry)), constant_values=np.inf)
                                       if fc else nan(k) for _, fc in rows]),
                  **{f"entry_{c}": np.array([fc.entry[c] if fc else nan(J) for _, fc in rows]) for c in done[0].entry})
    return io.save(stem, arrays, dict(rows=[j for j, _ in rows]), cfg)


def load(path) -> list[tuple[dict, Forecast]]:
    """(params, Forecast) per row of a sweep file."""
    z, meta = io.load(path)
    labels = [Label.parse(x) for x in z["labels"]]
    crits = [k[6:] for k in z if k.startswith("entry_")]
    return [(p, Forecast(labels, {c: z[f"entry_{c}"][i] for c in crits}, z["pair_entry"][i], z["widths"][i],
                         inputs={"binary": p["source"]}))
            for i, p in enumerate(meta["rows"])]


# 2. Channel make-up at a source's own rho_220 -------------------------------------------------------------------------

def channels(cfg: dict, stem) -> Path:
    """Channel strengths and mode shares of every source at its physical rho_220 -> <stem>.npz (snr_<i>, shares_<i>
    for the channels of the detected pairs; meta "rows": each source with z, rho_220, chi_f, n_pairs).
    Each source has label, network, q (chi1, chi2 or chi), mass (source-frame total, Msun) and z or distance (Mpc)."""
    from .forecast import channels as make_channels, physical_rho_220
    from .units import redshift
    base = _settings(cfg.get("settings", {}))
    out, params = {}, []
    for i, src in enumerate(cfg["source"]):
        b = binary_from({k: float(v) for k, v in src.items() if k in ("q", "chi", "chi1", "chi2", "chi_f")})
        z = float(src["z"]) if "z" in src else redshift(float(src["distance"]))
        st = replace(base, m_f_det=b.m_f * src["mass"] * (1 + z))
        pr = _prior(cfg)
        rho = physical_rho_220(b, src["network"], src["mass"], z, pr, st)
        ch = make_channels(b, src["network"], pr, st, rho)
        n = 2 * ch.n_pairs
        out |= {f"snr_{i}": ch.snr[:n], f"shares_{i}": ch.shares[:n]}
        params.append(dict(src, z=z, rho_220=rho, chi_f=b.chi_f, m_f_det=st.m_f_det, n_pairs=ch.n_pairs))
        print(src.get("label", ""), f"rho_220 = {rho:.1f}, pairs {ch.n_pairs}", flush=True)
    out["labels"] = np.array([str(x) for x in ch.labels])
    return io.save(stem, out, dict(rows=params), cfg)


def load_channels(path) -> list[tuple[dict, np.ndarray, np.ndarray]]:
    """(params, snr, shares) per source of a channels file; the mode labels in params["labels"]."""
    z, meta = io.load(path)
    labels = [Label.parse(x) for x in z["labels"]]
    return [(p | {"labels": labels}, z[f"snr_{i}"], z[f"shares_{i}"]) for i, p in enumerate(meta["rows"])]


# 3. Populations: per-event entries (cluster, in chunks), then counts ------------------------------------------------

def _pools(cfg: dict, data_root=None) -> dict:
    """{pool name: path}: each pool of the config and, for ground pools, <name>_loud when present."""
    from .population import DATA
    root = Path(data_root or DATA)
    pools = {n: root / f"{n}.npz" for n in cfg["population"]["pools"]}
    pools |= {f"{n}_loud": root / f"{n}_loud.npz" for n in cfg["population"]["pools"]
              if (root / f"{n}_loud.npz").exists()}
    return pools


def population_chunk(cfg: dict, pool: str, chunk, run_dir, data_root=None) -> Path:
    """Entries of every chunk[1]-th event of one pool from the chunk[0]-th -> <run_dir>/<pool>/entries_<i>of<n>.npz."""
    from .population import run_pool
    return run_pool(_pools(cfg, data_root)[pool], Path(run_dir) / pool, tuple(chunk),
                    tuple(cfg["settings"]["t0"]), _prior(cfg))


def population_merge(cfg: dict, run_dir, stem, data_root=None) -> Path:
    """Counts per year of events with >= k modes, per pool and t0, from the entries in run_dir -> <stem>.npz
    (meta "results": {t0: {pool: counts}}, "draws": the hyperposterior draws used)."""
    from . import population as P
    pop, pools = cfg["population"], _pools(cfg, data_root)
    hyper = P.read_hyperposterior(Path(data_root) / pop["hyper"] if data_root else pop["hyper"])
    draws = P.choose_draws(hyper, pop.get("n_draws", 500))
    read = {n: P.Pool.read(d) for n, d in pools.items()}
    n_modes = {}
    for n, p in read.items():
        rho, ent, t0s = P.read_entries(Path(run_dir) / n, len(p))
        n_modes[n] = [P.n_detected(rho, e) for e in ent]
    results = {}
    for k, t0 in enumerate(t0s):
        res = {}
        for n in pop["pools"]:
            if read[n].lisa:
                res[n] = P.count_lisa(read[n], n_modes[n][k], pop["years"])
            else:
                group = [n] + ([f"{n}_loud"] if f"{n}_loud" in read else [])
                res[n] = P.count_ground([read[g] for g in group], [n_modes[g][k] for g in group], hyper, draws,
                                        pop["years"])
        results[f"{t0:g}"] = res
    return io.save(stem, {}, dict(results=json.loads(json.dumps(results)), draws=draws.tolist()), cfg)


# 4. NR injections: one file per SXS run (cluster, in chunks), then the detections ----------------------------------

def sxs_ids(cfg: dict) -> list:
    """The SXS run numbers of an injection config."""
    from .injection import SXS_RUNS, sxs_runs
    return [r["sxs"] for r in sxs_runs(cfg["injection"].get("runs", SXS_RUNS))]


def injection_chunk(cfg: dict, run_dir, chunk=(0, 1), ids=None) -> Path:
    """One file per SXS run (every n-th from the i-th, or the given ids) -> run_dir/<id>.npz; runs whose file exists
    are skipped. The NR strain is read from $MQNM_NR_CACHE (downloaded there when missing)."""
    from .injection import inject, sxs_strain
    inj = cfg["injection"]
    st, pr = Settings(**cfg.get("settings", {})), _prior(cfg)
    out = Path(run_dir)
    out.mkdir(parents=True, exist_ok=True)
    for sid in ids or sxs_ids(cfg)[chunk[0]::chunk[1]]:
        if (out / f"{sid}.npz").exists():
            continue
        res = inject(sxs_strain(sid), cfg["network"], pr, st, tuple(inj["rho_220"]), inj.get("n_noise", 20),
                     inj.get("n_ctrl", 4), inj.get("fail_factor", 3.0), seed=[inj.get("seed", 0), int(sid)])
        np.savez_compressed(out / f"{sid}.npz", **res)
        E, R = res["E"], res["noise_mean"]
        print(f"SXS:BBH:{sid} q {res['q']:.3f} chi_f {res['chi_f']:.4f}: " + "; ".join(
            f"rho {r:g}: {int(np.sum(E[i] > 3))} | {int(np.sum(R[i] > 3))}" for i, r in enumerate(res["rhos"])), flush=True)
    return out


def injection_merge(cfg: dict, run_dir, stem) -> Path:
    """Detections of every run, forecast and NR -> <stem>.npz with booleans forecast, injection (run, rho_220, mode)."""
    from .injection import detections
    ids = sxs_ids(cfg)
    missing = [s for s in ids if not (Path(run_dir) / f"{s}.npz").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(ids)} runs missing in {run_dir}, e.g. {missing[:5]}")
    zs = [np.load(Path(run_dir) / f"{s}.npz") for s in ids]
    dets = [detections(z, tuple(cfg["injection"].get("exclude", ["200"]))) for z in zs]
    return io.save(stem, dict(sxs=np.array(ids), rhos=zs[0]["rhos"], names=zs[0]["labels"],
                              q=np.array([float(z["q"]) for z in zs]), chi_f=np.array([float(z["chi_f"]) for z in zs]),
                              forecast=np.array([d["forecast"] for d in dets]),
                              injection=np.array([d["injection"] for d in dets])), {}, cfg)
