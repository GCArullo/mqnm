"""mqnm forecast | mqnm run CONFIG.toml | mqnm detectors | mqnm qnm-cache. Paper figures: python -m figures (in the repository)."""

import argparse
from pathlib import Path

from . import prior as priors
from .detectors import available
from .forecast import Settings, forecast
from .runs import binary_from, read_config, sweep


def _value(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(v.lower(), v)


def _save_sequence(key):
    from .spectrum import _sequence
    _sequence(*key)


def qnm_cache(l_max: int = 7, n_max: int = 7, workers: int | None = None):
    """Compute and save every qnm spin sequence of the mode set l <= l_max, n <= n_max, in parallel. Once per machine;
    without it the first forecast computes the missing ones one by one (with a progress bar)."""
    import os
    from multiprocessing import Pool

    from qnm.cached import mode_pickle_path
    from tqdm import tqdm

    from .spectrum import _keys, mode_set
    keys = [k for k in _keys(mode_set(l_max, n_max)) if not mode_pickle_path(-2, *k).exists()]
    print(f"{len(keys)} QNM spin sequences to compute; cache: {mode_pickle_path(-2, 2, 2, 0).parent}")
    if keys:
        with Pool(workers or len(os.sched_getaffinity(0))) as pool:
            for _ in tqdm(pool.imap_unordered(_save_sequence, keys), total=len(keys)):
                pass


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mqnm")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("forecast", help="entry rho_220 of every mode for one source")
    f.add_argument("--q", type=float, required=True)
    f.add_argument("--chi1", type=float, default=0.0)
    f.add_argument("--chi2", type=float, default=0.0)
    f.add_argument("--chi-f", type=float, help="solve equal spins for this remnant spin instead")
    f.add_argument("--network", default="ET-D", help="comma-separated detector names or PSD files")
    f.add_argument("--prior", default="pn")
    f.add_argument("--set", nargs="*", default=[], help="prior or settings fields, e.g. e_ot=20 t0=5")
    f.add_argument("--criteria", default="loo,bits,exclude")
    f.add_argument("--rho", default="100,300,1000", help="print the detected modes at these rho_220")
    f.add_argument("--out", help="write the table (csv) here")
    f.add_argument("--plot", help="draw the mode diagram to this stem (pdf + png)")
    r = sub.add_parser("run", help="a sweep of forecasts from a TOML config (mqnm.runs) -> <out>.npz")
    r.add_argument("config")
    r.add_argument("--out", help="output stem (default: the config's name beside it)")
    sub.add_parser("detectors", help="list the detectors found")
    c = sub.add_parser("qnm-cache", help="compute and save the QNM spin sequences once per machine (in parallel)")
    c.add_argument("--l-max", type=int, default=7)
    c.add_argument("--n-max", type=int, default=7)
    c.add_argument("--workers", type=int)
    a = ap.parse_args(argv)

    if a.cmd == "qnm-cache":
        qnm_cache(a.l_max, a.n_max, a.workers)
    elif a.cmd == "detectors":
        for name, path in available().items():
            print(f"{name:12s} {path}")
    elif a.cmd == "run":
        print(sweep(read_config(a.config), a.out or Path(a.config).with_suffix("")))
    else:
        src = {"q": a.q, "chi1": a.chi1, "chi2": a.chi2} | ({"chi_f": a.chi_f} if a.chi_f is not None else {})
        sets = dict(kv.split("=", 1) for kv in a.set)
        st_keys = Settings.__dataclass_fields__
        st = Settings(**{k: _value(v) for k, v in sets.items() if k in st_keys})
        pr = priors.get(a.prior, **{k: _value(v) for k, v in sets.items() if k not in st_keys})
        fc = forecast(binary_from(src), a.network.split(","), pr, st, tuple(a.criteria.split(",")))
        for rho in map(float, a.rho.split(",")):
            for c in fc.entry:
                print(f"rho_220 = {rho:g}, {c}: {len(fc.detected(rho, c))} modes:",
                      " ".join(str(x) for x in fc.detected(rho, c)))
        if a.out:
            fc.table().to_csv(a.out, index=False)
        if a.plot:
            fc.plot(path=a.plot)


if __name__ == "__main__":
    main()
