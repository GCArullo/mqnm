"""BLAS threads matched to the CPUs this process may actually use.

OpenBLAS starts one thread per core it sees. On a shared machine that caps each user's CPU time (a cluster login node
with a cgroup quota of, say, 2 CPUs out of 32), those threads compete for the quota and a forecast that takes 2-3 s
takes minutes. On import, mqnm lowers the thread count of the OpenBLAS libraries already loaded (numpy's and scipy's)
to the CPUs available: the affinity mask and the cgroup CPU quota. Nothing changes when the user has set
OPENBLAS_NUM_THREADS or OMP_NUM_THREADS, or when the count is already at most that. Linux only; elsewhere a no-op.
"""

import ctypes
import math
import os
from pathlib import Path

_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")
_SYMBOLS = (("scipy_openblas_set_num_threads64_", "scipy_openblas_get_num_threads64_"),
            ("scipy_openblas_set_num_threads", "scipy_openblas_get_num_threads"),
            ("openblas_set_num_threads64_", "openblas_get_num_threads64_"),
            ("openblas_set_num_threads", "openblas_get_num_threads"))


def _quota(root: Path, path: str, v2: bool) -> float | None:
    """The smallest CPU quota (in CPUs) on the cgroup path and its parents, or None if unlimited."""
    best, d = None, Path(path)
    while True:
        try:
            if v2:
                q, p = (root / d.relative_to("/") / "cpu.max").read_text().split()
                q = None if q == "max" else int(q) / int(p)
            else:
                q = int((root / d.relative_to("/") / "cpu.cfs_quota_us").read_text())
                q = None if q <= 0 else q / int((root / d.relative_to("/") / "cpu.cfs_period_us").read_text())
        except (OSError, ValueError):
            q = None
        if q is not None:
            best = q if best is None else min(best, q)
        if d == d.parent:
            return best
        d = d.parent


def cgroup_cpus() -> float | None:
    try:
        lines = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        _, controllers, path = line.split(":", 2)
        if controllers == "":                                   # cgroup v2
            return _quota(Path("/sys/fs/cgroup"), path, True)
        if "cpu" in controllers.split(","):                     # cgroup v1
            return _quota(Path("/sys/fs/cgroup") / controllers, path, False)
    return None


def available_cpus() -> int:
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    q = cgroup_cpus()
    return max(1, min(n, math.floor(q))) if q else n


def _openblas_libs() -> list:
    try:
        paths = {ln.split()[-1] for ln in open("/proc/self/maps") if "openblas" in ln.lower()}
    except OSError:
        return []
    out = []
    for p in sorted(x for x in paths if x.startswith("/")):
        try:
            lib = ctypes.CDLL(p)
        except OSError:
            continue
        for set_name, get_name in _SYMBOLS:
            if hasattr(lib, set_name):
                out.append((getattr(lib, set_name), getattr(lib, get_name)))
                break
    return out


def blas_threads() -> list[int]:
    """Thread count of each loaded OpenBLAS."""
    return [int(get()) for _, get in _openblas_libs()]


def limit_blas_threads(n: int | None = None) -> list[int]:
    """Set every loaded OpenBLAS to at most n threads (default: available_cpus()); returns the counts after."""
    if n is None:
        if any(os.environ.get(k) for k in _ENV):
            return blas_threads()
        n = available_cpus()
    for set_, get in _openblas_libs():
        if int(get()) > n:
            set_(ctypes.c_int(n))
    return blas_threads()
