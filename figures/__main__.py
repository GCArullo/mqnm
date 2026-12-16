"""Draw or recompute the paper figures. FIG is a figure's number in the paper (3) or its module name.

python -m figures status                          which figure data are current, stale or missing
python -m figures all [--out DIR] [--force]       recompute the stale local data, then draw every figure
python -m figures FIG [--out DIR] [--t0 T]        draw one figure from figures/data/<name>.npz
python -m figures FIG compute                     recompute its data (local figures)
python -m figures FIG chunks                      list the chunks of a cluster figure, with their commands
python -m figures FIG chunk I --run-dir DIR       compute chunk I (one task of a batch array)
python -m figures FIG merge --run-dir DIR         combine the chunks into figures/data/<name>.npz

--data DIR reads and writes the data somewhere other than figures/data/. Each figure is written as <out>/<name>.pdf and
.png, with <name>.provenance.yaml beside them (the data file's checksum and the commit).
"""

import argparse
import importlib
import inspect
import sys
from pathlib import Path

from mqnm import io

from . import FIGURES, SCRIPTS, data_path, resolve

ap = argparse.ArgumentParser(prog="python -m figures", description=__doc__,
                             formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("fig", help="status, all, or a figure: " + ", ".join(FIGURES))
ap.add_argument("step", nargs="?", default="plot", choices=["plot", "compute", "chunks", "chunk", "merge"])
ap.add_argument("index", nargs="?", type=int, help="chunk: the chunk number")
ap.add_argument("--data", help="directory of the figure data (default: figures/data/)")
ap.add_argument("--out", default=".", help="directory of the figures")
ap.add_argument("--run-dir", help="chunk, merge: the directory of the chunk outputs")
ap.add_argument("--force", action="store_true", help="all: recompute every local figure's data")
ap.add_argument("--t0", type=float, help="fig07: the start time shown (default 10)")
a = ap.parse_args()


def module(name):
    return importlib.import_module(f"figures.{name}")


def draw(name):
    m = module(name)
    data = data_path(name, a.data)
    if not data.exists():
        sys.exit(f"{data} missing: `python -m figures {name} compute`" if hasattr(m, "compute") else
                 f"{data} missing: `python -m figures {name} chunks` lists the cluster steps")
    stem = Path(a.out) / name
    stem.parent.mkdir(parents=True, exist_ok=True)
    kw = {"t0": a.t0} if a.t0 is not None and "t0" in inspect.signature(m.plot).parameters else {}
    outs = m.plot(data, stem, **kw)
    outs = outs if isinstance(outs, list) else [outs]
    io.record(stem, [f"{o}.{ext}" for o in outs for ext in ("pdf", "png")], m.CONFIG, sources=[data])
    print(*outs, sep="\n")


if a.fig == "status":
    for name in FIGURES:
        if name in SCRIPTS:
            print(f"{name:28s} {'script':8s} {SCRIPTS[name]}")
            continue
        where = "local" if hasattr(module(name), "compute") else "cluster"
        print(f"{name:28s} {where:8s} {io.status(data_path(name, a.data), module(name).CONFIG)}")
elif a.fig == "all":
    for name in FIGURES:
        if name in SCRIPTS:
            print(f"{name}: {SCRIPTS[name]}; skipped", flush=True)
            continue
        m = module(name)
        state = io.status(data_path(name, a.data), m.CONFIG)
        if hasattr(m, "compute") and (a.force or state != "current"):
            print(f"{name}: {state}; recomputing", flush=True)
            m.compute(data_path(name, a.data).with_suffix(""))
        elif state != "current":
            print(f"{name}: {state} (cluster figure: drawn from the existing data)", flush=True)
        draw(name)
else:
    name = resolve(a.fig)
    if name in SCRIPTS:
        sys.exit(f"{name} is a plain script: python figures/{name}.py")
    m = module(name)
    stem = data_path(name, a.data).with_suffix("")
    if a.step == "plot":
        draw(name)
    elif a.step == "compute":
        if not hasattr(m, "compute"):
            sys.exit(f"{name} is computed in chunks: `python -m figures {name} chunks`")
        print(m.compute(stem))
    elif not hasattr(m, "chunks"):
        sys.exit(f"{name} has no chunks: `python -m figures {name} compute`")
    elif a.step == "chunks":
        for i, c in enumerate(m.chunks()):
            print(f"{i:4d}  {c}")
        n = len(m.chunks())
        print(f"\n{n} chunks. Each: python -m figures {name} chunk I --run-dir DIR  (I = 0..{n - 1}; one batch array "
              f"task each)\nThen:  python -m figures {name} merge --run-dir DIR")
    elif a.step == "chunk":
        if a.index is None or not a.run_dir:
            sys.exit("chunk needs I and --run-dir")
        print(m.compute_chunk(a.index, a.run_dir))
    else:
        if not a.run_dir:
            sys.exit("merge needs --run-dir")
        print(m.merge(a.run_dir, stem))
