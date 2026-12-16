"""The figures of the paper, one module per figure, named after its number in the paper.

Each module holds everything about its figure:

    NAME, CONFIG          the figure's name and settings (sources, prior, start times, ...)
    compute(stem)         compute its data and write <stem>.npz (figures that run on a laptop)
    chunks(), compute_chunk(i, run_dir), merge(run_dir, stem)
                          the same in independent pieces, for the two figures that need a cluster
    plot(data, stem)      draw <stem>.pdf and <stem>.png from the data file

The data of every figure ship in figures/data/<NAME>.npz. `python -m figures status` says which are current.
Figure 2 is a plain script (figures/fig02_singular_vals_Q.py, run it directly): it has no CONFIG or data file, and
is listed in SCRIPTS as validated. Table I of the paper is not yet in this package.
"""

from pathlib import Path

HERE = Path(__file__).parent
DATA = HERE / "data"
FIGURES = sorted(p.stem for p in HERE.glob("fig*.py"))  # paper order, from the names

# Figure modules that are plain scripts (they compute and draw when run, so they are never imported here), with the
# state `status` reports for them.
SCRIPTS = {"fig02_singular_vals_Q": "validated (plain script, no tracked data: python figures/fig02_singular_vals_Q.py)"}


def resolve(name: str) -> str:
    """A figure's module name from its full name or its number in the paper: "3", "fig03" or "fig03_detected_modes"."""
    if name in FIGURES:
        return name
    key = f"fig{int(name.removeprefix('fig')):02d}_" if name.removeprefix("fig").isdigit() else name
    found = [f for f in FIGURES if f.startswith(key)]
    if len(found) != 1:
        raise SystemExit(f"no figure {name!r}; the figures are: {', '.join(FIGURES)}")
    return found[0]


def data_path(name, data_dir=None) -> Path:
    return Path(data_dir or DATA) / f"{name}.npz"
