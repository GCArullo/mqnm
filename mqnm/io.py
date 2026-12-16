"""One way to store every result: <stem>.npz holds the arrays and, under "__meta__", a JSON record (what was computed,
the config, the provenance); <stem>.provenance.yaml beside it repeats the provenance for a human reader.

    save("out/counts", {"entry": a}, meta={"rows": [...]}, config=cfg)
    arrays, meta = load("out/counts.npz")
    status("out/counts.npz", cfg)      # "current", or why the file no longer matches the config or the code
"""

import ast
import datetime
import hashlib
import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
PACKAGES = ("numpy", "scipy", "qnm")
# the code whose change can change a result; a change elsewhere (plotting, CLI, docs) does not make data stale, and
# neither does a change to comments, docstrings or the version string only
CODE = ("mqnm", ":(exclude)mqnm/plots.py", ":(exclude)mqnm/cli.py", ":(exclude)mqnm/io.py", ":(exclude)mqnm/_threads.py",
        ":(exclude)*.md")


def _git(*args) -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def _code_only(source: str) -> str:
    """A Python source without its comments, docstrings and __version__, for comparing what the code does."""
    tree = ast.parse(source)
    tree.body = [n for n in tree.body if not (isinstance(n, ast.Assign) and len(n.targets) == 1
                                              and getattr(n.targets[0], "id", None) == "__version__")]
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if (isinstance(body, list) and body and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str)):
            node.body = body[1:] or [ast.Pass()]
    return ast.dump(tree)


def _code_changed(commit: str, path: str) -> bool:
    """Whether a file differs from the commit in more than comments and docstrings."""
    new = REPO / path
    if not path.endswith(".py") or not new.exists():
        return True
    old = _git("show", f"{commit}:{path}")
    try:
        return _code_only(old) != _code_only(new.read_text())
    except SyntaxError:
        return True


def config_hash(config) -> str:
    """sha256 of the config as canonical JSON (keys sorted): the same settings give the same hash."""
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rel(a: str) -> str:
    """No machine paths in a record: repository paths relative, other absolute paths by their last component."""
    if not os.path.isabs(a):
        return a
    r = os.path.relpath(a, REPO)
    return r if not r.startswith("..") else f"<{Path(a).name}>"


def provenance(config=None) -> dict:
    """What made a result: date, command, mqnm commit (with " (dirty)" for uncommitted changes to the code that
    computes results), package versions, and the config with its hash."""
    commit = _git("rev-parse", "HEAD") or "unknown"
    if _git("status", "--porcelain", "--", *CODE):
        commit += " (dirty)"
    prog = Path(sys.argv[0])
    cmd = "python -m figures" if prog.parent.name == "figures" else "mqnm" if prog.name in ("mqnm", "cli.py") else prog.name
    command = ("interactive session (notebook)" if "ipykernel" in prog.name
               else " ".join([cmd, *map(_rel, sys.argv[1:])]))
    return dict(date=datetime.datetime.now().isoformat(timespec="seconds"), command=command, mqnm_commit=commit,
                packages={p: version(p) for p in PACKAGES},
                config=config, config_sha256=config_hash(config) if config is not None else None)


def _yaml(prov: dict, outputs) -> str:
    lines = [f"{k}: {json.dumps(v)}" for k, v in prov.items() if k != "config"]
    lines += ["config: " + json.dumps(prov["config"])]
    lines += ["outputs:"] + [f"  - {{file: {Path(o).name}, sha256: {sha256(o)}}}" for o in outputs]
    return "\n".join(lines) + "\n"  # JSON values are YAML flow values


def save(stem, arrays: dict, meta: dict | None = None, config=None, sources=()) -> Path:
    """Write <stem>.npz (the arrays, plus meta and provenance as JSON) and <stem>.provenance.yaml. sources: input
    files whose checksums go into the provenance (for a figure, its data file). Returns the .npz path."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    prov = provenance(config) | {"sources": [dict(file=_rel(str(s)), sha256=sha256(s)) for s in sources]}
    np.savez(f"{stem}.npz", __meta__=json.dumps(dict(meta or {}, provenance=prov)), **arrays)
    Path(f"{stem}.provenance.yaml").write_text(_yaml(prov, [f"{stem}.npz"]))
    return Path(f"{stem}.npz")


def record(stem, outputs, config=None, sources=()) -> Path:
    """Provenance for files written by other code (a figure's pdf and png): <stem>.provenance.yaml."""
    prov = provenance(config) | {"sources": [dict(file=_rel(str(s)), sha256=sha256(s)) for s in sources]}
    path = Path(f"{stem}.provenance.yaml")
    path.write_text(_yaml(prov, outputs))
    return path


def load(path) -> tuple[dict, dict]:
    """(arrays, meta) of a file written by save; meta["provenance"] says how it was made."""
    z = np.load(path)
    return {k: z[k] for k in z.files if k != "__meta__"}, json.loads(str(z["__meta__"]))


def status(path, config) -> str:
    """"current" when the file exists, was made with this config, and the code that computes results has not changed
    since the commit that made it (comments and docstrings aside); otherwise the reason."""
    if not Path(path).exists():
        return "missing"
    prov = load(path)[1].get("provenance", {})
    if prov.get("config_sha256") != config_hash(config):
        return "stale: config changed"
    commit = prov.get("mqnm_commit", "unknown")
    if commit.endswith("(dirty)"):
        return f"stale: made from uncommitted code at {commit.split()[0][:8]}"
    known = subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{commit}^{{commit}}"], capture_output=True)
    if commit == "unknown" or known.returncode:
        return f"unknown: commit {commit[:8]} not in this repository"
    changed = [f for f in _git("diff", "--name-only", commit, "--", *CODE).split() if _code_changed(commit, f)]
    return f"stale: code changed since {commit[:8]} ({', '.join(changed)})" if changed else "current"
