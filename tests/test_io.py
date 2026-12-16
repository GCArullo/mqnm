"""mqnm.io: a saved result reads back unchanged, and its status notices a changed config."""

import numpy as np

from mqnm import io


def test_roundtrip_and_status(tmp_path):
    cfg = dict(source=[dict(q=1.0)], prior=dict(preset="pn", e_ot=[5.0, 10.0]))
    a = np.arange(6.0).reshape(2, 3)
    path = io.save(tmp_path / "x", dict(a=a), dict(rows=[{"q": 1.0}]), cfg)
    arrays, meta = io.load(path)
    assert np.array_equal(arrays["a"], a) and meta["rows"] == [{"q": 1.0}]
    assert meta["provenance"]["config"] == cfg and (tmp_path / "x.provenance.yaml").exists()
    assert io.config_hash(dict(reversed(cfg.items()))) == io.config_hash(cfg)  # key order does not matter
    assert not io.status(path, cfg).startswith("stale: config")
    assert io.status(path, cfg | dict(prior=dict(preset="pn", e_ot=[5.0, 20.0]))) == "stale: config changed"  # control
    assert io.status(tmp_path / "y.npz", cfg) == "missing"


def test_comments_do_not_change_code():
    a = 'def f(x):\n    """Old words."""\n    return 2 * x  # a comment\n'
    b = 'def f(x):\n    """New words, longer."""\n    # another comment\n    return 2 * x\n'
    assert io._code_only(a) == io._code_only(b)
    assert io._code_only(a) != io._code_only(a.replace("2 * x", "3 * x"))  # control: a code change is seen
