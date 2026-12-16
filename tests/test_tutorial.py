"""The tutorial executes from start to end (opt-in: MQNM_TEST_TUTORIAL=1; a few minutes)."""

import os
from pathlib import Path

import pytest

NB = Path(__file__).parents[1] / "docs" / "tutorial.ipynb"


@pytest.mark.skipif(not os.environ.get("MQNM_TEST_TUTORIAL"), reason="set MQNM_TEST_TUTORIAL=1 to run")
def test_tutorial_runs():
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    nb = nbformat.read(NB, as_version=4)
    nbclient.NotebookClient(nb, timeout=900, kernel_name="python3",
                            resources={"metadata": {"path": str(NB.parent)}}).execute()
