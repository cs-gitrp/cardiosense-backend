"""Job scripts become notebooks with the cells the script marks."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"
spec = importlib.util.spec_from_file_location("script_to_notebook", TOOLS / "script_to_notebook.py")
s2n = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s2n)


def test_marked_cells():
    nb = s2n.convert('import os\n\n# %% [markdown]\n# # Title\n# Some *text*.\n\n# %% Load data\nx = 1\n\n# %%\nprint(x)\n')
    kinds = [c["cell_type"] for c in nb["cells"]]
    assert kinds == ["code", "markdown", "code", "code"]
    assert "".join(nb["cells"][1]["source"]) == "# Title\nSome *text*."
    load = "".join(nb["cells"][2]["source"])
    assert "# Load data" in load and load.rstrip().endswith("x = 1") and load.startswith("# ===")
    assert "".join(nb["cells"][3]["source"]) == "print(x)"
    assert nb["nbformat"] == 4 and all(c.get("outputs") == [] for c in nb["cells"] if c["cell_type"] == "code")
    assert len({c["id"] for c in nb["cells"]}) == len(nb["cells"]) and nb["nbformat_minor"] >= 5


def test_docstring_only_preamble_is_dropped_when_cells_are_marked():
    nb = s2n.convert('"""Job docstring."""\n# %% [markdown]\n# # Title\n# %% Run\nx = 1\n')
    assert [c["cell_type"] for c in nb["cells"]] == ["markdown", "code"]


def test_unmarked_script_keeps_its_docstring_as_title(tmp_path):
    nb = s2n.convert('"""Job: does a thing.\n\nMore words."""\nimport os\nprint(1)\n')
    assert [c["cell_type"] for c in nb["cells"]] == ["markdown", "code"]
    assert "".join(nb["cells"][0]["source"]).startswith("Job: does a thing.")
    assert "".join(nb["cells"][1]["source"]) == "import os\nprint(1)"


def test_every_kaggle_job_converts():
    jobs = sorted((TOOLS.parent / "kaggle").glob("job_*.py"))
    assert jobs
    for job in jobs:
        nb = s2n.convert(job.read_text(encoding="utf-8"))
        code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        compile(code, str(job), "exec")  # the notebook's code, run top to bottom, is valid Python
        json.dumps(nb)
