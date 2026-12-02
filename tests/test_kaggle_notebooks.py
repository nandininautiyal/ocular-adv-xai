"""The Kaggle notebooks (notebooks/*.ipynb and notebooks/kaggle/*.ipynb) must stay runnable: every code cell
parses, and every script a cell calls exists. Shell (!) and magic (%) lines are left out of the parse.

Replaces test_train_notebook.py and test_train_anatomy_notebook.py, which checked train_cross_session.ipynb and
train_anatomy.ipynb: those notebooks were removed from main (3 Dec 2026) in favour of the numbered notebooks
1-6 run on Kaggle."""
import ast
import glob
import json
import os
import re

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NOTEBOOKS = sorted(glob.glob(os.path.join(REPO, "notebooks", "*.ipynb"))
                   + glob.glob(os.path.join(REPO, "notebooks", "kaggle", "*.ipynb")))
SCRIPT = re.compile(r"scripts/(\d\d_[A-Za-z0-9_]+\.py)")


def code_cells(path):
    with open(path, encoding="utf-8") as f:
        nb = json.load(f)
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            src = cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])
            yield src


def python_only(src):
    """The cell with every IPython shell / magic line replaced by `pass` at the same indent (so a block that
    holds only such lines still parses, and line numbers stay)."""
    out = []
    for line in src.splitlines():
        body = line.lstrip()
        out.append(line[:len(line) - len(body)] + "pass" if body.startswith(("!", "%")) else line)
    return "\n".join(out)


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: os.path.relpath(p, REPO))
def test_code_cells_parse(path):
    for i, src in enumerate(code_cells(path)):
        try:
            ast.parse(python_only(src))
        except SyntaxError as e:
            pytest.fail(f"{os.path.relpath(path, REPO)}, code cell {i}: {e}")


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: os.path.relpath(p, REPO))
def test_scripts_called_exist(path):
    # a notebook may carry a script it writes into the code itself (notebook 5 carries 25); those count as present
    cells = list(code_cells(path))
    carried = {m for src in cells for m in re.findall(r"f'\{REPO\}/scripts/(\d\d_[A-Za-z0-9_]+\.py)'", src)}
    called = {m for src in cells for m in SCRIPT.findall(src)}
    missing = [s for s in sorted(called - carried) if not os.path.exists(os.path.join(REPO, "scripts", s))]
    assert not missing, f"{os.path.relpath(path, REPO)} calls scripts that are not in scripts/: {missing}"
