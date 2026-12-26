"""scripts/35_mask_stability.py: shifted 22 runs compared with the unshifted one, on 22's real output (the tiny run of
tests/test_anatomical_shapley.py with and without --shift-part)."""
import importlib.util
import json
import os

import numpy as np
import pandas as pd

from conftest import REPO
from test_anatomical_shapley import inputs, script, common  # noqa: F401  (fixtures)

spec = importlib.util.spec_from_file_location("stab35", os.path.join(REPO, "scripts", "35_mask_stability.py"))
s35 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s35)


def run22(script, inputs, out, tag, shift=None):  # noqa: F811
    argv = common(inputs, out) + ["--max-images", "3", "--levels", "2", "--attacks", "pgd", "--defences", "none",
                                  "--steps", "2", "--batch-size", "3", "--workers", "1", "--seed", "3", "--tag", tag]
    if shift:
        argv += ["--shift-part", shift]
    script.main(argv)
    return out / f"rows_asa_{tag}.csv"


def test_stability_against_itself_and_a_shift(script, inputs, tmp_path):  # noqa: F811
    base = run22(script, inputs, tmp_path, "base")
    grown = run22(script, inputs, tmp_path, "iris+6", "iris:6")
    same = run22(script, inputs, tmp_path, "again")
    s = s35.main(["--base", str(base), "--shifted", f"iris+0={same},iris+6={grown}", "--out-dir",
                  str(tmp_path / "st"), "--tag", "t"])
    table = pd.read_csv(tmp_path / "st" / "stability_t.csv")
    zero = table[table["shift"] == "iris+0"]
    assert (zero.top_part_same == 1).all() and (zero.median_abs_dshare_part.abs() < 1e-9).all()
    six = table[(table["shift"] == "iris+6") & (table.kind == "clean")]
    assert len(six) and (six.median_darea_part > 0).all()          # the iris grew
    head = pd.read_csv(tmp_path / "st" / "stability_headline_t.csv")
    assert set(head["shift"]) == {"iris+0", "iris+6"}
    assert (head[head["shift"] == "iris+0"].sign_agreement == 1).all()
    assert json.loads((tmp_path / "st" / "stability_t.json").read_text())["groups"] == \
        ["iris", "sclera", "lid", "brow", "skin"]
