"""scripts/38_control_composition.py: the part attacks' controls rebuilt from the mask file and seed (no model).
The rebuilt overlap must equal 34's, the shares on the groups sum to one, and the comparison is split by where
the control landed."""
import importlib.util
import json
import os

import numpy as np
import pandas as pd
import pytest

from conftest import REPO
from test_anatomical_shapley import inputs  # noqa: F401  (fixture)


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, "scripts", file))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


p34 = _load("parts34c", "34_part_attacks.py")
s38 = _load("ctrl38", "38_control_composition.py")


@pytest.fixture(scope="module")
def parts_rows(inputs, tmp_path_factory):  # noqa: F811
    out = tmp_path_factory.mktemp("p34")
    p34.main(["--ckpt", str(inputs["ckpt"]), "--masks", str(inputs["masks"]), "--correct-csv", str(inputs["csv"]),
              "--max-images", "4", "--levels", "8", "--steps", "2", "--parts", "iris,sclera,lid,skin",
              "--no-asa", "--no-whole", "--batch-size", "4", "--n-boot", "20", "--out-dir", str(out), "--tag", "m"])
    return out / "rows_parts_m.csv"


def test_controls_rebuilt_exactly(inputs, parts_rows, tmp_path):  # noqa: F811
    s = s38.main(["--rows", str(parts_rows), "--masks", str(inputs["masks"]), "--n-boot", "50",
                  "--out-dir", str(tmp_path)])
    assert s["checks"]["m"]["max_overlap_difference"] < 1e-9 and s["checks"]["m"]["rows"] > 0
    assert s["checks"]["m"]["max_area_difference"] < 1e-9
    comp = pd.read_csv(tmp_path / "control_composition.csv")
    shares = comp[[c for c in comp.columns if c.startswith("share_") and c != "share_other_eye_parts"]]
    full = comp.area_pixels > 0
    np.testing.assert_allclose(shares[full].sum(axis=1), 1.0, atol=1e-9)   # groups + 'no group' cover the control
    assert (comp.loc[full, "share_no_group"] >= -1e-12).all()
    for r in comp[full].itertuples():
        # the control's share on its own part is the overlap 34 reported
        assert getattr(r, f"share_{r.part}") == pytest.approx(r.control_overlap_rebuilt)
    res = pd.read_csv(tmp_path / "parts_by_control.csv")
    assert set(res.controls) == {"all", "control_on_skin", "control_on_eye_parts"} and "skin" not in set(res.part)
    for (_, _, lv), g in res.groupby(["model", "part", "levels"]):
        n = g.set_index("controls").n
        assert n["all"] == n["control_on_skin"] + n["control_on_eye_parts"]
    assert json.loads((tmp_path / "parts_by_control.json").read_text())["max_eye"] == 0.1


def test_other_mask_file_is_caught(inputs, parts_rows, tmp_path):  # noqa: F811
    from src.xai.seg_masks import load_mask_file, save_mask_file
    mf = load_mask_file(str(inputs["masks"]))
    labels = mf["labels"].copy()
    labels[:, :40, :] = 0                                    # a different segmentation of the same images
    other = tmp_path / "other.npz"
    save_mask_file(other, mf["relpaths"], labels, mf["class_names"], {"model": "other"})
    with pytest.raises(SystemExit, match="not the mask file 34 used"):
        s38.main(["--rows", str(parts_rows), "--masks", str(other), "--n-boot", "0", "--out-dir", str(tmp_path)])
