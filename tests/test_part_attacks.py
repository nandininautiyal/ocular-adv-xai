"""src/attacks/regional.py and scripts/34_part_attacks.py on the tiny conftest model with the synthetic eye masks of
tests/test_anatomical_shapley.py: the perturbation stays inside its region and within the budget, the control has the
part's area, a full region is plain PGD, and the script's rows and summary follow their contract."""
import importlib.util
import json
import os

import numpy as np
import pandas as pd
import pytest

from conftest import REPO
from src.attacks.regional import masked_pgd, shifted_region
from src.attacks.whitebox import pgd
from test_anatomical_shapley import inputs, eye_labels  # noqa: F401  (fixture)

spec = importlib.util.spec_from_file_location("parts34", os.path.join(REPO, "scripts", "34_part_attacks.py"))
p34 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p34)


def test_masked_pgd_stays_in_its_region(model, images, labels):
    region = eye_labels(len(images)) == 1                       # the iris of each image
    eps = 8 / 255
    adv = masked_pgd(images, model, eps, region, label=labels, steps=3, seed=1)
    d = np.abs(adv - images)
    assert d[~region].max() == 0                                # nothing outside the iris changes
    assert d.max() <= eps + 1e-6 and d[region].max() > 0
    assert adv.min() >= 0 and adv.max() <= 1
    full = masked_pgd(images, model, eps, np.ones(images.shape[:3], bool), label=labels, steps=3, seed=1)
    np.testing.assert_allclose(full, pgd(images, model, eps, label=labels, steps=3, seed=1), atol=1e-6)


def test_shifted_region_keeps_area_and_moves_away():
    mask = np.zeros((256, 256), bool)
    mask[100:140, 90:170] = True
    moved, (dy, dx), overlap = shifted_region(mask, seed=[1, 2, 3])
    assert moved.sum() == mask.sum() and overlap <= 0.1 and (dy, dx) != (0, 0)
    again = shifted_region(mask, seed=[1, 2, 3])
    assert np.array_equal(again[0], moved)                      # seeded
    empty = shifted_region(np.zeros((8, 8), bool), seed=0)
    assert empty[0].sum() == 0


def test_script_rows_and_summary(inputs, tmp_path):  # noqa: F811
    s = p34.main(["--ckpt", str(inputs["ckpt"]), "--masks", str(inputs["masks"]), "--correct-csv",
                  str(inputs["csv"]), "--max-images", "4", "--levels", "4,16", "--steps", "2", "--parts",
                  "iris,lid,skin", "--batch-size", "3", "--n-boot", "50", "--out-dir", str(tmp_path), "--tag", "t"])
    rows = pd.read_csv(tmp_path / "rows_parts_t.csv")
    assert (rows.region == "clean").sum() == 4
    att = rows[rows.region != "clean"]
    assert set(att.region) == {"part", "control", "whole"} and set(att.levels) == {4, 16}
    # odd images have no lid (image_id = the row of the correct list): no lid attack on them; even images do
    lid = att[att.part == "lid"]
    sampled = set(rows.image_id)
    assert set(lid.image_id) == {i for i in sampled if i % 2 == 0} and len(lid)
    # the control matches the part's area and the changed pixels stay within the region
    part, ctrl = att[att.region == "part"], att[att.region == "control"]
    assert len(part) == len(ctrl)
    assert (part.changed_share <= part.area + 1e-9).all() and (ctrl.changed_share <= ctrl.area + 1e-9).all()
    assert ctrl[ctrl.part != "skin"].control_overlap.max() <= 0.1    # skin covers most of the image: it cannot move away
    # ASA columns on every row; the clean rows' game is the true class's margin
    for n in ("iris", "sclera", "lid", "brow", "skin"):
        assert rows[f"phi_{n}"].notna().all()
    clean = rows[rows.region == "clean"]
    total = clean[[f"phi_{n}" for n in ("iris", "sclera", "lid", "brow", "skin")]].sum(axis=1)
    np.testing.assert_allclose(total, clean.v_full - clean.v_empty, atol=1e-3)      # efficiency
    # the whole-image attack is at least as strong as any part at the same budget
    whole = att[att.region == "whole"].groupby("levels").success.mean()
    for lv, g in part.groupby("levels"):
        assert whole[lv] >= g.groupby("part").success.mean().max() - 1e-9
    summary = json.loads((tmp_path / "summary_parts_t.json").read_text())
    assert {"success", "part_minus_control", "smallest_fooling_levels", "asa_share_change"} <= set(summary)
    assert {r["region"] for r in summary["success"]} == {"part", "control", "whole"}
    assert all(0 <= r["lo"] <= r["rate"] <= r["hi"] <= 1 for r in summary["success"])
    pmc = {r["part"]: r for r in summary["part_minus_control"]}
    assert pmc["iris"]["median_control_overlap"] <= 0.1 and pmc["skin"]["control_is_separate"] is False
