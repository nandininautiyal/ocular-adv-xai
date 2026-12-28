"""scripts/36_skin_tone.py: ITA from the skin pixels of a mask, its categories, and the per-subject table."""
import importlib.util
import json
import os

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from conftest import REPO
from src.xai.seg_masks import save_mask_file

spec = importlib.util.spec_from_file_location("tone36", os.path.join(REPO, "scripts", "36_skin_tone.py"))
t36 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t36)


def lab_colour(L, a, b):
    """An sRGB colour (0..1) with the given CIELAB values (OpenCV's float convention)."""
    px = np.array([[[L, a, b]]], np.float32)
    return np.clip(cv2.cvtColor(px, cv2.COLOR_LAB2RGB)[0, 0], 0, 1)


def test_ita_and_categories():
    assert t36.category(60) == "very_light" and t36.category(-40) == "dark" and t36.category(20) == "tan"
    assert t36.category(float("nan")) is None
    for L, b in ((70, 15), (45, 20)):
        img = np.broadcast_to(lab_colour(L, 10, b), (64, 64, 3)).copy()
        ita, Lm, bm, n = t36.ita_of(img, np.ones((64, 64), bool))
        assert abs(ita - np.degrees(np.arctan((L - 50) / b))) < 1.5 and n == 64 * 64
    assert np.isnan(t36.ita_of(img, np.zeros((64, 64), bool))[0])


def test_script(tmp_path):
    rows, labels = [], []
    for i, (L, b) in enumerate(((75, 14), (72, 15), (40, 22), (42, 20))):       # subjects 1 (light), 2 (darker)
        img = np.broadcast_to(lab_colour(L, 10, b), (256, 256, 3)).copy()
        path = tmp_path / f"im{i}.png"
        Image.fromarray((img * 255).round().astype(np.uint8)).save(path)
        lab = np.zeros((256, 256), np.uint8)              # skin everywhere but an 'iris' disk
        cv2.circle(lab, (128, 128), 40, 1, -1)
        labels.append(lab)
        rows.append({"link_path": str(path), "relpath": f"r/im{i}.png", "true_subject": 1 + i // 2,
                     "device": "phone", "lighting": ["office", "dim"][i % 2]})
    pd.DataFrame(rows).to_csv(tmp_path / "c.csv", index=False)
    save_mask_file(tmp_path / "m.npz", [r["relpath"] for r in rows], np.stack(labels))
    s = t36.main(["--correct-csv", str(tmp_path / "c.csv"), "--masks", str(tmp_path / "m.npz"), "--out-dir",
                  str(tmp_path / "o"), "--tag", "t"])
    subj = pd.read_csv(tmp_path / "o" / "skin_tone_subjects_t.csv").set_index("true_subject")
    assert subj.loc[1, "ita"] > 50 > subj.loc[2, "ita"] and s["n_subjects"] == 2
    assert subj.loc[1, "ita_spread_across_conditions"] > 0
    img_rows = pd.read_csv(tmp_path / "o" / "skin_tone_t.csv")
    assert (img_rows.skin_pixels < 256 * 256 - np.pi * 40 ** 2).all()          # the iris is not skin
    assert json.loads((tmp_path / "o" / "skin_tone_t.json").read_text())["n_with_ita"] == 4
