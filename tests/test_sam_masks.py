"""SAM 2.1 / SAM 3 eye masks (src/xai/sam_masks.py, scripts/31): prompts, combining, both segmenters on tiny
random-weight models (the hub is not needed), the mask file 18 scores, and the comparison table.
torch only: no TensorFlow is imported in this test process (18 runs in a subprocess)."""
import importlib.util
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import REPO
from src.xai import sam_masks as samm
from src.xai import seg_masks as sm

HAVE_SAM = all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers"))
if HAVE_SAM:                                # transformers >= 4.57 (SAM 3), checked without importing torch here
    from importlib import metadata
    HAVE_SAM = tuple(int(v) for v in metadata.version("transformers").split(".")[:2]) >= (4, 57)
needs_sam = pytest.mark.skipif(not HAVE_SAM, reason="torch / transformers with SAM 2 and SAM 3 not installed")
CLASSES = list(sm.CLASS_NAMES)


def _script():
    spec = importlib.util.spec_from_file_location("sam_31", os.path.join(REPO, "scripts", "31_sam_masks.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def eye(h=160, w=240, shift=0):
    """A synthetic native label map: brow band, lid band, sclera in two pieces around the iris, caruncle."""
    lab = np.zeros((h, w), np.uint8)
    lab[15:35, 40:200] = CLASSES.index("brow")
    lab[55:70, 30:210] = CLASSES.index("lid")
    lab[75:115, 50 + shift:190 + shift] = CLASSES.index("sclera")
    lab[70:120, 100 + shift:140 + shift] = CLASSES.index("iris")
    lab[85:100, 35 + shift:50 + shift] = CLASSES.index("caruncle")
    return lab


def test_interior_point_is_the_deepest_pixel():
    m = np.zeros((20, 30), bool)
    m[5:15, 2:12] = True
    x, y = samm.interior_point(m)
    assert 6 <= x <= 7 and 9 <= y <= 10
    with pytest.raises(ValueError):
        samm.interior_point(np.zeros((3, 3), bool))


def test_class_prompts_boxes_clicks_and_negatives():
    lab = eye()
    p = samm.class_prompts(lab, CLASSES, min_area=20, max_points=2, max_negatives=3, margin=2)
    assert set(p) == {"iris", "caruncle", "sclera", "lid", "brow"}
    assert p["iris"]["box"] == [98, 68, 141, 121]
    s = p["sclera"]                                       # two pieces: two clicks, the iris (inside the box) is negative
    assert s["labels"][:2] == [1, 1] and 0 in s["labels"]
    for (x, y), lbl in zip(s["points"], s["labels"]):        # clicks on the class, negatives on another class
        assert (lab[y, x] == CLASSES.index("sclera")) == (lbl == 1)
    assert [lab[y, x] for (x, y), lbl in zip(s["points"], s["labels"]) if lbl == 0] == [CLASSES.index("iris")]
    assert all(lab[y, x] == CLASSES.index("brow") for (x, y), l in zip(p["brow"]["points"], p["brow"]["labels"]) if l)
    tiny = np.zeros_like(lab)
    tiny[0:3, 0:3] = CLASSES.index("iris")
    assert samm.class_prompts(tiny, CLASSES, min_area=20) == {}


def test_combine_follows_the_priority():
    a, b = np.zeros((4, 4), bool), np.zeros((4, 4), bool)
    a[:2] = True
    b[1:3] = True
    out = samm.combine({"sclera": a, "iris": b}, (4, 4), CLASSES, ("iris", "sclera"))
    assert (out[0] == CLASSES.index("sclera")).all() and (out[1:3] == CLASSES.index("iris")).all()
    assert (out[3] == CLASSES.index("skin")).all()
    with pytest.raises(ValueError):
        samm.combine({"iris": np.zeros((3, 3), bool)}, (4, 4), CLASSES)


def test_parse_phrases():
    assert samm.parse_phrases("iris=iris;sclera=sclera|white of the eye") == {
        "iris": ("iris",), "sclera": ("sclera", "white of the eye")}
    with pytest.raises(ValueError):
        samm.parse_phrases("iris")


def _in_fresh_process(check):
    """torch cannot share a process with TensorFlow (conftest imports it): run tests/sam_tiny_checks.py."""
    run = subprocess.run([sys.executable, os.path.join(REPO, "tests", "sam_tiny_checks.py"), check],
                         capture_output=True, text=True, cwd=REPO)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    assert f"OK {check}" in run.stdout


@needs_sam
def test_sam2_gives_one_native_mask_per_prompted_class():
    _in_fresh_process("sam2")


@needs_sam
def test_sam3_text_prompts_give_native_masks():
    _in_fresh_process("sam3")


@needs_sam
def test_31_end_to_end_with_a_real_tiny_sam2():
    _in_fresh_process("script31")


def _image(seed=0):
    return np.random.default_rng(seed).integers(0, 256, (160, 240, 3), dtype=np.uint8)


class Oracle:
    """Stands in for SAM: returns the true masks (sam2 prompts / sam3 phrases are checked, not used)."""
    device = "cpu"

    def __init__(self, truth):
        self.truth, self.calls = truth, []

    def segment(self, image, prompts):
        lab = self.truth[image.tobytes()]
        self.calls.append(sorted(prompts))
        masks = {c: lab == CLASSES.index(c) for c in prompts if (lab == CLASSES.index(c)).any()}
        return masks, {c: 0.9 for c in prompts}


def _pack(tmp_path, n=4):
    """Label pack: native images and hand labels named like 18 expects; learned masks shifted by 6 px."""
    images, labels = tmp_path / "images", tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    relpaths, learned, truth = [], [], {}
    for k in range(n):
        r = f"iPhone_office_short/Phase1_left_eye/{100 + k}/{100 + k}_{k}_l_c.png"
        img, lab = _image(k), eye(shift=k)
        from PIL import Image
        Image.fromarray(img).save(images / sm.label_filename(r))
        sm.write_label_png(str(labels / sm.label_filename(r)), lab, colour=True)
        relpaths.append(r)
        learned.append(sm.to_model_geometry(eye(shift=k + 6)))
        truth[img.tobytes()] = lab
    sm.save_mask_file(str(tmp_path / "learned.npz"), relpaths, np.stack(learned))
    return images, labels, relpaths, truth


def test_31_writes_a_mask_file_that_18_scores_and_compare_ranks_it(tmp_path):
    script = _script()
    images, labels, relpaths, truth = _pack(tmp_path)
    oracle = Oracle(truth)
    out = tmp_path / "sam" / "masks_sam2.npz"
    script.main(["--method", "sam2", "--labels-dir", str(labels), "--images-dir", str(images),
                 "--prompt-masks", str(tmp_path / "learned.npz"), "--out", str(out),
                 "--overlays-dir", str(tmp_path / "ov")], segmenter=oracle)
    f = sm.load_mask_file(str(out))
    assert sorted(f["relpaths"]) == sorted(relpaths) and f["meta"]["method"] == "sam2"
    assert f["meta"]["prompt_masks_sha256"] and oracle.calls[0] == sorted(samm.DEFAULT_PRIORITY)
    for r in relpaths:                                         # the oracle's masks survive combining and resizing
        np.testing.assert_array_equal(f["labels"][f["index"][r]],
                                      sm.to_model_geometry(sm.read_label_png(str(labels / sm.label_filename(r)))[0]))
    table = pd.read_csv(str(out)[:-4] + ".csv")
    assert len(table) == len(relpaths) and (table.found.str.split().map(len) == 5).all()
    assert len(os.listdir(tmp_path / "ov")) == len(relpaths)

    script.main(["--method", "sam3", "--labels-dir", str(labels), "--images-dir", str(images),
                 "--phrases", "iris=iris;sclera=sclera|white of the eye", "--out", str(tmp_path / "s3.npz")],
                segmenter=oracle)
    assert sm.load_mask_file(str(tmp_path / "s3.npz"))["meta"]["phrases"]["sclera"] == ["sclera", "white of the eye"]

    for tag, masks in (("learned", tmp_path / "learned.npz"), ("sam2", out)):
        run = subprocess.run([sys.executable, os.path.join(REPO, "scripts", "18_validate_masks.py"),
                              "--labels-dir", str(labels), "--images-dir", str(images), "--masks", str(masks),
                              "--no-heuristic", "--n-boot", "50", "--out-dir", str(tmp_path / "val"), "--tag", tag],
                             capture_output=True, text=True)
        assert run.returncode == 0, run.stdout + run.stderr
    table, diff = script.main(["--compare", f"deeplabv3={tmp_path / 'val' / 'validation_learned.csv'},"
                               f"sam2={tmp_path / 'val' / 'validation_sam2.csv'}", "--out-dir", str(tmp_path / "val"),
                               "--n-boot", "50"])
    sam_iris = table[(table.source == "sam2") & (table.cls == "iris") & (table.space == "6 classes")]
    assert np.isclose(sam_iris.iou_mean.iloc[0], 1.0)
    d = diff[(diff.cls == "iris") & (diff.space == "6 classes")]
    assert d.iou_diff_mean.iloc[0] > 0                         # the oracle beats the shifted masks
    assert (tmp_path / "val" / "compare_blind.md").read_text().count("sam2") >= 2


def test_31_refuses_missing_inputs(tmp_path):
    script = _script()
    images, labels, relpaths, truth = _pack(tmp_path, n=2)
    with pytest.raises(SystemExit, match="needs --prompt-masks"):
        script.main(["--method", "sam2", "--labels-dir", str(labels), "--images-dir", str(images),
                     "--out", str(tmp_path / "x.npz")], segmenter=Oracle(truth))
    os.remove(images / sm.label_filename(relpaths[0]))
    with pytest.raises(SystemExit, match="not found"):
        script.main(["--method", "sam3", "--labels-dir", str(labels), "--images-dir", str(images),
                     "--out", str(tmp_path / "x.npz")], segmenter=Oracle(truth))
    with pytest.raises(SystemExit):
        script.main(["--method", "sam3", "--labels-dir", str(labels), "--out", str(tmp_path / "x.png")])
