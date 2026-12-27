"""scripts/33_ubipr_masks.py: UBIPr's official masks registered onto 20's crops.

Synthetic data: a high-resolution 'camera photograph' with texture and two eyes; UBIPr's photo of each eye class is a
downscaled, shifted cut of it (as in UBIPr, where the photo of class 2k-1 and 2k comes from the same photograph), the
ubipr1 eye images are other, larger cuts with their masks. The script must put each mask where the eye is in 20's crop
(compared with labels drawn directly in the photo), use _L for odd and _R for even classes, and reject an eye image
of another photograph."""
import importlib.util
import json
import os
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd
import pytest

from conftest import REPO

SCRIPT = os.path.join(REPO, "scripts", "33_ubipr_masks.py")
spec = importlib.util.spec_from_file_location("masks33", SCRIPT)
m33 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m33)
spec20 = importlib.util.spec_from_file_location("prep20t", os.path.join(REPO, "scripts", "20_prepare_ubipr.py"))
p20 = importlib.util.module_from_spec(spec20)
spec20.loader.exec_module(p20)

H, W = 1400, 2400                     # the camera photograph
EYES = {"L": (700, 760), "R": (1700, 760)}   # eye centres (x, y) in the photograph; L on the photo's left
A, B, R_IRIS = 170, 70, 55            # sclera half-axes, iris radius
DOWN = 0.42                           # UBIPr photo scale (photo px per photograph px)


def photograph(seed, gaze=0):
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), 150, np.uint8)
    for _ in range(1500):
        c = tuple(int(v) for v in rng.integers(40, 230, 3))
        x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
        cv2.circle(img, (x, y), int(rng.integers(4, 30)), c, -1)
    lab = np.zeros((H, W), np.uint8)                       # ubipr1 grey values: 0, 85 iris, 170 sclera, 255 brow
    for side, (cx, cy) in EYES.items():
        cv2.ellipse(img, (cx, cy), (A, B), 0, 0, 360, (235, 235, 230), -1)
        cv2.ellipse(lab, (cx, cy), (A, B), 0, 0, 360, 170, -1)
        ix = cx + (25 if side == "L" else -25) + gaze
        cv2.circle(img, (ix, cy), R_IRIS, (60, 90, 40), -1)
        cv2.circle(img, (ix, cy), 18, (10, 10, 10), -1)
        cv2.circle(lab, (ix, cy), R_IRIS, 85, -1)
        cv2.ellipse(img, (cx, cy - 140), (220, 25), 0, 0, 360, (40, 30, 25), -1)
        cv2.ellipse(lab, (cx, cy - 140), (220, 25), 0, 0, 360, 255, -1)
    for side, (cx, cy) in EYES.items():                    # the iris only inside the eye opening
        ix = cx + (25 if side == "L" else -25) + gaze
        keep_iris = np.zeros_like(lab)
        cv2.circle(keep_iris, (ix, cy), R_IRIS, 1, -1)
        opening = np.zeros_like(lab)
        cv2.ellipse(opening, (cx, cy), (A, B), 0, 0, 360, 1, -1)
        lab[(keep_iris == 1) & (opening == 0) & (lab == 85)] = 0
    return cv2.GaussianBlur(img, (3, 3), 0), lab


def ubipr_photo(img, lab, side):
    """UBIPr's photo of one eye: a cut around the eye, downscaled (and its labels, for the truth)."""
    cx, cy = EYES[side]
    x0, y0 = cx - 520 + (37 if side == "L" else -23), cy - 430
    cut, labcut = img[y0:y0 + 960, x0:x0 + 1190], lab[y0:y0 + 960, x0:x0 + 1190]
    size = (int(1190 * DOWN), int(960 * DOWN))
    return cv2.resize(cut, size, interpolation=cv2.INTER_AREA), cv2.resize(labcut, size, interpolation=cv2.INTER_NEAREST), (x0, y0)


def to_photo(pt, origin):
    return ((pt[0] - origin[0]) * DOWN, (pt[1] - origin[1]) * DOWN)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("m33")
    photos, single = tmp / "UBIPeriocular", tmp / "single_eye"
    photos.mkdir(), single.mkdir()
    rows, truth = [], {}
    for k, seed in ((1, 0), (2, 1)):                    # two photographs: classes 1/2 (person 1), 3/4 (person 3)
        img, lab = photograph(seed)
        odd = 2 * k - 1
        for side, cls in (("L", odd), ("R", odd + 1)):
            photo, labphoto, origin = ubipr_photo(img, lab, side)
            stem = f"C{cls}_S1_I1"
            cv2.imwrite(str(photos / f"{stem}.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cx, cy = EYES[side]
            ends = [(cx - A, cy), (cx + A, cy)]
            out_pt, in_pt = (ends[0], ends[1]) if side == "L" else (ends[1], ends[0])
            co, ci = to_photo(out_pt, origin), to_photo(in_pt, origin)
            iris = to_photo((cx + (25 if side == "L" else -25), cy), origin)
            box = p20.crop_box(co, ci)
            rows.append({"relpath": f"crops/{stem}.png", "class_id": cls, "person_id": odd, "session": 1,
                         "image_idx": 1, "usable": 1, "eye": side, "cam_distance": 8,
                         "corner_out_x": co[0], "corner_out_y": co[1], "corner_in_x": ci[0], "corner_in_y": ci[1],
                         "iris_x": iris[0], "iris_y": iris[1], "crop_x0": box[0], "crop_y0": box[1],
                         "crop_w": box[2], "crop_h": box[3]})
            # the truth: the photograph's labels in 20's crop, then the model geometry
            xs, ys = np.arange(box[0], box[0] + box[2]), np.arange(box[1], box[1] + box[3])
            patch = labphoto[np.clip(ys, 0, labphoto.shape[0] - 1)][:, np.clip(xs, 0, labphoto.shape[1] - 1)]
            crop = cv2.resize(patch, (240, 160), interpolation=cv2.INTER_NEAREST)
            truth[f"crops/{stem}.png"] = m33.to_model_geometry(m33.LUT[crop])
            # the ubipr1 eye image: a larger, differently framed cut of the photograph, named after the odd class
            ex0, ey0 = cx - 400 + (10 if side == "L" else 30), cy - 330
            eye, eyelab = img[ey0:ey0 + 620, ex0:ex0 + 900], lab[ey0:ey0 + 620, ex0:ex0 + 900]
            cv2.imwrite(str(single / f"C{odd}_S1_I1_{side}.jpg"), eye, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(single / f"C{odd}_S1_I1_{side}.png"), eyelab)
    # a crop whose eye image is of ANOTHER photograph (same name, wrong content): must be rejected
    img, lab = photograph(7)
    photo, _, origin = ubipr_photo(img, lab, "L")
    cv2.imwrite(str(photos / "C5_S1_I1.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 95])
    other, otherlab = photograph(99, gaze=-60)            # another photograph of the eye: other texture, other gaze
    cx, cy = EYES["L"]
    cv2.imwrite(str(single / "C5_S1_I1_L.jpg"), other[cy - 330:cy + 290, cx - 390:cx + 510])
    cv2.imwrite(str(single / "C5_S1_I1_L.png"), otherlab[cy - 330:cy + 290, cx - 390:cx + 510])
    co, ci = to_photo((cx - A, cy), origin), to_photo((cx + A, cy), origin)
    iris = to_photo((cx + 25, cy), origin)
    box = p20.crop_box(co, ci)
    rows.append({"relpath": "crops/C5_S1_I1.png", "class_id": 5, "person_id": 5, "session": 1, "image_idx": 1,
                 "usable": 1, "eye": "L", "cam_distance": 8, "corner_out_x": co[0], "corner_out_y": co[1],
                 "corner_in_x": ci[0], "corner_in_y": ci[1], "iris_x": iris[0], "iris_y": iris[1],
                 "crop_x0": box[0], "crop_y0": box[1], "crop_w": box[2], "crop_h": box[3]})
    # a crop with no eye image at all
    cv2.imwrite(str(photos / "C7_S2_I1.jpg"), photo)
    rows.append({**rows[-1], "relpath": "crops/C7_S2_I1.png", "class_id": 7, "person_id": 7, "session": 2})
    pd.DataFrame(rows).to_csv(tmp / "ubipr_manifest.csv", index=False)
    return tmp, truth


def test_eye_file_stem():
    assert m33.eye_file_stem(101, 1, 10) == "C101_S1_I10_L"
    assert m33.eye_file_stem(102, 2, 3) == "C101_S2_I3_R"


def test_masks_land_on_the_eye(data):
    tmp, truth = data
    s = m33.main(["--manifest", str(tmp / "ubipr_manifest.csv"), "--source", str(tmp / "UBIPeriocular"),
                  "--masks-dir", str(tmp / "single_eye"), "--out-dir", str(tmp / "out"), "--workers", "1"])
    qc = pd.read_csv(tmp / "out" / "qc_masks_ubipr.csv").set_index("relpath")
    assert s["crops"] == 6 and s["accepted"] == 4, qc[["status", "ncc", "iris_dist", "method"]]
    assert qc.loc["crops/C5_S1_I1.png", "status"] in ("low_ncc", "iris_off", "no_registration")
    assert qc.loc["crops/C7_S2_I1.png", "status"] == "no_mask_file"
    assert qc.loc["crops/C2_S1_I1.png", "eye_file"] == "C1_S1_I1_R.jpg"
    from src.xai.seg_masks import load_mask_file
    masks = load_mask_file(str(tmp / "out" / "masks_ubipr.npz"))
    assert masks["class_names"] == list(m33.CLASS_NAMES) and len(masks["relpaths"]) == 4
    for rel, i in masks["index"].items():
        got, want = masks["labels"][i], truth[rel]
        assert (got == want).mean() > 0.97, (rel, (got == want).mean())
        for part in ("iris", "sclera", "brow"):
            k = m33.CLASS_NAMES.index(part)
            inter = ((got == k) & (want == k)).sum()
            union = ((got == k) | (want == k)).sum()
            assert union > 50, (rel, part, 'absent from the crop: the test data should show every part')
            assert inter / union > 0.85, (rel, part, inter / union)
        assert not np.isin(got, [m33.CLASS_NAMES.index("lid"), m33.CLASS_NAMES.index("caruncle")]).any()
    assert s["by_status"]["ok"] == 4 and s["accepted_by_session"] == {"1": 4}


def test_sessions_and_relpaths_filters(data):
    tmp, _ = data
    pd.DataFrame({"relpath": ["crops/C1_S1_I1.png", "crops/C7_S2_I1.png"]}).to_csv(tmp / "sel.csv", index=False)
    # the command line, with two worker processes (as on Kaggle)
    r = subprocess.run([sys.executable, SCRIPT, "--manifest", str(tmp / "ubipr_manifest.csv"), "--source",
                        str(tmp / "UBIPeriocular"), "--masks-dir", str(tmp / "single_eye"), "--out-dir",
                        str(tmp / "out2"), "--workers", "2", "--relpaths", str(tmp / "sel.csv"), "--sessions", "1"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    s = json.loads((tmp / "out2" / "summary_masks_ubipr.json").read_text())
    assert s["crops"] == 1 and s["accepted"] == 1
