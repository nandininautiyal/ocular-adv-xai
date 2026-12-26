"""
scripts/36_skin_tone.py

Skin tone of every image (for the fairness analysis): the Individual Typology Angle (ITA, Chardon et al., 1991),
ITA = arctan((L* - 50) / b*) * 180 / pi in CIELAB, the median over the image's skin pixels (the mask's 'skin' class,
eroded by --erode pixels so that eye, brow and lash edges stay out), and per subject the median over its images.
Categories (Chardon et al.; Del Bino & Bernerd, 2013): very light > 55, light 41-55, intermediate 28-41,
tan 10-28, brown -30-10, dark < -30.

ITA measured on photographs depends on the light and the camera (white balance, exposure): VISOB's three phones and
three lighting conditions shift it. The script therefore also writes the per-subject median within each device and
lighting, and the spread between them; use the subject median (or a within-condition median) as the group variable,
and report the camera / light dependence as a limitation.

Usage:
  python scripts/36_skin_tone.py --correct-csv asa_images.csv --masks masks_asa_pool.npz --out-dir fairness --tag visob
Writes skin_tone_<tag>.csv (image rows), skin_tone_subjects_<tag>.csv and skin_tone_<tag>.json. No pixels are saved.
"""
import argparse
import importlib.util
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from src.xai.seg_masks import load_mask_file  # noqa: E402

BINS = [(-np.inf, -30, "dark"), (-30, 10, "brown"), (10, 28, "tan"), (28, 41, "intermediate"), (41, 55, "light"),
        (55, np.inf, "very_light")]


def category(ita):
    if not np.isfinite(ita):
        return None
    for lo, hi, name in BINS:
        if lo < ita <= hi:
            return name
    return None


def ita_of(image_rgb01, skin, min_pixels=200):
    """Median ITA (degrees), median L* and b* over the skin pixels; NaN with fewer than *min_pixels*."""
    if skin.sum() < min_pixels:
        return float("nan"), float("nan"), float("nan"), int(skin.sum())
    lab = cv2.cvtColor(np.asarray(image_rgb01, np.float32), cv2.COLOR_RGB2LAB)      # L in 0..100, b in about +-127
    L, b = lab[..., 0][skin], lab[..., 2][skin]
    ita = np.degrees(np.arctan2(L - 50.0, b))          # arctan((L-50)/b) for b > 0, the usual case on skin
    return float(np.median(ita)), float(np.median(L)), float(np.median(b)), int(skin.sum())


def _loader():
    spec = importlib.util.spec_from_file_location("adaptive14", os.path.join(REPO, "scripts", "14_adaptive_attacks.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--correct-csv", required=True, help="image list with relpath, link_path and true_subject")
    ap.add_argument("--masks", required=True, help="256 x 256 mask file (17 / 33)")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--erode", type=int, default=3, help="pixels taken off the skin mask's edge")
    ap.add_argument("--min-pixels", type=int, default=200)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="full")
    args = ap.parse_args(argv)
    loader = _loader()
    df = pd.read_csv(args.correct_csv)
    df["relpath"] = df.relpath.map(lambda r: str(r).replace("\\", "/"))
    mf = load_mask_file(args.masks)
    df = df[df.relpath.isin(mf["index"])].drop_duplicates("relpath")
    if df.empty:
        raise SystemExit("no image of --correct-csv has a mask in --masks")
    skin_id = mf["class_names"].index("skin")
    kernel = np.ones((2 * args.erode + 1,) * 2, np.uint8) if args.erode > 0 else None
    rows = []
    for r in df.itertuples():
        img = loader.load_image(loader.resolve_path(r, args.data_root))
        skin = (mf["labels"][mf["index"][r.relpath]] == skin_id).astype(np.uint8)
        if kernel is not None:
            skin = cv2.erode(skin, kernel)
        ita, L, b, n = ita_of(img, skin.astype(bool), args.min_pixels)
        rows.append({"relpath": r.relpath, "true_subject": getattr(r, "true_subject", None),
                     "device": getattr(r, "device", None), "lighting": getattr(r, "lighting", None),
                     "ita": ita, "L": L, "b": b, "skin_pixels": n, "ita_category": category(ita)})
    rows = pd.DataFrame(rows)
    subj = rows.groupby("true_subject").agg(ita=("ita", "median"), n_images=("ita", "size")).reset_index()
    cond = rows.groupby(["true_subject", "device", "lighting"], dropna=False).ita.median().reset_index()
    spread = cond.groupby("true_subject").ita.agg(lambda x: float(np.nanmax(x) - np.nanmin(x)) if x.notna().any()
                                                  else float("nan")).rename("ita_spread_across_conditions")
    subj = subj.merge(spread.reset_index(), on="true_subject", how="left")
    subj["ita_category"] = subj.ita.map(category)
    os.makedirs(args.out_dir, exist_ok=True)
    rows.to_csv(os.path.join(args.out_dir, f"skin_tone_{args.tag}.csv"), index=False)
    subj.to_csv(os.path.join(args.out_dir, f"skin_tone_subjects_{args.tag}.csv"), index=False)
    by_cond = rows.groupby(["device", "lighting"], dropna=False).ita.median().reset_index()
    summary = {"tag": args.tag, "n_images": int(len(rows)), "n_with_ita": int(rows.ita.notna().sum()),
               "n_subjects": int(len(subj)), "subject_categories": subj.ita_category.value_counts().to_dict(),
               "image_categories": rows.ita_category.value_counts().to_dict(),
               "median_ita_by_device_lighting": by_cond.to_dict("records"),
               "median_subject_spread_across_conditions": float(subj.ita_spread_across_conditions.median()),
               "erode": args.erode, "bins": [[lo, hi, n] for lo, hi, n in BINS]}
    with open(os.path.join(args.out_dir, f"skin_tone_{args.tag}.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(json.dumps({k: summary[k] for k in ("n_images", "n_with_ita", "n_subjects", "subject_categories",
                                              "median_subject_spread_across_conditions")}, indent=1))
    return summary


if __name__ == "__main__":
    main()
