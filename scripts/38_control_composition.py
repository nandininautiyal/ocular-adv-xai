"""
scripts/38_control_composition.py

Where did the part attacks' controls land? 34 compares an attack restricted to one eye part with the same region
moved elsewhere (src/attacks/regional.shifted_region, seed [seed, image_id, part index]), but does not record what
the moved region covers. A control of the lid that lands on the iris or sclera is not a neutral region, and a part
"harder to attack than its control" may only mean the control fell on a weaker part.

This script (CPU, no model) rebuilds every control exactly as 34 did, from the same mask file and seed, checks that
each part's area equals 34's `area` (the right masks for the right images) and that the control's overlap with its
part equals 34's `control_overlap` (a weak check of the seed: most controls overlap their part by 0 whatever the
offset), and records the share of the control on each part group
(and on pixels in no group: unknown labels, classes outside every group).
It then redoes 34's paired comparison (success rate, part minus control) per part and budget on three sets of
images: all; controls that fall mostly on skin (share on the other eye parts <= --max-eye); controls that fall
mostly on other eye parts (share > --max-eye).

Usage (Kaggle CPU or laptop, with the mask file used by 34):
  python scripts/38_control_composition.py --rows parts/rows_parts_rcnn.csv,parts/rows_parts_rvit.csv \
      --masks masks_asa_pool.npz --out-dir parts_controls
Writes control_composition.csv (one row per image and part), parts_by_control.csv (the comparisons) and
parts_by_control.json.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from src.attacks.regional import shifted_region  # noqa: E402
from src.xai.seg_masks import load_mask_file  # noqa: E402
from src.xai.shapley import DEFAULT_GROUPS, group_masks, normalise_groups  # noqa: E402

EYE_PARTS = ("iris", "sclera", "lid", "brow")


def paired_bootstrap(a, b, n_boot, seed):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0:
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    d = a - b
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1) if n_boot else np.array([d.mean()])
    return {"n": int(len(d)), "mean": float(d.mean()), "lo": float(np.percentile(boots, 2.5)),
            "hi": float(np.percentile(boots, 97.5))}


def composition(mf, relpath, image_id, groups, names, seed):
    """One row per part: the control's overlap with its part and its share on every group."""
    gms = group_masks(mf["labels"][mf["index"][relpath]], mf["class_names"], groups)
    out = []
    for p, part in enumerate(names):
        region = np.asarray(gms[p], bool)
        moved, shift, overlap = shifted_region(region, seed=[seed, int(image_id), p])
        area = moved.sum()
        row = {"image_id": int(image_id), "relpath": relpath, "part": part, "part_area_rebuilt": float(region.mean()),
               "control_overlap_rebuilt": overlap,
               "shift_dy": shift[0], "shift_dx": shift[1], "area_pixels": int(area)}
        for q, other in enumerate(names):
            row[f"share_{other}"] = float((moved & np.asarray(gms[q], bool)).sum() / area) if area else np.nan
        row["share_no_group"] = (1.0 - sum(row[f"share_{o}"] for o in names)) if area else np.nan   # unknown pixels
        row["share_other_eye_parts"] = (sum(row[f"share_{o}"] for o in EYE_PARTS if o != part)
                                        if area else np.nan)
        out.append(row)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", required=True, help="34's rows_parts_<tag>.csv, comma-separated (one per model)")
    ap.add_argument("--masks", required=True, help="the mask file 34 used")
    ap.add_argument("--seed", type=int, default=2, help="34's --seed")
    ap.add_argument("--max-eye", type=float, default=0.1,
                    help="a control is 'on skin' when at most this share of it lies on the other eye parts")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out-dir", default="parts_controls")
    args = ap.parse_args(argv)

    groups = normalise_groups(DEFAULT_GROUPS)
    names = [n for n, _ in groups]
    mf = load_mask_file(args.masks)
    frames = {}
    for path in [p.strip() for p in args.rows.split(",") if p.strip()]:
        tag = os.path.basename(path)[len("rows_parts_"):-len(".csv")] if os.path.basename(path).startswith(
            "rows_parts_") else os.path.basename(path)
        frames[tag] = pd.read_csv(path)
    images = pd.concat([f[["image_id", "relpath"]] for f in frames.values()]).drop_duplicates()
    images["relpath"] = images.relpath.astype(str).str.replace("\\", "/", regex=False)
    missing = [r for r in images.relpath if r not in mf["index"]]
    if missing:
        raise SystemExit(f"--masks has no mask for {len(missing)} images, e.g. {missing[:3]}")
    comp = pd.DataFrame([r for img in images.itertuples()
                         for r in composition(mf, img.relpath, img.image_id, groups, names, args.seed)])
    os.makedirs(args.out_dir, exist_ok=True)
    comp.to_csv(os.path.join(args.out_dir, "control_composition.csv"), index=False)

    results, checks = [], {}
    for tag, rows in frames.items():
        att = rows[rows.region.isin(["part", "control"])].copy()
        ctrl = att[att.region == "control"].merge(comp, on=["image_id", "part"], how="left")
        area_gap = (ctrl.area.astype(float) - ctrl.part_area_rebuilt).abs().max()
        gap = (ctrl.control_overlap.astype(float) - ctrl.control_overlap_rebuilt).abs().max()
        checks[tag] = {"max_area_difference": float(area_gap), "max_overlap_difference": float(gap),
                       "rows": int(len(ctrl))}
        if not area_gap < 1e-9:
            raise SystemExit(f"{tag}: the parts rebuilt from --masks differ from 34's (area gap {area_gap}): "
                             "not the mask file 34 used")
        if not gap < 1e-9:
            raise SystemExit(f"{tag}: rebuilt controls differ from 34's (overlap gap {gap}); same mask file and seed?")
        key = ["image_id", "part", "levels"]
        joined = att[att.region == "part"].set_index(key).join(
            ctrl.set_index(key)[["success", "share_other_eye_parts", "share_skin"]], rsuffix="_ctrl", how="inner")
        for (part, lev), g in joined.groupby(level=["part", "levels"]):
            if part == "skin":
                continue                                   # skin's control cannot leave skin (34)
            on_skin = g.share_other_eye_parts <= args.max_eye
            for subset, h in (("all", g), ("control_on_skin", g[on_skin]), ("control_on_eye_parts", g[~on_skin])):
                r = paired_bootstrap(h.success.astype(float), h.success_ctrl.astype(float), args.n_boot, args.seed)
                results.append({"model": tag, "part": part, "levels": int(lev), "controls": subset, **r,
                                "part_rate": float(h.success.mean()) if len(h) else None,
                                "control_rate": float(h.success_ctrl.mean()) if len(h) else None,
                                "median_control_share_on_eye_parts": float(h.share_other_eye_parts.median())
                                if len(h) else None})
    res = pd.DataFrame(results)
    res.to_csv(os.path.join(args.out_dir, "parts_by_control.csv"), index=False)
    by_part = comp[comp.part.isin(EYE_PARTS)].groupby("part")
    summary = {"checks": checks, "max_eye": args.max_eye, "seed": args.seed,
               "mean_control_share": {p: {c: float(g[f"share_{c}"].mean()) for c in names} for p, g in by_part},
               "controls_on_skin_share": {p: float((g.share_other_eye_parts <= args.max_eye).mean())
                                          for p, g in by_part}}
    with open(os.path.join(args.out_dir, "parts_by_control.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary["controls_on_skin_share"], indent=1))
    return summary


if __name__ == "__main__":
    main()
