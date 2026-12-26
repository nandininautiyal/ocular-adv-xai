"""
scripts/35_mask_stability.py

Mask stability: how much do the ASA results depend on exactly where an imperfect mask puts each part's edge?
22 is run once with the masks as they are and once per --shift-part PART:PIXELS (the part's edge moved out, > 0, or
in, < 0, by that many pixels; src/xai/shapley.shift_part), on the same images with the same settings. This script
compares every shifted run with the unshifted one, row by row (same image, condition, attack, budget, defence,
hiding baseline, score and target):
  * rank agreement of the five part shares (Spearman over the present parts) and agreement of the top part;
  * the change of every part's share of the gap (oriented as 23 / src/xai/shapley.oriented_phi, divided by sum |phi|)
    and of the shifted part's own share, next to the change of its area;
  * the headline numbers: per part, the median attack-minus-clean share change (attack rows against the clean row of
    the same image, baseline and score) in the unshifted run and in the shifted run, and how often they agree in sign.

Usage:
  python scripts/35_mask_stability.py --base rows_asa_rvit.csv \
      --shifted iris+2=rows_asa_rvit_iris+2.csv,iris-2=rows_asa_rvit_iris-2.csv,... --out-dir stability --tag rvit
Writes stability_<tag>.csv (one row per shifted run, condition kind, baseline and score) and stability_<tag>.json.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from src.xai.shapley import rank_agreement  # noqa: E402

KEY = ["image_id", "condition", "attack", "adapted_to", "epsilon", "defence", "baseline", "score", "target_kind"]
CLEAN_KEY = ["image_id", "baseline", "score", "target_kind"]


def groups_of(rows):
    return [c[4:] for c in rows.columns if c.startswith("phi_")]


def shares(frame, names):
    phi = frame[[f"phi_{n}" for n in names]].to_numpy(float)
    sign = np.where(frame.v_full.to_numpy(float) < frame.v_empty.to_numpy(float), -1.0, 1.0)[:, None]
    total = np.abs(phi).sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, sign * phi / total, np.nan)


def present_of(frame, names):
    cols = [f"present_{n}" for n in names]
    if all(c in frame for c in cols):
        return frame[cols].fillna(False).astype(bool).to_numpy()
    return np.ones((len(frame), len(names)), bool)


def norm_key(frame):
    frame = frame.copy()
    for k in KEY:
        if k not in frame:
            frame[k] = np.nan
        frame[k] = frame[k].astype(object).where(frame[k].notna(), "-").astype(str)
    return frame


def attack_shift(frame, names):
    """Per attack row: share minus the clean row's share (same image, baseline, score, target kind)."""
    s = pd.DataFrame(shares(frame, names), columns=names, index=frame.index)
    clean = frame[frame.condition == "clean"]
    base = s.loc[clean.index].set_index(pd.MultiIndex.from_frame(clean[CLEAN_KEY]))
    att = frame[frame.condition == "attack"]
    idx = pd.MultiIndex.from_frame(att[CLEAN_KEY])
    ok = idx.isin(base.index)
    d = s.loc[att.index[ok]].to_numpy() - base.loc[idx[ok]].to_numpy()
    return pd.DataFrame(d, columns=names, index=att.index[ok])


def compare(base, shifted, name, part, names):
    b, s = norm_key(base), norm_key(shifted)
    m = b.merge(s, on=KEY, suffixes=("", "_s"), how="inner")
    if m.empty:
        raise SystemExit(f"{name}: no row matches the base run (same images and settings?)")
    sb = shares(m, names)
    shifted_view = pd.DataFrame({**{f"phi_{n}": m[f"phi_{n}_s"] for n in names},
                                 "v_full": m["v_full_s"], "v_empty": m["v_empty_s"]})
    ss = shares(shifted_view, names)
    pres = present_of(m, names)
    rho = np.array([rank_agreement(a, c, p) for a, c, p in zip(sb, ss, pres)])
    top_b = np.where(np.isfinite(sb).all(1), np.nanargmax(np.where(pres, sb, -np.inf), axis=1), -1)
    top_s = np.where(np.isfinite(ss).all(1), np.nanargmax(np.where(pres, ss, -np.inf), axis=1), -1)
    d = ss - sb
    m["rho"], m["top_same"] = rho, top_b == top_s
    for i, n in enumerate(names):
        m[f"dshare_{n}"] = d[:, i]
    if f"area_{part}" in m and f"area_{part}_s" in m:
        m["darea_part"] = m[f"area_{part}_s"] - m[f"area_{part}"]
    m["kind"] = m.condition
    out = []
    for (kind, baseline, score), g in m.groupby(["kind", "baseline", "score"]):
        out.append({"shift": name, "part": part, "kind": kind, "baseline": baseline, "score": score, "n": int(len(g)),
                    "median_rho": float(np.nanmedian(g.rho)) if g.rho.notna().any() else None,
                    "top_part_same": float(g.top_same.mean()),
                    "median_abs_dshare_part": float(np.nanmedian(np.abs(g[f"dshare_{part}"]))),
                    "median_dshare_part": float(np.nanmedian(g[f"dshare_{part}"])),
                    "max_median_abs_dshare_other": float(max(np.nanmedian(np.abs(g[f"dshare_{n}"]))
                                                             for n in names if n != part)),
                    "median_darea_part": float(np.nanmedian(g.darea_part)) if "darea_part" in g else None})
    # the headline: attack-minus-clean share changes, unshifted vs shifted
    hb, hs = attack_shift(b, names), attack_shift(s, names)
    head = []
    if len(hb) and len(hs):
        kb = b.loc[hb.index, KEY].astype(str).agg("|".join, axis=1)
        ks = s.loc[hs.index, KEY].astype(str).agg("|".join, axis=1)
        hb.index, hs.index = kb.values, ks.values
        common = hb.index.intersection(hs.index)
        hb, hs = hb.loc[common], hs.loc[common]
        meta = b.set_index(b[KEY].astype(str).agg("|".join, axis=1)).loc[common, ["attack", "epsilon", "baseline"]]
        for (att, eps, baseline), g in meta.groupby(["attack", "epsilon", "baseline"]):
            rows = g.index
            for n in names:
                x, y = hb.loc[rows, n].to_numpy(float), hs.loc[rows, n].to_numpy(float)
                ok = np.isfinite(x) & np.isfinite(y)
                if not ok.any():
                    continue
                head.append({"shift": name, "part": part, "attack": att, "epsilon": eps, "baseline": baseline,
                             "group": n, "n": int(ok.sum()), "median_shift_base": float(np.median(x[ok])),
                             "median_shift_shifted": float(np.median(y[ok])),
                             "sign_agreement": float(np.mean(np.sign(x[ok]) == np.sign(y[ok]))),
                             "same_sign_of_medians": bool(np.sign(np.median(x[ok])) == np.sign(np.median(y[ok])))})
    return out, head


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="rows_asa_<tag>.csv of the unshifted run")
    ap.add_argument("--shifted", required=True,
                    help="NAME=rows.csv,... with NAME = PART+PIXELS or PART-PIXELS (as given to 22 --shift-part)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="full")
    args = ap.parse_args(argv)
    base = pd.read_csv(args.base)
    names = groups_of(base)
    table, head = [], []
    for item in [x for x in args.shifted.split(",") if x.strip()]:
        name, _, path = item.partition("=")
        name = name.strip()
        part = name.replace("+", "-").split("-")[0] if name[0] != "-" else None
        if part not in names:
            raise SystemExit(f"--shifted {name!r}: name it PART+PIXELS or PART-PIXELS with PART in {names}")
        t, h = compare(base, pd.read_csv(path.strip()), name, part, names)
        table += t
        head += h
    os.makedirs(args.out_dir, exist_ok=True)
    table = pd.DataFrame(table)
    table.to_csv(os.path.join(args.out_dir, f"stability_{args.tag}.csv"), index=False)
    head = pd.DataFrame(head)
    head.to_csv(os.path.join(args.out_dir, f"stability_headline_{args.tag}.csv"), index=False)
    summary = {"tag": args.tag, "base": args.base, "groups": names,
               "clean": table[table.kind == "clean"].to_dict("records"),
               "headline_sign_agreement_median": float(head.sign_agreement.median()) if len(head) else None,
               "headline_medians_keep_sign": float(head.same_sign_of_medians.mean()) if len(head) else None}
    with open(os.path.join(args.out_dir, f"stability_{args.tag}.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    with pd.option_context("display.width", 200):
        print(table[table.kind == "clean"].round(3).to_string(index=False))
        if len(head):
            print(f"\nheadline (attack - clean share change): medians keep their sign in "
                  f"{summary['headline_medians_keep_sign']:.0%} of {len(head)} (attack, budget, baseline, part) cells")
    return summary


if __name__ == "__main__":
    main()
