"""
scripts/34_part_attacks.py

Part-restricted attacks: which anatomical part is the weak spot? PGD whose perturbation may only touch one part
(iris, sclera + caruncle, lid, brow, skin: the ASA groups of 22), at several budgets, against two controls:
  * control: the same region moved elsewhere in the image (same area and shape; src/attacks/regional.shifted_region),
    so a part that is easier to attack than its control is a weak spot because of WHAT it is, not how big it is;
  * whole: unrestricted PGD at the same budget (the ceiling).
For every attacked image, the exact part Shapley values (ASA: blur hiding, margin score of the true class, the same
game as 22) say where the evidence for the true identity went.

Images: as 22 / 24 (04's correct list sampled per class, seeded), each with a 256 x 256 mask in --masks (17's or 33's
file). Budgets are whole 8-bit levels; a part covers a small share of the image, so the default grid goes higher
than 22's (2 to 32 levels). Every adversarial image is rounded to the 8-bit grid within the budget (budget.quantise).

Writes
  rows_parts_<tag>.csv      one row per image and attack: part, region (part / control / whole / clean), levels,
                            area, overlap of the control with its part, success, margins, changed-pixel share and
                            phi_<group> / v_full / v_empty of the true-class ASA (clean rows too)
  summary_parts_<tag>.json  success rate with Wilson 95 % CI per part, region and budget; part minus control
                            (paired, bootstrap CI); median smallest budget that fools per part; the change of the
                            attacked part's ASA share (attack minus clean; part minus control)

Usage (Kaggle; masks of the ASA pool as in 22):
  python scripts/34_part_attacks.py --ckpt M.keras --masks masks_asa_pool.npz --correct-csv asa_images.csv \
      --per-class 1 --max-images 100 --out-dir /kaggle/working/parts --tag rvit
"""
import argparse
import importlib.util
import json
import os
import sys
import time

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import tensorflow as tf  # noqa: E402

from src.attacks.budget import levels_to_epsilon, quantise  # noqa: E402
from src.attacks.regional import masked_pgd, shifted_region  # noqa: E402
from src.xai.seg_masks import load_mask_file  # noqa: E402
from src.xai.shapley import DEFAULT_GROUPS, asa, group_masks, make_cache, normalise_groups  # noqa: E402


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", "").replace("-", "_"),
                                                  os.path.join(REPO, "scripts", name))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_ADAPTIVE = _load_script("14_adaptive_attacks.py")
BASE_COLS = ["image_id", "link_path", "relpath", "true_idx", "true_subject", "eye", "device", "lighting", "phase"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, mid - half), min(1.0, mid + half)


def paired_bootstrap(a, b, n_boot, seed):
    """Mean of a - b with a percentile 95 % CI over images (a, b paired, NaN pairs dropped)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) == 0:
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    d = a - b
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1) if n_boot else np.array([d.mean()])
    return {"n": int(len(d)), "mean": float(d.mean()), "lo": float(np.percentile(boots, 2.5)),
            "hi": float(np.percentile(boots, 97.5))}


def oriented_shares(phi, v_full, v_empty):
    """ASA shares of the true-class gap (sign-oriented as src/xai/shapley.oriented_phi, divided by sum |phi|)."""
    phi = np.asarray(phi, float)
    sign = -1.0 if v_full < v_empty else 1.0
    total = np.abs(phi).sum()
    return sign * phi / total if total > 0 else np.full_like(phi, np.nan)


def margins(model, images, labels, batch_size=32):
    logits = np.concatenate([_ADAPTIVE.predict_logits(model, images[i:i + batch_size])
                             for i in range(0, len(images), batch_size)])
    return _ADAPTIVE.margins(logits, labels), logits.argmax(1)


def summarise(rows, names, n_boot, seed):
    out = {"success": [], "part_minus_control": [], "smallest_fooling_levels": {}, "asa_share_change": []}
    att = rows[rows.region != "clean"]
    for (part, region, lev), g in att.groupby(["part", "region", "levels"], dropna=False):
        p, lo, hi = wilson(int(g.success.sum()), len(g))
        out["success"].append({"part": part, "region": region, "levels": int(lev), "n": int(len(g)),
                               "rate": p, "lo": lo, "hi": hi, "median_area": float(g.area.median())})
    key = ["image_id", "part", "levels"]
    part_rows = att[att.region == "part"].set_index(key)
    ctrl_rows = att[att.region == "control"].set_index(key)
    joined = part_rows.join(ctrl_rows, rsuffix="_ctrl", how="inner")
    clean = rows[rows.region == "clean"].set_index("image_id")
    for (part, lev), g in joined.groupby(level=["part", "levels"]):
        res = paired_bootstrap(g.success.astype(float), g.success_ctrl.astype(float), n_boot, seed)
        overlap = float(g.control_overlap_ctrl.astype(float).median())
        res.update({"part": part, "levels": int(lev), "what": "success rate, part minus its shifted control",
                    "median_control_overlap": overlap, "control_is_separate": bool(overlap <= 0.25)})
        out["part_minus_control"].append(res)
        # the attacked part's own ASA share: attack minus clean, for the part and for its control region
        p = names.index(part)
        share = lambda r: oriented_shares([r[f"phi_{n}"] for n in names], r["v_full"], r["v_empty"])[p]  # noqa
        d_part, d_ctrl = [], []
        for (img, _, _), r in g.iterrows():
            if img not in clean.index:
                continue
            c = clean.loc[img]
            base = share(c)
            d_part.append(share(r) - base)
            d_ctrl.append(share({f"phi_{n}": r[f"phi_{n}_ctrl"] for n in names}
                                | {"v_full": r["v_full_ctrl"], "v_empty": r["v_empty_ctrl"]}) - base)
        res = paired_bootstrap(d_part, d_ctrl, n_boot, seed)
        res.update({"part": part, "levels": int(lev), "median_change_part": float(np.nanmedian(d_part)) if d_part else None,
                    "median_change_control": float(np.nanmedian(d_ctrl)) if d_ctrl else None,
                    "what": "change of the attacked part's ASA share (attack minus clean): part attack minus control"})
        out["asa_share_change"].append(res)
    for (part, region), g in att.groupby(["part", "region"]):
        first = g[g.success].groupby("image_id").levels.min()
        smallest = first.reindex(g.image_id.unique())                      # NaN: not fooled at any budget
        out["smallest_fooling_levels"][f"{part}/{region}"] = {
            "n": int(len(smallest)), "fooled_at_some_budget": int(smallest.notna().sum()),
            "median_levels_among_fooled": float(smallest.median()) if smallest.notna().any() else None}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--masks", required=True, help="256 x 256 mask file (17 / 33), looked up by relpath")
    ap.add_argument("--correct-csv", required=True, help="04's correct list (or the notebook's common ASA list)")
    ap.add_argument("--data-root", default=None, help="data root, if link_path no longer exists")
    ap.add_argument("--per-class", type=int, default=1)
    ap.add_argument("--max-images", type=int, default=100)
    ap.add_argument("--exclude-from", default=None, help="CSV with link_path: images not to use (e.g. a smoke run)")
    ap.add_argument("--seed", type=int, default=2, help="sampling seed (22's notebooks use 2)")
    ap.add_argument("--parts", default="iris,sclera,lid,brow,skin", help="ASA groups to attack, one at a time")
    ap.add_argument("--levels", default="2,4,8,16,32", help="budgets in 8-bit levels")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--min-area", type=float, default=0.005, help="skip a part covering less of the image")
    ap.add_argument("--no-control", action="store_true", help="skip the shifted-region control")
    ap.add_argument("--no-whole", action="store_true", help="skip unrestricted PGD")
    ap.add_argument("--no-asa", action="store_true", help="skip the ASA of the attacked images")
    ap.add_argument("--asa-method", default="blur", help="hiding method of the ASA game (22's blur)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--asa-batch-size", type=int, default=64)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out-dir", default="/kaggle/working/parts")
    ap.add_argument("--tag", default="full")
    args = ap.parse_args(argv)

    groups = normalise_groups(DEFAULT_GROUPS)
    names = [n for n, _ in groups]
    parts = [p.strip() for p in args.parts.split(",") if p.strip()]
    bad = [p for p in parts if p not in names]
    if bad:
        ap.error(f"--parts: unknown {bad}; the groups are {names}")
    try:
        levels = sorted({int(v) for v in args.levels.split(",") if v.strip()})
        epsilons = {lv: levels_to_epsilon(lv) for lv in levels}
    except ValueError as err:
        ap.error(f"--levels: {err}")

    df = pd.read_csv(args.correct_csv)
    if args.exclude_from:
        seen = set(pd.read_csv(args.exclude_from, usecols=["link_path"]).link_path)
        df = df[~df.link_path.isin(seen)]
    if df.empty:
        raise SystemExit("no images to sample")
    df = _ADAPTIVE.sample_images(df, args.per_class, args.seed, args.max_images)
    df["relpath"] = df.relpath.map(lambda r: str(r).replace("\\", "/"))
    mf = load_mask_file(args.masks)
    missing = [r for r in df.relpath if r not in mf["index"]]
    if missing:
        raise SystemExit(f"--masks has no mask for {len(missing)} sampled images, e.g. {missing[:3]}")
    class_names = mf["class_names"]

    for g in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass
    model = _ADAPTIVE.load_checkpoint(args.ckpt)
    print(f"loaded {args.ckpt} | {len(df)} images, {df.true_idx.nunique()} classes | parts {parts} | levels {levels} "
          f"| {args.steps} steps | control {not args.no_control} | whole {not args.no_whole} | ASA {not args.no_asa}",
          flush=True)
    base_cols = [c for c in BASE_COLS if c in df.columns]
    rows, t0 = [], time.time()

    def explain(images, labels, masks_list):
        out = []
        for img, lab, gm in zip(images, labels, masks_list):
            r = asa(model, img, None, class_names, groups, target=int(lab), method=args.asa_method, score="margin",
                    batch_size=args.asa_batch_size, masks=gm, cache=make_cache(img, [args.asa_method]), workers=4)
            out.append({**{f"phi_{n}": float(v) for n, v in zip(names, r["phi"])},
                        "v_full": r["v_full"], "v_empty": r["v_empty"]})
        return out

    for start in range(0, len(df), args.batch_size):
        batch = df.iloc[start:start + args.batch_size]
        clean = np.stack([_ADAPTIVE.load_image(_ADAPTIVE.resolve_path(r, args.data_root)) for r in batch.itertuples()])
        labels = batch.true_idx.to_numpy()
        base = batch[base_cols].to_dict("records")
        gms = [group_masks(mf["labels"][mf["index"][r]], class_names, groups) for r in batch.relpath]
        m_clean, pred = margins(model, clean, labels)
        if (pred != labels).any():
            print(f"  WARNING: {(pred != labels).sum()} 'correct' images are misclassified now")
        expl = explain(clean, labels, gms) if not args.no_asa else [{}] * len(batch)
        for b, e, mc in zip(base, expl, m_clean):
            rows.append({**b, "part": None, "region": "clean", "levels": 0, "area": 1.0, "control_overlap": None,
                         "success": False, "margin_clean": float(mc), "margin_adv": float(mc), "changed_share": 0.0,
                         **e})
        jobs = []                                   # (part, region, per-image region masks, overlaps, usable)
        for part in parts:
            p = names.index(part)
            region = np.stack([gm[p] for gm in gms])
            area = region.reshape(len(region), -1).mean(1)
            usable = area >= args.min_area
            jobs.append((part, "part", region, [None] * len(batch), usable, area))
            if not args.no_control:
                ctrl, overlap = [], []
                for i, (rid, reg) in enumerate(zip(batch.image_id, region)):
                    moved, _, ov = shifted_region(reg, seed=[args.seed, int(rid), p])
                    ctrl.append(moved)
                    overlap.append(ov)
                jobs.append((part, "control", np.stack(ctrl), overlap, usable, area))
        if not args.no_whole:
            full = np.ones((len(batch),) + clean.shape[1:3], bool)
            jobs.append(("whole", "whole", full, [None] * len(batch), np.ones(len(batch), bool),
                         np.ones(len(batch))))
        for part, kind, region, overlap, usable, area in jobs:
            idx = np.flatnonzero(usable)
            if not len(idx):
                continue
            for lv in levels:
                eps = epsilons[lv]
                adv = masked_pgd(clean[idx], model, eps, region[idx], label=labels[idx], steps=args.steps,
                                 seed=args.seed + start)
                adv = quantise(adv, clean[idx], eps)
                adv = np.where(region[idx][..., None], adv, clean[idx])
                m_adv, pred_adv = margins(model, adv, labels[idx])
                expl = explain(adv, labels[idx], [gms[i] for i in idx]) if not args.no_asa else [{}] * len(idx)
                for j, i in enumerate(idx):
                    rows.append({**base[i], "part": part, "region": kind, "levels": lv, "area": float(area[i]),
                                 "control_overlap": overlap[i], "success": bool(pred_adv[j] != labels[i]),
                                 "margin_clean": float(m_clean[i]), "margin_adv": float(m_adv[j]),
                                 "changed_share": float(np.any(adv[j] != clean[i], axis=-1).mean()), **expl[j]})
        done = start + len(batch)
        minutes = (time.time() - t0) / 60
        print(f"  {done}/{len(df)} images | {minutes:.1f} min | ETA {minutes / done * (len(df) - done):.1f} min",
              flush=True)

    rows = pd.DataFrame(rows)
    os.makedirs(args.out_dir, exist_ok=True)
    rows.to_csv(os.path.join(args.out_dir, f"rows_parts_{args.tag}.csv"), index=False)
    summary = {"tag": args.tag, "ckpt": args.ckpt, "n_images": int(len(df)), "n_classes": int(df.true_idx.nunique()),
               "parts": parts, "levels": levels, "steps": args.steps, "groups": {n: list(c) for n, c in groups},
               "asa": None if args.no_asa else {"method": args.asa_method, "score": "margin", "target": "true class"},
               "control": None if args.no_control else "the part's mask moved by a seeded offset (wrap-around), "
                                                       "overlap <= 0.1 where possible",
               "success": "the model misclassifies the 8-bit adversarial image", "seed": args.seed,
               "minutes": round((time.time() - t0) / 60, 1),
               **(summarise(rows, names, args.n_boot, args.seed) if not args.no_asa
                  else {"success": summarise(rows.assign(**{f"phi_{n}": 0.0 for n in names}, v_full=1.0, v_empty=0.0),
                                             names, args.n_boot, args.seed)["success"]})}
    with open(os.path.join(args.out_dir, f"summary_parts_{args.tag}.json"), "w") as f:
        json.dump(summary, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    s = pd.DataFrame(summary["success"])
    if len(s):
        print(s.pivot_table(index=["part", "region"], columns="levels", values="rate").round(3).to_string())
    return summary


if __name__ == "__main__":
    main()
