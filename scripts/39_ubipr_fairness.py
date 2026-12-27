"""
scripts/39_ubipr_fairness.py

Gender breakdown of the UBIPr results (fairness analysis): UBIPr's annotations give every image the person's
gender (20's manifest, column `gender`; the majority value of the eye class where they disagree). Per model:
  * closed-set test accuracy by gender (04's predictions_<tag>.csv);
  * PGD success by gender at every budget of the masking check (24's rows_masking_<model>.csv, `budget` test);
  * verification EER by gender, collected from 15's metrics run with `--external-subsets gender`;
and for accuracy and attack success the difference between the genders with a person-cluster bootstrap 95 % CI
(persons resampled within each gender), so that images of one person do not count as independent evidence.

Usage (CPU, in the UBIPr fairness notebook):
  python scripts/39_ubipr_fairness.py --manifest /tmp/ubipr/ubipr_manifest.csv \
      --predictions rcnn=eval_clean/predictions_p2u_robust_r50_rn_gap_s1.csv,... \
      --masking-rows rcnn=masking/rows_masking_rcnn.csv,... \
      --verification rcnn=verification/verification_metrics_p2u_robust_r50_rn_gap_s1_unseen_gender.csv,... \
      --out-dir fairness_ubipr
Writes fairness_ubipr.csv (one row per model, measure, budget and gender), fairness_ubipr_gaps.csv (differences)
and fairness_ubipr.json (persons and images per gender, settings).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd


def parse_pairs(text):
    out = {}
    for item in [t.strip() for t in (text or "").split(",") if t.strip()]:
        name, _, path = item.partition("=")
        if not path:
            raise SystemExit(f"expected name=path, got {item!r}")
        out[name.strip()] = path.strip()
    return out


def norm(rel):
    return str(rel).replace("\\", "/")


def cluster_gap(values, persons, groups, a, b, n_boot, seed):
    """Mean of group a minus group b, with persons resampled within each group (percentile 95 % CI)."""
    df = pd.DataFrame({"v": np.asarray(values, float), "p": persons, "g": groups}).dropna()
    per = {g: df[df.g == g].groupby("p").v.agg(["sum", "count"]) for g in (a, b)}
    if any(len(t) == 0 for t in per.values()):
        return {"diff": None, "lo": None, "hi": None}
    rng = np.random.default_rng(seed)

    def mean(t, idx=None):
        t = t if idx is None else t.iloc[idx]
        return t["sum"].sum() / t["count"].sum()

    diff = mean(per[a]) - mean(per[b])
    boots = []
    for _ in range(n_boot):
        boots.append(mean(per[a], rng.integers(0, len(per[a]), len(per[a])))
                     - mean(per[b], rng.integers(0, len(per[b]), len(per[b]))))
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if n_boot else (np.nan, np.nan))
    return {"diff": float(diff), "lo": float(lo), "hi": float(hi)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="20's ubipr_manifest.csv (relpath, person_id, gender)")
    ap.add_argument("--predictions", default=None, help="model=04's predictions CSV, comma-separated")
    ap.add_argument("--masking-rows", default=None, help="model=24's rows_masking CSV, comma-separated")
    ap.add_argument("--verification", default=None, help="model=15's verification_metrics CSV with gender subsets")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out-dir", default="fairness_ubipr")
    args = ap.parse_args(argv)

    man = pd.read_csv(args.manifest)
    if "gender" not in man.columns or "person_id" not in man.columns:
        raise SystemExit(f"{args.manifest} lacks gender / person_id: write it with 20_prepare_ubipr.py")
    man["relpath"] = man.relpath.map(norm)
    info = man.set_index("relpath")[["person_id", "gender"]]
    genders = sorted(g for g in man.gender.dropna().unique())
    if len(genders) != 2:
        print(f"note: gender values {genders}; differences are taken between the first two")
    a, b = (genders + [None, None])[:2]
    rows, gaps, counts = [], [], {}

    def attach(frame, what):
        frame = frame.copy()
        frame["relpath"] = frame.relpath.map(norm)
        frame = frame.join(info, on="relpath", rsuffix="_m")
        lost = int(frame.gender.isna().sum())
        if lost:
            print(f"WARNING: {lost} {what} rows have no gender in the manifest; left out")
        return frame[frame.gender.notna()]

    for model, path in parse_pairs(args.predictions).items():
        p = attach(pd.read_csv(path), f"{model} predictions")
        for g, h in p.groupby("gender"):
            rows.append({"model": model, "measure": "test_accuracy", "levels": None, "gender": g,
                         "value": float(h.correct.mean()), "n_images": int(len(h)), "n_persons": int(h.person_id.nunique())})
        counts[f"{model}_test"] = {g: {"images": int(len(h)), "persons": int(h.person_id.nunique())}
                                   for g, h in p.groupby("gender")}
        gaps.append({"model": model, "measure": "test_accuracy", "levels": None, "a": a, "b": b,
                     **cluster_gap(p.correct.astype(float), p.person_id, p.gender, a, b, args.n_boot, args.seed)})

    for model, path in parse_pairs(args.masking_rows).items():
        r = pd.read_csv(path)
        r = attach(r[(r.test == "budget") & (r.attack == "pgd")], f"{model} masking")
        for lv, h in r.groupby("budget_levels"):
            for g, k in h.groupby("gender"):
                rows.append({"model": model, "measure": "pgd_success", "levels": int(lv), "gender": g,
                             "value": float(k.success.mean()), "n_images": int(len(k)),
                             "n_persons": int(k.person_id.nunique())})
            gaps.append({"model": model, "measure": "pgd_success", "levels": int(lv), "a": a, "b": b,
                         **cluster_gap(h.success.astype(float), h.person_id, h.gender, a, b, args.n_boot, args.seed)})

    for model, path in parse_pairs(args.verification).items():
        v = pd.read_csv(path)
        sub = v[v.subset.astype(str).str.startswith("gender")]
        if sub.empty:
            print(f"WARNING: {path} has no gender subsets (run 15 with --external-subsets gender)")
        for r in sub.itertuples():
            g = str(r.subset).split("=", 1)[-1]
            rows.append({"model": model, "measure": "eer", "levels": None, "gender": g, "value": float(r.eer),
                         "ci_low": float(r.eer_ci_low), "ci_high": float(r.eer_ci_high),
                         "n_images": int(r.n_probes), "n_persons": int(r.n_subjects)})

    os.makedirs(args.out_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, "fairness_ubipr.csv"), index=False)
    pd.DataFrame(gaps).to_csv(os.path.join(args.out_dir, "fairness_ubipr_gaps.csv"), index=False)
    summary = {"genders": genders, "difference": f"{a} minus {b}", "persons_per_gender_all": {
        g: int(h.person_id.nunique()) for g, h in man[man.usable == 1].groupby("gender")} if "usable" in man else {},
        "counts": counts, "n_boot": args.n_boot,
        "note": "person-cluster bootstrap within each gender; small numbers of persons, read as descriptive"}
    with open(os.path.join(args.out_dir, "fairness_ubipr.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    main()
