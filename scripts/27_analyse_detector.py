"""
scripts/27_analyse_detector.py

Detection results from the rows of 26 (CPU only).

Detectors (higher score = more suspicious; none is fitted to adversarial examples):
  label_jpeg, label_bit        the label changes under the squeezer (Feature Squeezing's decision, binary)
  fs_jpeg, fs_bit, fs_both     L1 between softmax outputs; fs_both = max over the two squeezers (Xu et al. 2018)
  cam_jpeg, cam_bit, cam_both  LayerCAM part-mass consistency
  asa_jpeg, asa_bit, asa_both  ASA part-share consistency (exact Shapley values of the five eye parts)
  asa+fs_both                  max of the calibrated asa_both and fs_both
  pasa_style                   max of the calibrated fs_gauss and asa_gauss: sensitivity of the prediction and
                               of the attribution to Gaussian noise (PASA, Bhusal et al. 2024, with ASA)
Calibrated = the fraction of benign probes (clean and noise, every subject) with a lower score: a monotone
transform fitted on benign images only, as a deployer could.

Evaluation per model, attack and budget: negatives = clean images + noise images of that budget; positives =
attacked images of that budget (all, and split into attacks that fooled the model and attacks that did not).
  AUROC with a 95 % subject-bootstrap interval
  TPR at 5 % FPR: threshold = 95th percentile of the benign scores of a random half of the subjects, applied to
  the other half (both ways, 20 random halvings); the realised held-out FPR is reported too. Ties are broken at
  random (a jitter far below any score difference): with ArcFace's scale 64 the softmax is so sharp that Feature
  Squeezing's score sits at its maximum (2.0) for many benign images of the paper's head, and a strict threshold at
  a tied value reported 0 % detection at 0 % false alarms in the first run of notebook 7 (3 Dec 2026).

The main tables compare the single-squeezer detectors with JPEG: in that run the bit-depth explanations were noisy
and their max with JPEG ("both") was weaker than JPEG alone; "both" is kept in the adaptive-attack table.

Writes to --out-dir: detection.csv (every number), report_detector.md (the main tables).

Usage:
  python scripts/27_analyse_detector.py --rows det/rows_det_attn.csv det/rows_det_base.csv --out-dir det/analysis
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SINGLE = ["label_jpeg", "label_bit", "fs_jpeg", "fs_bit", "cam_jpeg", "cam_bit", "asa_jpeg", "asa_bit"]
DETECTORS = ["label_jpeg", "fs_jpeg", "fs_both", "cam_jpeg", "cam_both", "asa_jpeg", "asa_bit", "asa_both",
             "asa+fs_both", "pasa_style"]
MAIN = ["label_jpeg", "fs_jpeg", "pasa_style", "cam_jpeg", "asa_jpeg"]          # the comparison of the paper
ADAPTIVE = ["fs_jpeg", "fs_both", "pasa_style", "asa_jpeg", "asa_bit", "asa_both"]
NAMES = {"label_jpeg": "label change (JPEG)", "fs_jpeg": "Feature Squeezing (JPEG)",
         "fs_both": "Feature Squeezing (JPEG + bit)", "cam_jpeg": "LayerCAM consistency (JPEG)",
         "cam_both": "LayerCAM consistency (JPEG + bit)", "asa_jpeg": "ASA consistency (JPEG)",
         "asa_bit": "ASA consistency (bit)", "cam_bit": "LayerCAM consistency (bit)", "asa_both": "ASA consistency (JPEG + bit)",
         "asa+fs_both": "ASA + Feature Squeezing (JPEG + bit)", "pasa_style": "PASA-style (noise sensitivity)"}


def md(df, index=True):
    """A pandas table as markdown, without the optional tabulate package."""
    d = df.reset_index() if index else df
    fmt = lambda v: f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)  # noqa: E731
    head = "| " + " | ".join(str(c) for c in d.columns) + " |"
    sep = "|" + "---|" * len(d.columns)
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def wide(rows):
    """One row per probe with every squeezer's scores as columns."""
    key = ["image_id", "true_idx", "kind", "attack", "level"]
    base = rows[rows.squeezer == "jpeg"][key + ["pred", "fooled"]].set_index(key)
    for t in ("jpeg", "bit", "gauss"):
        r = rows[rows.squeezer == t].set_index(key)
        tag = {"jpeg": "jpeg", "bit": "bit", "gauss": "gauss"}[t]
        for s in ("label", "fs", "asa", "cam"):
            base[f"{s}_{tag}"] = r[s]
        base[f"fooled_{tag}"] = r["fooled_t"]
    return base.reset_index()


def ecdf(benign):
    benign = np.sort(np.asarray(benign, float))
    return lambda v: np.searchsorted(benign, np.asarray(v, float), side="left") / max(len(benign), 1)


def add_detectors(w):
    benign = w.kind.isin(["clean", "noise"])
    for s in ("fs", "cam", "asa"):
        w[f"{s}_both"] = np.maximum(w[f"{s}_jpeg"], w[f"{s}_bit"])
    cal = {c: ecdf(w.loc[benign, c])(w[c]) for c in ("asa_both", "fs_both", "fs_gauss", "asa_gauss")}
    w["asa+fs_both"] = np.maximum(cal["asa_both"], cal["fs_both"])
    w["pasa_style"] = np.maximum(cal["fs_gauss"], cal["asa_gauss"])
    return w


def auroc_ci(neg, pos, sn, sp, rng, B=500):
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    s = np.r_[neg, pos]
    base = roc_auc_score(y, s)
    subjects = np.unique(np.r_[sn, sp])
    groups = np.r_[sn, sp]
    idx = {g: np.where(groups == g)[0] for g in subjects}
    vals = []
    for _ in range(B):
        pick = np.concatenate([idx[g] for g in rng.choice(subjects, len(subjects))])
        if y[pick].min() == y[pick].max():
            continue
        vals.append(roc_auc_score(y[pick], s[pick]))
    return base, np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def tpr_at_fpr(neg, pos, sn, sp, rng, fpr=0.05, repeats=20):
    scale = max(np.ptp(np.r_[neg, pos]), 1e-12) * 1e-9
    neg = neg + rng.uniform(0, scale, len(neg))          # random tie-breaking
    pos = pos + rng.uniform(0, scale, len(pos))
    subjects = np.unique(np.r_[sn, sp])
    hit = n = fa = nn = 0
    for _ in range(repeats):
        a = set(rng.choice(subjects, len(subjects) // 2, replace=False))
        in_a_n, in_a_p = np.isin(sn, list(a)), np.isin(sp, list(a))
        for fit_on_a in (True, False):
            fit = in_a_n if fit_on_a else ~in_a_n
            test_n = ~fit
            test_p = ~in_a_p if fit_on_a else in_a_p
            thr = np.quantile(neg[fit], 1 - fpr)
            hit += (pos[test_p] > thr).sum()
            n += test_p.sum()
            fa += (neg[test_n] > thr).sum()
            nn += test_n.sum()
    return hit / max(n, 1), fa / max(nn, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", nargs="+", default=[], help="rows_det_<tag>.csv files (the tag names the model)")
    ap.add_argument("--probes", nargs="+", default=[], help="or probes_<model>.csv files written by an earlier run")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    results, success = [], []
    inputs = [(p, "rows_det_") for p in args.rows] + [(p, "probes_") for p in args.probes]
    if not inputs:
        ap.error("give --rows or --probes")
    for path, prefix in inputs:
        model = os.path.basename(path)[len(prefix):-len(".csv")]
        w = pd.read_csv(path) if prefix == "probes_" else add_detectors(wide(pd.read_csv(path)))
        w.to_csv(os.path.join(args.out_dir, f"probes_{model}.csv"), index=False)
        att = w[w.kind == "attack"]
        for (a, l), g in att.groupby(["attack", "level"]):
            success.append({"model": model, "attack": a, "level": l, "n": len(g), "fooled": g.fooled.mean(),
                            "fooled_after_jpeg": g.fooled_jpeg.mean(), "fooled_after_bit": g.fooled_bit.mean(),
                            "label_changes_jpeg": g.label_jpeg.mean(), "label_changes_bit": g.label_bit.mean()})
        for level in sorted(att.level.unique()):
            neg = w[(w.kind == "clean") | ((w.kind == "noise") & (w.level == level))]
            for attack in sorted(att.attack.unique()) + ["all"]:
                pos_all = att[(att.level == level) & ((att.attack == attack) if attack != "all" else True)]
                for subset, pos in (("all", pos_all), ("fooled", pos_all[pos_all.fooled]),
                                    ("not_fooled", pos_all[~pos_all.fooled])):
                    if len(pos) < 10:
                        continue
                    for d in DETECTORS:
                        a, lo, hi = auroc_ci(neg[d].to_numpy(), pos[d].to_numpy(), neg.true_idx.to_numpy(),
                                             pos.true_idx.to_numpy(), rng)
                        t, f = tpr_at_fpr(neg[d].to_numpy(), pos[d].to_numpy(), neg.true_idx.to_numpy(),
                                          pos.true_idx.to_numpy(), rng)
                        results.append({"model": model, "level": int(level), "attack": attack, "subset": subset,
                                        "detector": d, "n_pos": len(pos), "n_neg": len(neg), "auroc": a,
                                        "auroc_lo": lo, "auroc_hi": hi, "tpr_at_5fpr": t, "fpr_heldout": f})
        print(f"{model}: {w.image_id.nunique()} images, {len(w)} probes")
    R = pd.DataFrame(results)
    S = pd.DataFrame(success)
    R.to_csv(os.path.join(args.out_dir, "detection.csv"), index=False)
    S.to_csv(os.path.join(args.out_dir, "attack_success.csv"), index=False)

    lines = ["# Explanation-consistency detection: results", "",
             "Negatives: clean + same-budget noise images; positives: attacked images (whether or not they fooled "
             "the model). TPR at 5 % FPR: threshold from half of the subjects' benign images, applied to the other "
             "half. AUROC in brackets: 95 % subject-bootstrap interval. No detector is fitted to attacked images.",
             "", "## Attack outcomes", "", md(S, index=False), ""]
    for model in R.model.unique():
        r = R[(R.model == model) & (R.subset == "all") & R.detector.isin(MAIN)]
        for metric, title in (("tpr_at_5fpr", "Detection rate at 5 % false alarms"), ("auroc", "AUROC")):
            t = r.pivot_table(index=["attack", "level"], columns="detector", values=metric)[MAIN]
            t.columns = [NAMES[c] for c in t.columns]
            lines += [f"## {model}: {title}", "", md(t), ""]
        ci = r[r.attack == "all"].assign(auroc_ci=lambda d: d.apply(
            lambda x: f"{x.auroc:.3f} [{x.auroc_lo:.3f}, {x.auroc_hi:.3f}]", axis=1))
        t = ci.pivot_table(index="level", columns="detector", values="auroc_ci", aggfunc="first")[MAIN]
        t.columns = [NAMES[c] for c in t.columns]
        lines += [f"## {model}: AUROC over all attacks, with intervals", "", md(t), ""]
        ad = R[(R.model == model) & (R.subset == "all") & R.detector.isin(ADAPTIVE)
               & R.attack.isin(["bpda_jpeg", "bpda_bit", "tr_both"])]
        t = ad.pivot_table(index=["attack", "level"], columns="detector", values="tpr_at_5fpr")[ADAPTIVE]
        t.columns = [NAMES.get(c, c) for c in t.columns]
        lines += [f"## {model}: adaptive attacks, detection rate at 5 % false alarms", "", md(t), ""]
        nf = R[(R.model == model) & (R.subset == "not_fooled") & R.detector.isin(MAIN)]
        if len(nf):
            t = nf.pivot_table(index=["attack", "level"], columns="detector", values="auroc")[MAIN]
            t.columns = [NAMES[c] for c in t.columns]
            lines += [f"## {model}: AUROC on attacks that did NOT fool the model", "", md(t), ""]
    with open(os.path.join(args.out_dir, "report_detector.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines[:60]))


if __name__ == "__main__":
    main()