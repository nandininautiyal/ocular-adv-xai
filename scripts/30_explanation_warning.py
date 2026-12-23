"""
scripts/30_explanation_warning.py

Can the three-level explanation of a single probe warn that it was attacked? Analysis of 22's rows (CPU, no
model needed): ASA (level 1, which part), Shapley Flow (level 2, through which internal route; 22 --flow) and
DeepLIFT (level 3, cheap pixel detail; 22 --deeplift).

Setting: verification. The probe comes with a claimed identity, so the explanations are those of the claimed
(true) class: 22's true-class rows. Nothing else of the clean image is used (no clean reference, no second
image), so every score below is one a deployed system could compute on the probe alone.

Scores (oriented so that higher = more suspicious):
  margin          -v_full: the model's own margin for the claimed identity (the baseline every explanation
                  score has to beat)
  cls_route       -through_cls: share of the score's change that passes through the class token (ViTs only)
  locality        -mean over present parts of local_<g>: how much of a part's credit passes through its own
                  cells
  asa_vs_deeplift 1 - Spearman(oriented phi, DeepLIFT part masses) over present parts: level 1 against level 3
  asa_vs_layercam 1 - Spearman(oriented phi, LayerCAM part masses): the same against a CAM (for comparison)
  margin+<s>      logistic regression on [margin, s], fitted on the other subjects (5 subject folds): does the
                  explanation add to the margin?

Tasks (per attack, budget and outcome): attacked probes (condition attack, no defence) against benign probes
(the same-budget noise control and the clean image of the same images). outcome = failed (the attack did not
change the decision: the case a label-based check cannot see), success, or all. AUROC with a subject-cluster
bootstrap CI.

Writes to --out-dir: warning_auroc_<tag>.csv and warning_<tag>.md.

Usage:
  python scripts/30_explanation_warning.py --rows rows_asa_p2c_rvit.csv rows_asa_p2c_cvit.csv rows_asa_p2c_attn.csv \
      --out-dir warning --tag p2c
"""
import argparse
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
from src.detect.evaluate import auroc  # noqa: E402
from src.xai.shapley import oriented_phi, rank_agreement  # noqa: E402


def _load_script(name):
    spec = importlib.util.spec_from_file_location(f"script_{name}", os.path.join(REPO, "scripts", f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_ASA = _load_script("23_analyse_asa")
EXPLANATION_SCORES = ("cls_route", "locality", "asa_vs_deeplift", "asa_vs_layercam")
N_FOLDS = 5


def scores(rows, baseline="blur"):
    """True-class rows of one hiding baseline with the score columns (module docstring); NaN where a score's
    source is missing (no flow, no DeepLIFT, no class token)."""
    r = _ASA.prepare(rows)
    groups = _ASA.groups_in(r.columns)
    r = r[(r.target == "true") & (r.baseline == baseline)].copy()
    r["margin"] = -r.v_full.to_numpy(np.float64)
    phi = r[[f"phi_{g}" for g in groups]].to_numpy(np.float64)
    phi = np.array([oriented_phi(p, f, e) for p, f, e in
                    zip(phi, r.v_full.to_numpy(np.float64), r.v_empty.to_numpy(np.float64))])
    present = r[[f"present_{g}" for g in groups]].to_numpy(bool)
    for src in ("deeplift", "layercam"):
        cols = [f"mass_{src}_{g}" for g in groups]
        if all(c in r for c in cols):
            mass = r[cols].to_numpy(np.float64)
            r[f"asa_vs_{src}"] = [1.0 - rank_agreement(a, b, p) for a, b, p in zip(phi, mass, present)]
        else:
            r[f"asa_vs_{src}"] = np.nan
    r["cls_route"] = np.nan
    r["locality"] = np.nan
    f, _ = _ASA.flow_measures(r)
    if len(f):
        f = f[(f.target == "true") & (f.baseline == baseline)]
        if "through_cls" in f:
            r.loc[f.index, "cls_route"] = -f.through_cls.to_numpy(np.float64)
        local = f[[f"local_{g}" for g in groups if f"local_{g}" in f]].to_numpy(np.float64)
        present_f = r.loc[f.index, [f"present_{g}" for g in groups if f"local_{g}" in f]].to_numpy(bool)
        with np.errstate(invalid="ignore"):
            r.loc[f.index, "locality"] = -np.nanmean(np.where(present_f, local, np.nan), axis=1)
    return r


def _logistic(x, y, iters=50, ridge=1e-3):
    """Weights of a ridge-penalised logistic regression (Newton), x standardised by the caller."""
    x = np.column_stack([np.ones(len(x)), x])
    w = np.zeros(x.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(x @ w, -30, 30)))
        g = x.T @ (p - y) + ridge * w
        h = (x * (p * (1 - p))[:, None]).T @ x + ridge * np.eye(len(w))
        w -= np.linalg.solve(h, g)
    return w


def combined_score(features, labels, subjects, seed=0):
    """Out-of-fold logistic score on *features* (n, k): each subject scored by a model fitted on other folds."""
    features = np.asarray(features, np.float64)
    out = np.full(len(features), np.nan)
    ids = np.unique(subjects)
    folds = np.random.default_rng(seed).permutation(len(ids)) % N_FOLDS
    fold_of = dict(zip(ids, folds))
    fold = np.array([fold_of[s] for s in subjects])
    for k in range(N_FOLDS):
        train, test = fold != k, fold == k
        if not test.any() or len(np.unique(labels[train])) < 2:
            continue
        mu, sd = features[train].mean(axis=0), features[train].std(axis=0) + 1e-12
        w = _logistic((features[train] - mu) / sd, labels[train])
        out[test] = np.column_stack([np.ones(test.sum()), (features[test] - mu) / sd]) @ w
    return out


def auroc_ci(neg, pos, neg_subjects, pos_subjects, n_boot, seed=0):
    """AUROC and its subject-cluster bootstrap 95% CI (subjects resampled with replacement on both sides)."""
    est = auroc(neg, pos)
    if not np.isfinite(est) or n_boot <= 0:
        return est, np.nan, np.nan
    rng = np.random.default_rng(seed)
    ids = np.unique(np.concatenate([neg_subjects, pos_subjects]))
    neg_by = {s: neg[neg_subjects == s] for s in ids}
    pos_by = {s: pos[pos_subjects == s] for s in ids}
    boot = []
    for _ in range(n_boot):
        pick = rng.choice(ids, len(ids))
        n = np.concatenate([neg_by[s] for s in pick])
        p = np.concatenate([pos_by[s] for s in pick])
        if len(n) and len(p):
            boot.append(auroc(n, p))
    lo, hi = np.percentile(boot, [2.5, 97.5]) if boot else (np.nan, np.nan)
    return est, float(lo), float(hi)


def evaluate(r, model, n_boot):
    """AUROC rows for every attack x budget x outcome of one model's scored rows."""
    out = []
    r = r.assign(eps=pd.to_numeric(r.eps, errors="coerce"))
    clean = r[r.condition == "clean"]
    attacked = r[(r.condition == "attack") & (r.defence.fillna("") == "")]
    available = ["margin"] + [s for s in EXPLANATION_SCORES if r[s].notna().any()]
    for (attack, adapted_to, eps), a in attacked.groupby(["attack", "adapted_to", "eps"], sort=True):
        noise = r[(r.condition == "noise") & np.isclose(r.eps, eps)]
        benign = pd.concat([noise, clean[clean.image_id.isin(a.image_id)]])
        for outcome in ("failed", "success", "all"):
            pos = a if outcome == "all" else a[a.outcome == outcome]
            if len(pos) < 2:
                continue
            both = pd.concat([benign, pos])
            labels = np.r_[np.zeros(len(benign)), np.ones(len(pos))]
            subjects = both.true_idx.to_numpy()
            columns = {s: both[s].to_numpy(np.float64) for s in available}
            for s in available:
                if s != "margin":
                    feats = np.column_stack([columns["margin"], columns[s]])
                    ok = np.isfinite(feats).all(axis=1)
                    comb = np.full(len(both), np.nan)
                    comb[ok] = combined_score(feats[ok], labels[ok], subjects[ok])
                    columns[f"margin+{s}"] = comb
            for name, v in columns.items():
                ok = np.isfinite(v)
                neg, pos_v = v[ok & (labels == 0)], v[ok & (labels == 1)]
                if not len(neg) or not len(pos_v):
                    continue
                est, lo, hi = auroc_ci(neg, pos_v, subjects[ok & (labels == 0)], subjects[ok & (labels == 1)],
                                       n_boot)
                out.append({"model": model, "attack": attack, "adapted_to": adapted_to, "eps": eps,
                            "budget_levels": int(round(eps * 255)), "outcome": outcome, "score": name,
                            "n_benign": len(neg), "n_attacked": len(pos_v), "auroc": est, "ci_low": lo,
                            "ci_high": hi})
    return pd.DataFrame(out)


def report(table, tag):
    lines = [f"# Can the explanation warn of an attack? (`{tag}`)", "",
             "AUROC of each probe-only score: attacked probes against benign ones (noise control and clean), "
             "true (claimed) class, blur hiding. 0.5 = no signal. `margin+<s>`: out-of-fold logistic regression "
             "on the margin and score s (does the explanation add to the model's own margin?). Subject-cluster "
             "bootstrap 95% CI.", ""]
    for (model, attack), g in table.groupby(["model", "attack"], sort=True):
        lines += [f"## {model}, {attack}", ""]
        piv = g.assign(cell=[f"{a:.2f} [{l:.2f}, {h:.2f}] (n={n})" if np.isfinite(l) else f"{a:.2f} (n={n})"
                             for a, l, h, n in zip(g.auroc, g.ci_low, g.ci_high, g.n_attacked)])
        piv = piv.pivot_table(index="score", columns=["budget_levels", "outcome"], values="cell", aggfunc="first")
        head = ["score"] + [f"{b}/255 {o}" for b, o in piv.columns]
        lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for score, row in piv.iterrows():
            lines.append("| " + " | ".join([score] + [str(v) if isinstance(v, str) else "" for v in row]) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1], formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--rows", nargs="+", required=True, help="22's rows_asa_<tag>.csv files (one per model)")
    ap.add_argument("--names", nargs="*", default=None, help="model names (default: from the file names)")
    ap.add_argument("--baseline", default="blur")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="p2c")
    args = ap.parse_args(argv)
    names = args.names or [os.path.basename(p).replace("rows_asa_", "").replace(".csv", "").split("_")[-1]
                           for p in args.rows]
    if len(names) != len(args.rows):
        ap.error("--names needs one name per --rows file")
    tables = []
    for path, name in zip(args.rows, names):
        r = scores(pd.read_csv(path, low_memory=False), args.baseline)
        tables.append(evaluate(r, name, args.n_boot))
        print(f"{name}: {len(r)} true-class rows scored", flush=True)
    table = pd.concat(tables, ignore_index=True)
    os.makedirs(args.out_dir, exist_ok=True)
    table.to_csv(os.path.join(args.out_dir, f"warning_auroc_{args.tag}.csv"), index=False)
    with open(os.path.join(args.out_dir, f"warning_{args.tag}.md"), "w") as f:
        f.write(report(table, args.tag) + "\n")
    print(f"wrote {args.out_dir}/warning_auroc_{args.tag}.csv and warning_{args.tag}.md")
    return table


if __name__ == "__main__":
    main()
