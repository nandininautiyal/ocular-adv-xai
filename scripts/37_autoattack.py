"""
scripts/37_autoattack.py

AutoAttack-style evaluation of one model (src/attacks/autoattack.py): for every budget, the attacks run in
sequence on the images still classified correctly, as AutoAttack does:
  APGD-CE (100 iterations) -> APGD-T (targeted DLR, the 9 highest other classes, 100 iterations each)
  -> Square (score-based, 5,000 queries)
next to this project's PGD (20 steps, margin loss, random start; src/attacks/whitebox.pgd) on the same images.
Every adversarial image is rounded to the 8-bit grid within the budget (src/attacks/budget.quantise) before its
success is counted. FAB-T, AutoAttack's fourth attack, is not run (see src/attacks/autoattack.py).

The question: does PGD with the masking check (24) report the true robustness, or do stronger and gradient-free
attacks find more? Robust accuracy under "AA" = share of images that survive all three attacks.

Images: as 24 (04's correct list, --per-class per class, seeded; default the same draw as 24: seed 2, 1 per
class, 100 images), so the PGD column can be compared with 24's numbers on the same images.

Writes
  rows_aa_<tag>.csv      one row per image and budget: margins, the success of PGD and of each AA stage (empty
                         where an earlier stage had already broken the image), first stage that broke it, the
                         APGD-T target rank, Square's queries
  summary_aa_<tag>.json  per budget: PGD and AA success with Wilson 95 % CIs, the cumulative success after each
                         stage, images broken by AA but not by PGD (and the reverse), run times

Usage (Kaggle):
  python scripts/37_autoattack.py --ckpt M.keras --correct-csv correct_test_rvit.csv --levels 1,2,4 \
      --out-dir /kaggle/working/autoattack --tag rvit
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

from src.attacks import autoattack as aa  # noqa: E402
from src.attacks.budget import levels_to_epsilon, quantise  # noqa: E402
from src.attacks.whitebox import pgd  # noqa: E402
from src.models.arcface_inference import get_margin_free  # noqa: E402

STAGES = ("apgd-ce", "apgd-t", "square")
BASE_COLS = ["image_id", "link_path", "relpath", "true_idx", "true_subject", "eye", "device", "lighting", "phase"]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", "").replace("-", "_"),
                                                  os.path.join(REPO, "scripts", name))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_ADAPTIVE = _load_script("14_adaptive_attacks.py")


def wilson(k, n, z=1.96):
    if n == 0:
        return {"rate": None, "k": 0, "n": 0, "ci_low": None, "ci_high": None}
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return {"rate": p, "k": int(k), "n": int(n), "ci_low": max(0.0, mid - half), "ci_high": min(1.0, mid + half)}


def predict(net, x, batch_size):
    return np.concatenate([net(tf.convert_to_tensor(x[i:i + batch_size])).numpy()
                           for i in range(0, len(x), batch_size)])


def margins_of(logits, labels):
    return _ADAPTIVE.margins(logits, labels)


def batched(fn, x, y, batch_size, **kw):
    """Run an attack in batches; returns (adv, success, extras list per batch)."""
    advs, succ, extra = [], [], []
    for i in range(0, len(x), batch_size):
        out = fn(x[i:i + batch_size], y[i:i + batch_size], **kw)
        advs.append(out[0])
        succ.append(out[1])
        extra.append(out[2] if len(out) > 2 else None)
    return np.concatenate(advs), np.concatenate(succ), extra


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--correct-csv", required=True, help="04's list of correctly classified test images")
    ap.add_argument("--data-root", default=None, help="data root, if link_path no longer exists")
    ap.add_argument("--per-class", type=int, default=1)
    ap.add_argument("--max-images", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2, help="sampling seed (24 uses 2)")
    ap.add_argument("--exclude-from", default=None, help="CSV with link_path: images not to use")
    ap.add_argument("--levels", default="1,2,4", help="budgets in 8-bit levels")
    ap.add_argument("--attacks", default=",".join(STAGES), help=f"AA stages in order, from {STAGES}")
    ap.add_argument("--n-iter", type=int, default=100, help="APGD iterations (AutoAttack: 100)")
    ap.add_argument("--n-target", type=int, default=9, help="APGD-T target classes (AutoAttack: 9)")
    ap.add_argument("--square-queries", type=int, default=5000, help="Square queries (AutoAttack: 5000)")
    ap.add_argument("--pgd-steps", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out-dir", default="/kaggle/working/autoattack")
    ap.add_argument("--tag", default="full")
    args = ap.parse_args(argv)

    stages = [s.strip() for s in args.attacks.split(",") if s.strip()]
    bad = [s for s in stages if s not in STAGES]
    if bad:
        ap.error(f"--attacks: unknown {bad}; choose from {STAGES}")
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

    for g in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass
    model = _ADAPTIVE.load_checkpoint(args.ckpt)
    net = get_margin_free(model)
    clean = np.stack([_ADAPTIVE.load_image(_ADAPTIVE.resolve_path(r, args.data_root)) for r in df.itertuples()])
    labels = df.true_idx.to_numpy().astype(np.int64)
    logits = predict(net, clean, args.batch_size)
    keep = logits.argmax(1) == labels
    if not keep.all():
        print(f"WARNING: {int((~keep).sum())} images of the correct list are misclassified now; left out")
        df, clean, labels, logits = df[keep].reset_index(drop=True), clean[keep], labels[keep], logits[keep]
    m_clean = margins_of(logits, labels)
    print(f"loaded {args.ckpt} | {len(df)} images, {df.true_idx.nunique()} classes | levels {levels} | stages "
          f"{stages} | APGD {args.n_iter} it, {args.n_target} targets | Square {args.square_queries} queries",
          flush=True)
    base_cols = [c for c in BASE_COLS if c in df.columns]
    base = df[base_cols].to_dict("records")
    rows, seconds, summary_levels = [], {}, {}
    t_all = time.time()

    for lv in levels:
        eps = epsilons[lv]
        sec = {}
        # reference: this project's PGD on every image
        t0 = time.time()
        adv = np.concatenate([pgd(clean[i:i + args.batch_size], model, eps, label=labels[i:i + args.batch_size],
                                  steps=args.pgd_steps, seed=args.seed + i)
                              for i in range(0, len(clean), args.batch_size)])
        adv = quantise(adv, clean, eps)
        z = predict(net, adv, args.batch_size)
        pgd_succ = z.argmax(1) != labels
        sec["pgd"] = time.time() - t0
        # AutoAttack sequence on the images still correct
        broken = np.zeros(len(clean), bool)
        first = np.array([None] * len(clean), dtype=object)
        stage_succ = {s: np.full(len(clean), np.nan) for s in stages}
        final = clean.copy()
        t_rank = np.full(len(clean), np.nan)
        queries = np.full(len(clean), np.nan)
        cumulative = {}
        for stage in stages:
            todo = np.flatnonzero(~broken)
            t0 = time.time()
            if len(todo):
                x, y = clean[todo], labels[todo]
                if stage == "apgd-ce":
                    a, _, _ = batched(lambda xb, yb: aa.apgd(model, xb, yb, eps, n_iter=args.n_iter, loss="ce",
                                                             seed=args.seed + lv, net=net), x, y, args.batch_size)
                elif stage == "apgd-t":
                    a, _, ex = batched(lambda xb, yb: aa.apgd_t(model, xb, yb, eps, n_iter=args.n_iter,
                                                                n_target=args.n_target, seed=args.seed + lv,
                                                                net=net), x, y, args.batch_size)
                    t_rank[todo] = np.concatenate(ex).astype(float)
                else:
                    a, _, ex = batched(lambda xb, yb: aa.square(model, xb, yb, eps, n_queries=args.square_queries,
                                                                seed=args.seed + lv, net=net), x, y,
                                       args.batch_size)
                    queries[todo] = np.concatenate(ex).astype(float)
                a = quantise(a, x, eps)                    # 8-bit, within the budget
                s = predict(net, a, args.batch_size).argmax(1) != y
                stage_succ[stage][todo] = s.astype(float)
                final[todo[s]] = a[s]
                first[todo[s]] = stage
                broken[todo[s]] = True
            sec[stage] = time.time() - t0
            cumulative[stage] = wilson(int(broken.sum()), len(clean))
            print(f"  {lv}/255 {stage}: {int(broken.sum())}/{len(clean)} broken so far | {sec[stage] / 60:.1f} min",
                  flush=True)
        m_final = margins_of(predict(net, final, args.batch_size), labels)
        for i in range(len(clean)):
            rows.append({**base[i], "levels": lv, "epsilon": eps, "margin_clean": float(m_clean[i]),
                         "pgd_success": bool(pgd_succ[i]),
                         **{f"{s.replace('-', '_')}_success": (None if np.isnan(stage_succ[s][i])
                                                               else bool(stage_succ[s][i])) for s in stages},
                         "aa_success": bool(broken[i]), "first_stage": first[i],
                         "apgd_t_target_rank": None if np.isnan(t_rank[i]) or t_rank[i] < 0 else int(t_rank[i]) + 1,
                         "square_queries": None if np.isnan(queries[i]) else int(queries[i]),
                         "margin_after_aa": float(m_final[i])})
        summary_levels[str(lv)] = {
            "epsilon": eps, "n": int(len(clean)),
            "pgd": wilson(int(pgd_succ.sum()), len(clean)),
            "aa": wilson(int(broken.sum()), len(clean)),
            "aa_robust_accuracy": 1.0 - broken.mean(),
            "cumulative_after_stage": cumulative,
            "broken_by_aa_not_pgd": int((broken & ~pgd_succ).sum()),
            "broken_by_pgd_not_aa": int((pgd_succ & ~broken).sum()),
            "first_stage_counts": {s: int((first == s).sum()) for s in stages},
            "seconds": {k: round(v, 1) for k, v in sec.items()}}
        print(f"{lv}/255: PGD {pgd_succ.mean():.1%} | AA {broken.mean():.1%} | AA not PGD "
              f"{summary_levels[str(lv)]['broken_by_aa_not_pgd']} | PGD not AA "
              f"{summary_levels[str(lv)]['broken_by_pgd_not_aa']}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, f"rows_aa_{args.tag}.csv"), index=False)
    summary = {"tag": args.tag, "ckpt": args.ckpt, "n_images": int(len(df)), "n_classes": int(df.true_idx.nunique()),
               "per_class": args.per_class, "seed": args.seed, "levels": levels, "stages": stages,
               "apgd_iterations": args.n_iter, "apgd_t_targets": args.n_target,
               "square_queries": args.square_queries, "pgd_steps": args.pgd_steps,
               "success": "the model misclassifies the 8-bit adversarial image (rounded within the budget)",
               "not_run": "FAB-T (AutoAttack's fourth attack)", "per_level": summary_levels,
               "minutes": round((time.time() - t_all) / 60, 1)}
    with open(os.path.join(args.out_dir, f"summary_aa_{args.tag}.json"), "w") as f:
        json.dump(summary, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return summary


if __name__ == "__main__":
    main()
