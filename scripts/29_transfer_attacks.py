"""
scripts/29_transfer_attacks.py

Phase 2: transfer attacks. An adversarial image is crafted with full gradient access on a SOURCE model
and shown to every TARGET model; the result is a source x target matrix of attack success rates
(the diagonal is the ordinary white-box attack). It answers two questions of phase 2:
  - does the robust ViT resist attacks made on the other models (the realistic, black-box-to-it case)?
  - do attacks made on the robust ViT transfer to the others (robust models often give more
    "semantic", more transferable perturbations)?

Images: the images that EVERY model classifies correctly (from each model's correct_test_<tag>.csv of
04), sampled like 05 / 14 (--per-class, --seed, --max-images). The true class index of an image must
be the same in every list (all models trained on the same split; checked).

For each image x source x attack x budget: the attack is run on the source (labels = true class), the
result rounded to 8 bits and clipped to the whole-level budget (as in 14), then every target classifies
it, without a defence and after each --defences entry (non-adaptive: the attacker ignores the defence).
Attacks (src/attacks/whitebox.py, margin loss): pgd (random start, step 2.5 eps / steps) and mim
(momentum, the classic transfer attack, step eps / steps). The same seed per batch for every source.

Outputs in --out-dir:
  rows_transfer_<tag>.csv      one row per image x source x attack x budget x defence x target: success
                               (prediction != true class), margin (true logit minus best other; < 0 =
                               fooled), pert_linf_levels, white_box (source == target)
  matrix_transfer_<tag>.csv    success rate with 95 % Wilson CI per source x target x attack x budget x defence
  summary_transfer_<tag>.json  settings, models (+ checkpoint sha256), the matrices, timings, git commit

Kaggle (one GPU is enough; the models are loaded together):
    python scripts/29_transfer_attacks.py \\
        --models rvit=/kaggle/input/.../Xception_ArcFace_p2_robust_vit_cls_s1.keras,cvit=...,attn=... \\
        --correct-csvs rvit=/kaggle/working/eval_clean/correct_test_rvit.csv,cvit=...,attn=... \\
        --per-class 1 --max-images 300 --out-dir /kaggle/working/transfer --tag p2
"""
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import argparse
import functools
import hashlib
import importlib.util
import json
import sys
import time

import numpy as np
import pandas as pd
import tensorflow as tf

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
from src.attacks.whitebox import mim, pgd  # noqa: E402
from src.defences.inference import bit_depth_reduction, jpeg_compress  # noqa: E402
from src.models.arcface_inference import load_checkpoint, predict_logits  # noqa: E402

_spec = importlib.util.spec_from_file_location("adaptive_14", os.path.join(REPO, "scripts", "14_adaptive_attacks.py"))
_s14 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_s14)
load_image, quantise, budget_levels = _s14.load_image, _s14.quantise, _s14.budget_levels
resolve_path, wilson, git_commit, sample_images, margins = (_s14.resolve_path, _s14.wilson, _s14.git_commit,
                                                           _s14.sample_images, _s14.margins)

ATTACKS = ("pgd", "mim")
DEFENCES = ("none", "jpeg", "bit_depth")
BASE_COLS = ["image_id", "link_path", "relpath", "true_idx", "true_subject", "eye", "device", "lighting", "phase"]


def parse_pairs(text, what):
    """'a=x,b=y' -> {'a': 'x', 'b': 'y'} (order kept)."""
    out = {}
    for item in [t.strip() for t in text.split(",") if t.strip()]:
        if "=" not in item:
            raise SystemExit(f"{what}: expected name=path, got {item!r}")
        name, value = item.split("=", 1)
        if name in out:
            raise SystemExit(f"{what}: {name} given twice")
        out[name.strip()] = value.strip()
    return out


def common_images(csvs):
    """Rows of the first list whose relpath is in every list; stops if a true class index differs."""
    frames = {n: pd.read_csv(p) for n, p in csvs.items()}
    names = list(frames)
    first = frames[names[0]]
    key = "relpath" if all("relpath" in f.columns for f in frames.values()) else "link_path"
    common = set(first[key])
    for f in frames.values():
        common &= set(f[key])
    merged = first[first[key].isin(common)].drop_duplicates(key)
    for n in names[1:]:
        other = frames[n].drop_duplicates(key).set_index(key).true_idx
        bad = merged[merged.true_idx.to_numpy() != other.loc[merged[key]].to_numpy()]
        if len(bad):
            raise SystemExit(f"{len(bad)} images have another true_idx in {n}'s list than in {names[0]}'s "
                             f"(e.g. {bad[key].iloc[0]}): the models do not share one class index")
    return merged.reset_index(drop=True)


def make_defences(names):
    table = {"none": lambda x: x, "jpeg": functools.partial(jpeg_compress, quality=75),
             "bit_depth": functools.partial(bit_depth_reduction, bits=4)}
    return {n: table[n] for n in names}


def craft(attack, model, clean, labels, eps, steps, seed):
    if attack == "pgd":
        return pgd(clean, model, eps, label=labels, steps=steps, seed=seed)
    return mim(clean, model, eps, label=labels, steps=steps)


def run_batch(models, clean, labels, base_rows, attacks, epsilons, defences, steps, seed, timings):
    rows = []
    for source, src_model in models.items():
        for attack in attacks:
            for eps in epsilons:
                t = time.time()
                adv = quantise(craft(attack, src_model, clean, labels, eps, steps, seed), clean, eps)
                timings[f"{source}:{attack}"] = timings.get(f"{source}:{attack}", 0.0) + time.time() - t
                pert = np.round(np.abs(adv - clean).reshape(len(adv), -1).max(1) * 255.0, 3)
                for dname, defence in defences.items():
                    x = adv if dname == "none" else np.asarray(defence(adv), np.float32)
                    for target, tgt_model in models.items():
                        logits = predict_logits(tgt_model, x)
                        pred, m = logits.argmax(1), margins(logits, labels)
                        for i, base in enumerate(base_rows):
                            rows.append({**base, "source": source, "target": target, "attack": attack,
                                         "epsilon": eps, "budget_levels": budget_levels(eps), "defence": dname,
                                         "white_box": source == target, "pred": int(pred[i]),
                                         "success": bool(pred[i] != labels[i]), "margin": float(m[i]),
                                         "pert_linf_levels": float(pert[i])})
    return rows


def matrix(rows):
    keys = ["attack", "budget_levels", "defence", "source", "target"]
    out = []
    for key, g in rows.groupby(keys, sort=False):
        k, n = int(g.success.sum()), len(g)
        lo, hi = wilson(k, n)
        out.append(dict(zip(keys, key), n=n, success_rate=k / n, ci_low=lo, ci_high=hi,
                        median_margin=float(g.margin.median())))
    return pd.DataFrame(out)


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", required=True, help="name=checkpoint,... (at least 2)")
    ap.add_argument("--correct-csvs", required=True, help="name=correct_test_<tag>.csv,... (same names)")
    ap.add_argument("--data-root", default=None, help="VISOB root, if link_path no longer exists")
    ap.add_argument("--per-class", type=int, default=1)
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epsilons", default="0.0039216,0.0078431,0.0156863,0.0313725", help="1, 2, 4, 8 of 255")
    ap.add_argument("--attacks", default="pgd,mim")
    ap.add_argument("--defences", default="none,jpeg", help="none, jpeg (q 75), bit_depth (4 bits)")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out-dir", default="/kaggle/working/transfer")
    ap.add_argument("--tag", default="p2")
    args = ap.parse_args(argv)

    ckpts, csvs = parse_pairs(args.models, "--models"), parse_pairs(args.correct_csvs, "--correct-csvs")
    if len(ckpts) < 2 or set(ckpts) != set(csvs):
        raise SystemExit("--models needs at least 2 models and --correct-csvs the same names")
    attacks = [a.strip() for a in args.attacks.split(",") if a.strip()]
    defence_names = [d.strip() for d in args.defences.split(",") if d.strip()]
    epsilons = [float(e) for e in args.epsilons.split(",")]
    if not attacks or set(attacks) - set(ATTACKS):
        raise SystemExit(f"--attacks: choose from {ATTACKS}")
    if not defence_names or set(defence_names) - set(DEFENCES):
        raise SystemExit(f"--defences: choose from {DEFENCES}")
    if any(budget_levels(e) < 1 for e in epsilons):
        raise SystemExit("every epsilon must be at least one 8-bit level (0.0039216)")
    if min(args.steps, args.batch_size, args.per_class) < 1:
        raise SystemExit("--steps, --batch-size and --per-class must be at least 1")
    for path in list(ckpts.values()) + list(csvs.values()):
        if not os.path.exists(path):
            raise SystemExit(f"not found: {path}")

    df = sample_images(common_images({n: csvs[n] for n in ckpts}), args.per_class, args.seed, args.max_images)
    if df.empty:
        raise SystemExit("no image is classified correctly by every model")
    for g in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception as e:  # noqa: BLE001
            print("memory growth:", e)
    models = {}
    for name, path in ckpts.items():
        models[name] = load_checkpoint(path)
        print(f"loaded {name}: {path}")
    print(f"images: {len(df)} from {df.true_idx.nunique()} classes, correct for every model | models: {list(models)} | "
          f"attacks: {attacks} | budgets: {[budget_levels(e) for e in epsilons]} levels | defences: {defence_names} | "
          f"steps: {args.steps} | seed: {args.seed}", flush=True)

    base_cols = [c for c in BASE_COLS if c in df.columns]
    defences = make_defences(defence_names)
    rows, timings, t0 = [], {}, time.time()
    for start in range(0, len(df), args.batch_size):
        batch = df.iloc[start:start + args.batch_size]
        clean = np.stack([load_image(resolve_path(r, args.data_root)) for r in batch.itertuples()])
        labels = batch.true_idx.to_numpy()
        for name, model in models.items():
            wrong = int((predict_logits(model, clean).argmax(1) != labels).sum())
            if wrong:
                print(f"  WARNING: {wrong} 'correct' images are misclassified by {name} now")
        rows += run_batch(models, clean, labels, batch[base_cols].to_dict("records"), attacks, epsilons, defences,
                          args.steps, args.seed + start, timings)
        done, minutes = start + len(batch), (time.time() - t0) / 60
        print(f"  {done}/{len(df)} images | {minutes:.1f} min | ETA {minutes / done * (len(df) - done):.1f} min",
              flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    rows = pd.DataFrame(rows)
    assert (rows.pert_linf_levels <= rows.budget_levels + 1e-3).all(), "a perturbation exceeds its budget"
    rows.to_csv(os.path.join(args.out_dir, f"rows_transfer_{args.tag}.csv"), index=False)
    table = matrix(rows)
    table.to_csv(os.path.join(args.out_dir, f"matrix_transfer_{args.tag}.csv"), index=False)
    nested = {}
    for r in table.itertuples():
        nested.setdefault(f"{r.attack}@{r.budget_levels}levels/{r.defence}", {}).setdefault(r.source, {})[r.target] = \
            round(r.success_rate, 4)
    summary = {"tag": args.tag, "git_commit": git_commit(), "n_images": int(len(df)),
               "n_classes": int(df.true_idx.nunique()),
               "models": {n: {"ckpt": p, "sha256": sha256(p), "correct_csv": csvs[n]} for n, p in ckpts.items()},
               "attacks": attacks, "budget_levels": [budget_levels(e) for e in epsilons], "defences": defence_names,
               "steps": args.steps, "seed": args.seed, "per_class": args.per_class,
               "success_rate": nested, "seconds_attack": {k: round(v, 1) for k, v in timings.items()},
               "minutes_total": round((time.time() - t0) / 60, 2)}
    with open(os.path.join(args.out_dir, f"summary_transfer_{args.tag}.json"), "w") as f:
        json.dump(summary, f, indent=1)
    for key, m in nested.items():
        print(f"\n{key}: success rate, rows = source (attack made on), columns = target")
        print(pd.DataFrame(m).T.reindex(columns=list(models)).round(3).to_string())
    print(f"\nwritten to {args.out_dir} ({summary['minutes_total']} min)")


if __name__ == "__main__":
    main()
