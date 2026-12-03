"""
scripts/26_explanation_detector.py

Explanation-consistency detection of adversarial examples, measured as it would be deployed.

For every probe image x (clean, same-budget noise, or attacked) and every squeezer t:
    c   = predicted class of x            c_t = predicted class of t(x)     (the true identity is never used)
    e(x)   = exact Shapley values (ASA) of the five eye parts for c   (margin score, blur hiding)
    e(t(x)) = the same for t(x) and c_t
    LayerCAM part masses of x for c and of t(x) for c_t (one backward pass each)
and the scores that a detector thresholds (higher = more suspicious):
    label_<t>  1 if c != c_t                                  (Feature Squeezing's decision)
    fs_<t>     L1 distance between softmax(x) and softmax(t(x))  (Feature Squeezing, Xu et al., NDSS 2018)
    asa_<t>    L1 distance between the ASA share vectors (phi / sum |phi|)        explanation consistency
    cam_<t>    L1 distance between the LayerCAM part-mass vectors (sum 1)        explanation consistency
Squeezers t: jpeg (quality 75), bit (4-bit depth), and gauss (Gaussian noise, sigma --gauss-levels / 255, one
fixed draw per probe): the noise-sensitivity test of PASA (Bhusal et al., 2024), with ASA in place of its
attribution method.

Probes per clean image (budgets --levels, whole 8-bit levels):
    clean; noise (sign noise rounded within the budget, as 05 and 22);
    pgd      PGD on the undefended model (margin loss, --steps steps)
    aas_pgd  attention-scaled PGD (models with an attention pool only)
    bpda_jpeg / bpda_bit   BPDA-PGD through one squeezer (an attacker who knows about that squeezer)
    tr_both  transform-robust PGD over [identity, jpeg, bit] with BPDA: the image must fool the model with no
             squeezer and with each squeezer, so no label changes under either: the adaptive attack a
             two-squeezer Feature Squeezing detector faces. It does not try to keep the explanation still;
             an attacker who also matches the explanations is not tested (stated as a limitation).
Every attacked image is on the 8-bit grid within its budget.

Images: --per-class images per class from --correct-csv (seed --seed), only images with a mask in --masks.
Rows are written per batch to <out-dir>/parts_det_<tag>/ and a rerun with --resume skips finished batches.

Writes to --out-dir:
  rows_det_<tag>.csv     one row per probe x squeezer: probe info, attack outcome, the four scores, and the raw
                         phi / LayerCAM masses of x and t(x)
  summary_det_<tag>.json settings, counts, timings, finished flag

Usage:
  python scripts/26_explanation_detector.py --ckpt M.keras --masks masks_asa_pool.npz \
      --correct-csv correct_test_an_attn_s1.csv --per-class 1 --max-images 300 --out-dir det --tag attn --resume
"""
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import argparse
import importlib.util
import json
import sys
import time

import numpy as np
import pandas as pd
import tensorflow as tf

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
from src.attacks.adaptive import bpda_pgd, identity, transform_robust_pgd  # noqa: E402
from src.attacks.budget import levels, quantise  # noqa: E402
from src.attacks.masking import aas_pgd  # noqa: E402
from src.attacks.whitebox import pgd  # noqa: E402
from src.defences.inference import make_defence  # noqa: E402
from src.models.anatomy_model import model_arch  # noqa: E402
from src.models.arcface_inference import find_feature_layer, load_checkpoint, predict_logits  # noqa: E402
from src.xai.attribution import layercam  # noqa: E402
from src.xai.seg_masks import load_mask_file  # noqa: E402
from src.xai.shapley import (DEFAULT_GROUPS, coalition_images, exact_shapley, group_masks,  # noqa: E402
                             group_names, model_outputs, part_masses, score_values)


def _load_script(name):
    spec = importlib.util.spec_from_file_location(f"script_{name}", os.path.join(REPO, "scripts", f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_RUNNER = _load_script("05_run_experiment")       # image loading, path resolution, git state
_ADAPTIVE = _load_script("14_adaptive_attacks")   # image sampling (same lines as 05, 14, 22)

PARTS = group_names(DEFAULT_GROUPS)
ATTACKS = ("pgd", "aas_pgd", "bpda_jpeg", "bpda_bit", "tr_both")
SQUEEZERS = ("jpeg", "bit", "gauss")
ATTENTION_ARCHS = ("attn", "attn_mask")


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def explain(model, images, masks, targets, method, asa_batch, target_layer):
    """ASA phi (N, P), v_full, v_empty and LayerCAM part masses (N, P) of *images* for *targets*."""
    n = len(images)
    coalitions = np.concatenate([coalition_images(images[i], masks[i], method) for i in range(n)])
    out = model_outputs(model, coalitions, "logits", batch_size=asa_batch)
    k = 1 << len(PARTS)
    phi, v_full, v_empty = np.zeros((n, len(PARTS))), np.zeros(n), np.zeros(n)
    for i in range(n):
        values = score_values(out[i * k:(i + 1) * k], "margin", target=int(targets[i]))
        phi[i], v_full[i], v_empty[i] = exact_shapley(values), values[-1], values[0]
    cams = layercam(model, images, class_idx=[int(t) for t in targets], target_layer=target_layer, size=None)
    cams = np.asarray(cams).reshape(n, *np.asarray(cams).shape[-2:])
    mass = np.stack([part_masses(cams[i], None, None, DEFAULT_GROUPS, masks=masks[i]) for i in range(n)])
    return phi, v_full, v_empty, mass


def shares(phi):
    return phi / np.maximum(np.abs(phi).sum(1, keepdims=True), 1e-12)


def normalised(mass):
    mass = np.nan_to_num(mass, nan=0.0)
    return mass / np.maximum(mass.sum(1, keepdims=True), 1e-12)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--masks", required=True, help="eye masks of the sampled images (masks_asa_pool.npz)")
    ap.add_argument("--correct-csv", required=True, help="correctly classified test images (04's correct list)")
    ap.add_argument("--per-class", type=int, default=1)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--levels", default="1,2,4")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--attacks", default=",".join(ATTACKS))
    ap.add_argument("--jpeg-quality", type=int, default=75)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--gauss-levels", type=float, default=4.0, help="sigma of the PASA-style noise, in 8-bit levels")
    ap.add_argument("--method", default="blur", help="ASA hiding method")
    ap.add_argument("--batch-size", type=int, default=8, help="clean images per batch")
    ap.add_argument("--asa-batch-size", type=int, default=64)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    for g in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass
    os.makedirs(args.out_dir, exist_ok=True)
    parts_dir = os.path.join(args.out_dir, f"parts_det_{args.tag}")
    os.makedirs(parts_dir, exist_ok=True)
    rows_path = os.path.join(args.out_dir, f"rows_det_{args.tag}.csv")
    summary_path = os.path.join(args.out_dir, f"summary_det_{args.tag}.json")

    eps_list = []
    for text in args.levels.split(","):
        eps = round(int(text) / 255.0, 7)
        levels(eps)
        eps_list.append(eps)
    attacks = [a.strip() for a in args.attacks.split(",") if a.strip()]
    unknown = set(attacks) - set(ATTACKS)
    if unknown:
        ap.error(f"unknown attacks {sorted(unknown)}; choose from {ATTACKS}")

    model = load_checkpoint(args.ckpt)
    arch = model_arch(model)
    if "aas_pgd" in attacks and arch not in ATTENTION_ARCHS:
        print(f"{arch} has no attention pool: aas_pgd left out")
        attacks.remove("aas_pgd")
    target_layer = find_feature_layer(model)
    jpeg = make_defence("jpeg", quality=args.jpeg_quality)
    bit = make_defence("bit_depth", bits=args.bits)
    sigma = args.gauss_levels / 255.0

    df = pd.read_csv(args.correct_csv)
    df["relpath"] = df.relpath.map(lambda r: r.replace("\\", "/"))
    mask_file = load_mask_file(args.masks)
    df = df[df.relpath.isin(set(mask_file["index"]))]
    df = _ADAPTIVE.sample_images(df, args.per_class, args.seed, args.max_images)
    print(f"{len(df)} images ({df.true_idx.nunique()} classes) | model {arch} | attacks {attacks} | "
          f"levels {args.levels} | squeezers jpeg q{args.jpeg_quality}, bit {args.bits}, gauss {args.gauss_levels:g}/255")
    labels_all = mask_file["labels"][[mask_file["index"][r] for r in df.relpath]]
    masks_all = np.stack([group_masks(l, mask_file["class_names"], DEFAULT_GROUPS) for l in labels_all])

    squeeze = {"jpeg": jpeg, "bit": bit}
    t0, seconds = time.time(), {}
    n_batches = 0
    for start in range(0, len(df), args.batch_size):
        part = os.path.join(parts_dir, f"rows_{start:05d}.csv")
        if args.resume and os.path.exists(part):
            continue
        tb = time.time()
        batch = df.iloc[start:start + args.batch_size]
        clean = np.stack([_RUNNER.load_image(_RUNNER.resolve_path(r, args.data_root)) for r in batch.itertuples()])
        y = batch.true_idx.to_numpy()
        masks = masks_all[start:start + len(batch)]
        rng = np.random.default_rng(args.seed * 100003 + start)

        probes = [("clean", "-", 0.0, clean)]
        for eps in eps_list:
            noise = eps * np.sign(rng.uniform(-1.0, 1.0, clean.shape)).astype(np.float32)
            probes.append(("noise", "-", eps, quantise(np.clip(clean + noise, 0, 1), clean, eps)))
        for eps in eps_list:
            for name in attacks:
                ts = time.time()
                common = dict(label=y, steps=args.steps, seed=args.seed + start)
                if name == "pgd":
                    adv = quantise(pgd(clean, model, eps, **common), clean, eps)
                elif name == "aas_pgd":
                    adv = quantise(aas_pgd(clean, model, eps, **common), clean, eps)
                elif name == "bpda_jpeg":
                    adv = bpda_pgd(clean, model, eps, jpeg, quantise_8bit=True, **common)
                elif name == "bpda_bit":
                    adv = bpda_pgd(clean, model, eps, bit, quantise_8bit=True, **common)
                else:
                    adv = transform_robust_pgd(clean, model, eps, [identity, jpeg, bit], quantise_8bit=True, **common)
                seconds[name] = seconds.get(name, 0.0) + time.time() - ts
                probes.append(("attack", name, eps, np.asarray(adv, np.float32)))

        rows = []
        for kind, attack, eps, x in probes:
            ts = time.time()
            versions = {"none": x, "jpeg": squeeze["jpeg"](x), "bit": squeeze["bit"](x),
                        "gauss": np.clip(x + rng.normal(0.0, sigma, x.shape), 0, 1).astype(np.float32)}
            logits = {k: predict_logits(model, v) for k, v in versions.items()}
            preds = {k: l.argmax(1) for k, l in logits.items()}
            probs = {k: softmax(l) for k, l in logits.items()}
            expl = {k: explain(model, versions[k], masks, preds[k], args.method, args.asa_batch_size, target_layer)
                    for k in versions}
            seconds["explain"] = seconds.get("explain", 0.0) + time.time() - ts
            s0, m0 = shares(expl["none"][0]), normalised(expl["none"][3])
            for t in SQUEEZERS:
                st, mt = shares(expl[t][0]), normalised(expl[t][3])
                for i, r in enumerate(batch.itertuples()):
                    row = {"image_id": r.image_id, "relpath": r.relpath, "true_idx": int(y[i]), "kind": kind,
                           "attack": attack, "level": int(round(eps * 255)), "squeezer": t,
                           "pred": int(preds["none"][i]), "pred_t": int(preds[t][i]),
                           "fooled": bool(preds["none"][i] != y[i]), "fooled_t": bool(preds[t][i] != y[i]),
                           "label": float(preds["none"][i] != preds[t][i]),
                           "fs": float(np.abs(probs["none"][i] - probs[t][i]).sum()),
                           "asa": float(np.abs(s0[i] - st[i]).sum()), "cam": float(np.abs(m0[i] - mt[i]).sum()),
                           "v_full": expl["none"][1][i], "v_full_t": expl[t][1][i]}
                    for j, p in enumerate(PARTS):
                        row[f"phi_{p}"], row[f"phi_{p}_t"] = expl["none"][0][i, j], expl[t][0][i, j]
                        row[f"cam_{p}"], row[f"cam_{p}_t"] = m0[i, j], mt[i, j]
                        row[f"present_{p}"] = bool(masks[i, j].any())
                    rows.append(row)
        pd.DataFrame(rows).to_csv(part + ".tmp", index=False)
        os.replace(part + ".tmp", part)
        n_batches += 1
        done = min(start + args.batch_size, len(df))
        print(f"{done}/{len(df)} images | batch {time.time() - tb:.0f} s | total {(time.time() - t0) / 60:.1f} min",
              flush=True)

    parts = sorted(f for f in os.listdir(parts_dir) if f.startswith("rows_") and f.endswith(".csv"))
    rows = pd.concat([pd.read_csv(os.path.join(parts_dir, f)) for f in parts], ignore_index=True)
    rows.to_csv(rows_path, index=False)
    att = rows[(rows.kind == "attack") & (rows.squeezer == "jpeg")]
    summary = {"tag": args.tag, "finished": True, "ckpt": args.ckpt, "arch": arch, "args": vars(args),
               "attacks": attacks, "n_images": int(rows.image_id.nunique()), "n_rows": len(rows),
               "attack_success": {f"{a}@{l}": float(g.fooled.mean()) for (a, l), g in att.groupby(["attack", "level"])},
               "seconds_this_session": {k: round(v, 1) for k, v in seconds.items()},
               "minutes_this_session": round((time.time() - t0) / 60, 1),
               "git": _RUNNER.git_state() if hasattr(_RUNNER, "git_state") else None}
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=1, default=str)
    print(json.dumps({k: summary[k] for k in ("n_images", "n_rows", "attack_success", "minutes_this_session")},
                     indent=1))


if __name__ == "__main__":
    main()