"""
scripts/31_sam_masks.py

Phase 2: eye-part masks from SAM 2.1 and SAM 3 for the hand-labelled images, in mask-file format, so that
18_validate_masks.py scores them exactly like the learned (DeepLabV3) masks; then one table of all three.
Code: src/xai/sam_masks.py (prompts, combining, the two segmenters).

1) Make the masks (GPU; where the images are, e.g. Kaggle; models from the Hugging Face hub):
     # SAM 2.1, prompted per class from the learned masks (box + clicks)
     python scripts/31_sam_masks.py --method sam2 --labels-dir <labels> --prompt-masks masks_asa_pool.npz \
         --out sam/masks_sam2_blind.npz
     # SAM 3, text prompts only (gated model: accept the licence on the hub, set HF_TOKEN)
     python scripts/31_sam_masks.py --method sam3 --labels-dir <labels> --out sam/masks_sam3_blind.npz
   The images are the names in --labels-dir (label file name = relpath with "/" -> "__"; or --relpaths-csv),
   read from --images-dir (a label pack's images/) or --data-root (VISOB; found under /kaggle/input).
   Writes the mask file, <out>.csv (per image: classes found, SAM's scores, time) and with --overlays-dir
   one picture per image to look at.

2) Score each with 18 (same labels, same geometry), e.g.
     python scripts/18_validate_masks.py --labels-dir <labels> --masks sam/masks_sam2_blind.npz \
         --data-root <VISOB> --out-dir validation --tag blind_sam2

3) One table:
     python scripts/31_sam_masks.py --compare deeplabv3=validation/validation_blind.csv,\
         sam2=validation/validation_blind_sam2.csv,sam3=validation/validation_blind_sam3.csv --out-dir validation
   Mean IoU per class and source with 95 % subject-cluster bootstrap CIs, and every source minus the first
   (paired, same images: mean difference with CI, Wilcoxon on subject means). Writes compare_<tag>.csv,
   compare_diff_<tag>.csv and compare_<tag>.md.

Never upload VISOB images to a hosted service: the models are downloaded and run here.
"""
import argparse
import hashlib
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from PIL import Image

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
from src.analysis.stats import cluster_bootstrap_ci, paired_subject_test  # noqa: E402
from src.xai import sam_masks as samm  # noqa: E402
from src.xai import seg_masks as sm  # noqa: E402


def find_root(base="/kaggle/input"):
    for r, dirs, _ in os.walk(base):
        if "VISOB_Augmented_Recent" in dirs:
            return os.path.join(r, "VISOB_Augmented_Recent")
    return None


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def commit():
    try:
        return subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def image_list(args):
    if args.labels_dir:
        names = sorted(f for f in os.listdir(args.labels_dir) if f.lower().endswith(".png"))
        relpaths = [sm.relpath_from_filename(f) for f in names]
    else:
        relpaths = [r.replace("\\", "/") for r in pd.read_csv(args.relpaths_csv).relpath]
    if not relpaths:
        raise SystemExit("no images: --labels-dir has no PNG files / --relpaths-csv is empty")
    return relpaths


def image_path(relpath, args):
    if args.images_dir:
        p = os.path.join(args.images_dir, sm.label_filename(relpath))
        if os.path.exists(p):
            return p
    if args.data_root:
        p = os.path.join(args.data_root, relpath)
        if os.path.exists(p):
            return p
    return None


def make_masks(args, segmenter=None):
    """Mask file of --method for the listed images. *segmenter*: a ready Sam2Prompted / Sam3Text (tests)."""
    relpaths = image_list(args)
    if args.data_root is None and args.images_dir is None:
        args.data_root = find_root()
    paths = {r: image_path(r, args) for r in relpaths}
    missing = [r for r, p in paths.items() if p is None]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(relpaths)} images not found in --images-dir / --data-root:\n  "
                         + "\n  ".join(missing[:20]))
    priority = samm.parse_priority(args.priority)
    for cls in priority:
        if cls not in sm.CLASS_NAMES or cls == samm.BACKGROUND:
            raise SystemExit(f"--priority: {cls!r} is not one of {[c for c in sm.CLASS_NAMES if c != 'skin']}")
    prompt_file = None
    if args.method == "sam2":
        if not args.prompt_masks:
            raise SystemExit("--method sam2 needs --prompt-masks (the learned masks the prompts come from)")
        prompt_file = sm.load_mask_file(args.prompt_masks)
        if list(prompt_file["class_names"]) != list(sm.CLASS_NAMES):
            raise SystemExit(f"--prompt-masks classes {prompt_file['class_names']} are not {list(sm.CLASS_NAMES)}")
        lacking = [r for r in relpaths if r not in prompt_file["index"]]
        if lacking:
            raise SystemExit(f"--prompt-masks has no mask for {len(lacking)} images:\n  " + "\n  ".join(lacking[:20]))
        phrases = None
    else:
        phrases = samm.parse_phrases(args.phrases)
        unknown = [c for c in phrases if c not in priority]
        if unknown:
            raise SystemExit(f"--phrases names classes not in --priority: {unknown}")
    token = os.environ.get(args.token_env) or None
    model_id = args.model or (samm.SAM2_MODEL if args.method == "sam2" else samm.SAM3_MODEL)
    if segmenter is None:
        try:
            segmenter = (samm.load_sam2(model_id, args.device, token, args.multimask) if args.method == "sam2" else
                         samm.load_sam3(model_id, args.device, token, args.threshold, args.mask_threshold))
        except OSError as err:
            hint = (" facebook/sam3 is gated: accept its licence on huggingface.co with your account and set "
                    f"{args.token_env} to a read token." if args.method == "sam3" else "")
            raise SystemExit(f"could not load {model_id}: {err}.{hint}")
    if args.overlays_dir:
        os.makedirs(args.overlays_dir, exist_ok=True)

    labels_out, rows = [], []
    t_all = time.perf_counter()
    for i, r in enumerate(relpaths):
        with Image.open(paths[r]) as img:
            native = np.array(img.convert("RGB"), dtype=np.uint8)
        hw = native.shape[:2]
        t0 = time.perf_counter()
        row = {"relpath": r}
        if args.method == "sam2":
            prompt_native = sm.from_model_geometry(prompt_file["labels"][prompt_file["index"][r]], hw)
            prompts = samm.class_prompts(prompt_native, list(sm.CLASS_NAMES), priority, min_area=args.min_area,
                                         max_points=args.max_points, max_negatives=args.max_negatives)
            masks, scores = segmenter.segment(native, prompts)
            row["prompted"] = " ".join(prompts)
        else:
            masks, scores = segmenter.segment(native, phrases)
        combined = samm.combine(masks, hw, list(sm.CLASS_NAMES), priority)
        row.update({"found": " ".join(c for c in priority if c in masks), "seconds": time.perf_counter() - t0,
                    **{f"score_{c}": scores.get(c, np.nan) for c in priority},
                    **{f"px_{c}": int((combined == sm.CLASS_NAMES.index(c)).sum()) for c in sm.CLASS_NAMES}})
        rows.append(row)
        labels_out.append(sm.to_model_geometry(combined))
        if args.overlays_dir:
            pic = np.concatenate([native, sm.overlay(native, combined)], axis=1)
            Image.fromarray(pic).save(os.path.join(args.overlays_dir, sm.label_filename(r)))
        if (i + 1) % 10 == 0 or i + 1 == len(relpaths):
            print(f"{i + 1}/{len(relpaths)} images, {time.perf_counter() - t_all:.0f} s", flush=True)

    meta = {"method": args.method, "model": model_id, "priority": list(priority), "created":
            datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": commit(), "n_images": len(relpaths),
            "seconds_total": time.perf_counter() - t_all, "device": getattr(segmenter, "device", None)}
    if args.method == "sam2":
        meta.update({"prompt_masks": os.path.basename(args.prompt_masks),
                     "prompt_masks_sha256": file_sha256(args.prompt_masks), "min_area": args.min_area,
                     "max_points": args.max_points, "max_negatives": args.max_negatives,
                     "multimask": bool(args.multimask)})
    else:
        meta.update({"phrases": {k: list(v) for k, v in phrases.items()}, "threshold": args.threshold,
                     "mask_threshold": args.mask_threshold})
    from importlib import metadata                      # versions without importing torch here
    for pkg in ("torch", "transformers"):
        try:
            meta[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    sm.save_mask_file(args.out, relpaths, np.stack(labels_out), meta=meta)
    table = pd.DataFrame(rows)
    table.to_csv(args.out[:-len(".npz")] + ".csv", index=False)
    print(f"wrote {args.out} ({len(relpaths)} images) | classes found per image (mean): "
          + ", ".join(f"{c} {table.found.str.split().map(lambda f, c=c: c in f).mean():.0%}" for c in priority))
    return args.out


def compare(args):
    """Mean IoU per source and class (from 18's validation_<tag>.csv files) and the paired differences."""
    sources = []
    for part in args.compare.split(","):
        name, sep, path = part.partition("=")
        if not sep:
            raise SystemExit(f"--compare {part!r}: expected NAME=validation_<tag>.csv")
        sources.append((name.strip(), path.strip()))
    frames = []
    for name, path in sources:
        v = pd.read_csv(path)
        v = v[v.method == "learned"] if "method" in v else v           # 18 calls any --masks "learned"
        if "subset" in v:
            v = v[v.subset == "all"]
        frames.append(v.assign(source=name))
    per = pd.concat(frames, ignore_index=True)
    rows = []
    for (space, cls, src), g in per.groupby(["space", "cls", "source"], sort=False):
        m, lo, hi = cluster_bootstrap_ci(g.iou, g.subject, stat=np.mean, n_boot=args.n_boot, seed=args.seed)
        union = g.union.sum()
        rows.append({"space": space, "cls": cls, "source": src, "n_images": int(np.isfinite(g.iou).sum()),
                     "iou_mean": m, "iou_low": lo, "iou_high": hi,
                     "iou_pooled": g.intersection.sum() / union if union else np.nan})
    table = pd.DataFrame(rows)
    ref = sources[0][0]
    wide = per.pivot_table(index=["relpath", "subject", "space", "cls"], columns="source", values="iou").reset_index()
    diffs = []
    for name, _ in sources[1:]:
        for (space, cls), g in wide.groupby(["space", "cls"], sort=False):
            g = g[np.isfinite(g[name]) & np.isfinite(g[ref])]
            if g.empty:
                continue
            est, lo, hi = cluster_bootstrap_ci(g[name] - g[ref], g.subject, stat=np.mean, n_boot=args.n_boot,
                                               seed=args.seed)
            test = paired_subject_test(g[name], g[ref], g.subject)
            diffs.append({"source": name, "minus": ref, "space": space, "cls": cls, "n_images": len(g),
                          "n_subjects": test["n_subjects"], "iou_diff_mean": est, "ci_low": lo, "ci_high": hi,
                          "p_wilcoxon_subjects": test["p"]})
    diff = pd.DataFrame(diffs)
    os.makedirs(args.out_dir, exist_ok=True)
    table.to_csv(os.path.join(args.out_dir, f"compare_{args.tag}.csv"), index=False)
    diff.to_csv(os.path.join(args.out_dir, f"compare_diff_{args.tag}.csv"), index=False)
    show = table.assign(cell=[f"{m:.3f} [{lo:.3f}, {hi:.3f}]" for m, lo, hi in
                              zip(table.iou_mean, table.iou_low, table.iou_high)])
    lines = [f"# Eye masks: {', '.join(n for n, _ in sources)} against the same hand labels ({args.tag})", "",
             "Mean IoU over images, 95 % subject-cluster bootstrap CI; model-input geometry (256 x 256), scored by "
             "18_validate_masks.py. A class absent from both maps of an image is left out of that image.", ""]
    for space in show.space.unique():
        t = show[show.space == space].pivot_table(index="cls", columns="source", values="cell", aggfunc="first")
        t = t[[n for n, _ in sources if n in t.columns]]
        lines += [f"## {space}", "", "| cls | " + " | ".join(t.columns) + " |",
                  "|" + "---|" * (len(t.columns) + 1)]
        lines += [f"| {cls} | " + " | ".join(str(v) for v in r) + " |" for cls, r in t.iterrows()] + [""]
    if not diff.empty:
        lines += [f"## Paired difference in IoU (source minus {ref}, same images)", "",
                  "| source | space | cls | n | diff [95% CI] | p (Wilcoxon, subject means) |", "|---|---|---|---|---|---|"]
        lines += [f"| {d.source} | {d.space} | {d.cls} | {d.n_images} | {d.iou_diff_mean:+.3f} "
                  f"[{d.ci_low:+.3f}, {d.ci_high:+.3f}] | {d.p_wilcoxon_subjects:.3g} |" for d in diff.itertuples()]
    with open(os.path.join(args.out_dir, f"compare_{args.tag}.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return table, diff


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=("sam2", "sam3"), help="make masks with SAM 2.1 (prompted) or SAM 3 (text)")
    ap.add_argument("--labels-dir", default=None, help="hand-label folder: its PNG names are the images")
    ap.add_argument("--relpaths-csv", default=None, help="or: a CSV with a relpath column")
    ap.add_argument("--images-dir", default=None, help="native images named like the labels (label pack images/)")
    ap.add_argument("--data-root", default=None, help="VISOB root (default: found under /kaggle/input)")
    ap.add_argument("--prompt-masks", default=None, help="sam2: mask file (17) the prompts come from")
    ap.add_argument("--model", default=None, help=f"hub id (default {samm.SAM2_MODEL} / {samm.SAM3_MODEL})")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--token-env", default="HF_TOKEN", help="environment variable with a hub token (SAM 3 is gated)")
    ap.add_argument("--priority", default=",".join(samm.DEFAULT_PRIORITY),
                    help="classes made and their order where masks overlap (first wins); the rest is skin")
    ap.add_argument("--phrases", default=";".join(f"{c}={'|'.join(p)}" for c, p in samm.DEFAULT_PHRASES.items()),
                    help="sam3: CLASS=phrase[|phrase...];...")
    ap.add_argument("--threshold", type=float, default=0.5, help="sam3: instance score threshold")
    ap.add_argument("--mask-threshold", type=float, default=0.5, help="sam3: mask probability threshold")
    ap.add_argument("--min-area", type=int, default=20, help="sam2: smallest piece (native px) that gets a click")
    ap.add_argument("--max-points", type=int, default=2, help="sam2: positive clicks per class")
    ap.add_argument("--max-negatives", type=int, default=3, help="sam2: negative clicks per class")
    ap.add_argument("--multimask", action="store_true", help="sam2: 3 candidates, keep SAM's best-scored")
    ap.add_argument("--overlays-dir", default=None, help="also save image | overlay pictures here")
    ap.add_argument("--out", default=None, help="mask file to write (.npz)")
    ap.add_argument("--compare", default=None, help="NAME=validation_<tag>.csv,...: the table (first = reference)")
    ap.add_argument("--out-dir", default="validation", help="compare: output folder")
    ap.add_argument("--tag", default="blind", help="compare: output tag")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    return ap


def main(argv=None, segmenter=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.compare:
        return compare(args)
    if not args.method or not args.out or not str(args.out).endswith(".npz"):
        ap.error("making masks needs --method and --out <file>.npz (or use --compare)")
    if bool(args.labels_dir) == bool(args.relpaths_csv):
        ap.error("give exactly one of --labels-dir and --relpaths-csv")
    return make_masks(args, segmenter)


if __name__ == "__main__":
    main()
