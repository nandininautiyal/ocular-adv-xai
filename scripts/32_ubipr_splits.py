"""
scripts/32_ubipr_splits.py

UBIPr as a second training dataset (phase 2): a cross-session split of 20_prepare_ubipr.py's crops in the
class-folder tree that 03_train_baseline.py and 04_eval_clean.py read, mirroring VISOB's protocol
(02 --protocol cross_session / open_set), plus the image lists of the two verification tests of 15.

Protocol (usable crops only, i.e. 20's usable == 1):
  * classes are persons (20's person_id), both eyes pooled, as VISOB's classes are subjects;
  * --open-set-persons persons that have both sessions are held out entirely (never trained on): the
    open-set test (like VISOB's P3), drawn with --seed;
  * every other person with session-1 crops is a class: train and validation come from session 1, test is
    session 2 (the other capture session, as in VISOB's cross-session protocol). Validation takes whole
    (person, eye, camera distance) buckets, --val-frac of each class's buckets (at least one, never all), so
    no bucket is split between train and validation; a class with a single bucket keeps it in train.

Writes
  <out-dir>/{train,validation,test}/<person>/<stem>.png   symlinks to the crops (no copying)
  <manifest-dir>/ubipr_split_manifest.csv   one row per tree image: link_path, relpath (20's), condition,
        device, lighting, eye (left / right), phase, idx, subject (= person), split, class_id, session,
        cam_distance, glasses, gender: the columns 04 --manifest merges on link_path
  <manifest-dir>/ubipr_manifest_seen.csv    20's manifest rows of the class persons (15 --modes x1: their eyes'
        session-1 templates against their session-2 probes; known identities, new session, like VISOB's P2)
  <manifest-dir>/ubipr_manifest_unseen.csv  20's rows of the held-out persons (15 x1: open set, like P3)
  <manifest-dir>/ubipr_split_summary.json   counts, persons per part, settings
  --write-split-csvs DIR: DIR/ubipr_{train,validation,test,open_set}.csv (relpath, subject) to compare sessions

Usage (Kaggle, after 20):
  python scripts/32_ubipr_splits.py --manifest /tmp/ubipr/ubipr_manifest.csv --out-dir /tmp/ubipr_split \
      --manifest-dir /kaggle/working/ubipr --write-split-csvs /kaggle/working/ubipr/splits
15 then reads the seen / unseen manifests with --external-root set to 20's --out-dir (where crops/ lives).

UBIPr is CC BY-NC-SA 4.0 (non-commercial; cite Padole & Proenca, ICB 2012): the crops and the tree stay in
the session (never in outputs or in the repository); only the CSVs (names, no pixels) are kept.
"""
import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

EYE_NAMES = {"L": "left", "R": "right"}
SPLIT_COLS = ["link_path", "relpath", "condition", "device", "lighting", "eye", "phase", "idx", "subject", "split",
              "class_id", "session", "cam_distance", "glasses", "gender"]


def assign(df, open_set_persons, val_frac, seed):
    """Split of the usable crops: a 'part' column (train / validation / test / open_set / unused) and the summary.

    df: 20's manifest rows with usable == 1. Deterministic for a given manifest and seed."""
    rng = np.random.default_rng(seed)
    sessions = df.groupby("person_id").session.agg(lambda s: set(s.tolist()))
    both = sorted(p for p, s in sessions.items() if {1, 2} <= s)
    n_open = min(int(open_set_persons), len(both) // 2)
    held_out = set(rng.choice(both, n_open, replace=False).tolist()) if n_open else set()
    part = pd.Series("unused", index=df.index, dtype=object)
    part[df.person_id.isin(held_out)] = "open_set"
    classes = sorted(p for p, s in sessions.items() if p not in held_out and 1 in s)
    no_session1 = sorted(p for p, s in sessions.items() if p not in held_out and 1 not in s)
    single_bucket = []
    for person in classes:
        rows = df[(df.person_id == person)]
        s1 = rows[rows.session == 1]
        part[rows.index[rows.session == 2]] = "test"
        buckets = sorted(s1.groupby(["eye", "cam_distance"]).groups.items(), key=lambda kv: str(kv[0]))
        if len(buckets) < 2:
            part[s1.index] = "train"
            single_bucket.append(int(person))
            continue
        n_val = min(max(1, int(round(val_frac * len(buckets)))), len(buckets) - 1)
        val = set(rng.choice(len(buckets), n_val, replace=False).tolist())
        for i, (_, idx) in enumerate(buckets):
            part[idx] = "validation" if i in val else "train"
    summary = {"classes": len(classes), "open_set_persons": sorted(int(p) for p in held_out),
               "n_open_set_persons": len(held_out), "persons_with_both_sessions": len(both),
               "persons_without_session1_dropped": [int(p) for p in no_session1],
               "classes_with_one_session1_bucket": single_bucket,
               "classes_without_test_images": sorted(int(p) for p in classes if 2 not in sessions[p])}
    return part, summary


def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(src, dst)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="ubipr_manifest.csv of 20_prepare_ubipr.py")
    ap.add_argument("--crops-root", default=None, help="folder holding 20's relpaths (default: the manifest's folder)")
    ap.add_argument("--out-dir", default="/tmp/ubipr_split", help="class-folder tree (symlinks) for 03 / 04")
    ap.add_argument("--manifest-dir", default=None, help="where the CSVs and summary go (default: the manifest's folder)")
    ap.add_argument("--open-set-persons", type=int, default=50,
                    help="persons with both sessions held out for the open-set test (at most half of them)")
    ap.add_argument("--val-frac", type=float, default=0.2, help="share of each class's session-1 buckets for validation")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--write-split-csvs", default=None, help="also write ubipr_{part}.csv (relpath, subject) here")
    args = ap.parse_args(argv)

    root = os.path.abspath(args.crops_root or os.path.dirname(os.path.abspath(args.manifest)))
    out_csv = args.manifest_dir or os.path.dirname(os.path.abspath(args.manifest))
    full = pd.read_csv(args.manifest)
    need = {"relpath", "class_id", "person_id", "eye", "session", "usable", "image_idx", "cam_distance"}
    missing = need - set(full.columns)
    if missing:
        raise SystemExit(f"{args.manifest} lacks {sorted(missing)}: write it with 20_prepare_ubipr.py")
    if not full.eye.isin(list(EYE_NAMES)).all():
        raise SystemExit(f"eye must be L or R, found {sorted(full.eye.unique().tolist())}")
    df = full[full.usable == 1].copy()
    absent = [r for r in df.relpath if not os.path.exists(os.path.join(root, r))]
    if absent:
        raise SystemExit(f"{len(absent)} crops not found under {root} (e.g. {absent[0]}): pass --crops-root")
    df["part"], summary = assign(df, args.open_set_persons, args.val_frac, args.seed)

    if os.path.isdir(args.out_dir):
        shutil.rmtree(args.out_dir)
    tree = df[df.part.isin(["train", "validation", "test"])].copy()
    stems = tree.relpath.str.replace("\\", "/", regex=False).str.rsplit("/", n=1).str[-1]
    tree["link_path"] = [os.path.join(args.out_dir, p, str(int(s)), n)
                         for p, s, n in zip(tree.part, tree.person_id, stems)]
    for rel, dst in zip(tree.relpath, tree.link_path):
        link(os.path.join(root, rel), dst)
    split = pd.DataFrame({
        "link_path": tree.link_path, "relpath": tree.relpath,
        "condition": [f"ubipr_{int(d)}m" for d in tree.cam_distance], "device": "canon_eos_5d",
        "lighting": "visible", "eye": tree.eye.map(EYE_NAMES),
        "phase": np.where(tree.session == 1, "enrollment", "verification"), "idx": tree.image_idx.astype(int),
        "subject": tree.person_id.astype(int), "split": tree.part, "class_id": tree.class_id.astype(int),
        "session": tree.session.astype(int), "cam_distance": tree.cam_distance,
        "glasses": tree.get("glasses"), "gender": tree.get("gender")})[SPLIT_COLS]
    os.makedirs(out_csv, exist_ok=True)
    split.to_csv(os.path.join(out_csv, "ubipr_split_manifest.csv"), index=False)
    classes = set(split.subject)
    open_set = set(summary["open_set_persons"])
    full[full.person_id.isin(classes)].to_csv(os.path.join(out_csv, "ubipr_manifest_seen.csv"), index=False)
    full[full.person_id.isin(open_set)].to_csv(os.path.join(out_csv, "ubipr_manifest_unseen.csv"), index=False)
    if args.write_split_csvs:
        os.makedirs(args.write_split_csvs, exist_ok=True)
        for p in ("train", "validation", "test", "open_set"):
            rows = df[df.part == p].sort_values("relpath")
            pd.DataFrame({"relpath": rows.relpath, "subject": rows.person_id.astype(int)}).to_csv(
                os.path.join(args.write_split_csvs, f"ubipr_{p}.csv"), index=False)

    counts = df.part.value_counts().to_dict()
    summary.update({
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "manifest": os.path.abspath(args.manifest),
        "settings": {"open_set_persons": args.open_set_persons, "val_frac": args.val_frac, "seed": args.seed},
        "usable_crops": int(len(df)), "unusable_crops_left_out": int((full.usable != 1).sum()),
        "images": {k: int(counts.get(k, 0)) for k in ("train", "validation", "test", "open_set", "unused")},
        "persons": {p: int(df[df.part == p].person_id.nunique()) for p in ("train", "validation", "test", "open_set")},
        "x1_seen_rows": int(full.person_id.isin(classes).sum()), "x1_unseen_rows": int(full.person_id.isin(open_set).sum()),
        "tree": os.path.abspath(args.out_dir)})
    with open(os.path.join(out_csv, "ubipr_split_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"{summary['classes']} classes (persons) | images {summary['images']} | open-set persons "
          f"{summary['n_open_set_persons']} | classes with one session-1 bucket (no validation): "
          f"{len(summary['classes_with_one_session1_bucket'])} | without test images: "
          f"{len(summary['classes_without_test_images'])}")
    if summary["persons_without_session1_dropped"]:
        print(f"WARNING: {len(summary['persons_without_session1_dropped'])} persons have no session-1 crop and are "
              "neither a class nor in the open set", file=sys.stderr)
    return summary


if __name__ == "__main__":
    main()
