"""
scripts/33_ubipr_masks.py

UBIPr's official segmentation masks ("Single Eyes Segmented", ubipr1.tar) on the crops of 20_prepare_ubipr.py, as a
masks_<tag>.npz file for 22_anatomical_shapley.py (src/xai/seg_masks.save_mask_file: 256 x 256 model geometry, label
ids into CLASS_NAMES = skin, iris, sclera, lid, caruncle, brow).

The masks are not drawn on UBIPr's distributed photos. Each eye was cut, at a higher resolution and with its own
framing, from the original camera photograph: single_eye/C<c>_S<s>_I<i>_<L|R>.jpg with its mask .png (same size),
named after the photograph's odd (left-eye) class. Checked on Kaggle (Dec 2026): 5,509 photographs, 11,018 eye images,
every one with a mask; class ids odd only; 0 = everything else, 85 = iris, 170 = sclera, 255 = eyebrow (no lid and no
caruncle class: the lids are 'skin' here). A crop of class c, session s, image i therefore takes
  C<c>_S<s>_I<i>_L     if c is odd (UBIPr's eye 'L')
  C<c-1>_S<s>_I<i>_R   if c is even (the other eye of the same photograph).

Per crop, the eye image is registered to 20's source photograph (the photo the crop was cut from):
  1. start: the similarity that maps the two ends of the mask's eye opening (iris + sclera) onto the two annotated
     eye corners of 20's manifest (corner_out / corner_in);
  2. refine: ECC (cv2.findTransformECC, affine) on the region of the crop box, grey levels;
  3. if that fails the checks: start again from SIFT matches + RANSAC (similarity) and refine the same way.
The registration is accepted when (a) the normalised cross-correlation of the photo and the warped eye image over the
crop box is >= --min-ncc and (b) the warped mask's iris centre lies within --max-iris-dist corner distances of the
annotated iris point (when the mask has no iris, e.g. a closed eye, the correlation must reach
--min-ncc-no-iris instead). The mask is then warped (nearest neighbour) into the photo, cut with
20's crop box exactly like the image (border repeated), resized to the crop (240 x 160) and to the model input
(256 x 256) with nearest neighbour, as 17 does for VISOB.

Writes (no image, only labels and numbers)
  <out-dir>/masks_<tag>.npz           accepted crops only, keyed by 20's relpath
  <out-dir>/qc_masks_<tag>.csv        one row per requested crop: status, ncc, iris distance, scale, method, ...
  <out-dir>/summary_masks_<tag>.json  counts by status and session, part areas, settings

Usage (Kaggle; --source = UBIPr's photos (ubipr.tar or the folder), --masks-dir = the single_eye folder of ubipr1):
  python scripts/33_ubipr_masks.py --manifest /tmp/ubipr/ubipr_manifest.csv --source /kaggle/input/.../ubipr.tar \
      --masks-dir /kaggle/input/.../single_eye --sessions 2 --out-dir /kaggle/working/ubipr_masks --tag ubipr

UBIPr is CC BY-NC-SA 4.0 (cite Padole & Proenca, ICB 2012): keep the mask file private like the crops.
"""
import argparse
import importlib.util
import io
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import cv2
import numpy as np
import pandas as pd
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from src.xai.seg_masks import CLASS_NAMES, save_mask_file, to_model_geometry  # noqa: E402

UBIPR_VALUES = {0: "skin", 85: "iris", 170: "sclera", 255: "brow"}     # grey value -> part (checked Dec 2026)
LUT = np.zeros(256, np.uint8)                                          # any other value -> skin
for _v, _name in UBIPR_VALUES.items():
    LUT[_v] = CLASS_NAMES.index(_name)
EYE_VALUES = (85, 170)                                                 # the eye opening: iris + sclera
CROP_SIZE = (240, 160)                                                 # 20's crop (w, h)
NEED = ["relpath", "class_id", "session", "image_idx", "usable", "corner_out_x", "corner_out_y", "corner_in_x",
        "corner_in_y", "iris_x", "iris_y", "crop_x0", "crop_y0", "crop_w", "crop_h"]


def _load20():
    spec = importlib.util.spec_from_file_location("prep20", os.path.join(REPO, "scripts", "20_prepare_ubipr.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def eye_file_stem(class_id, session, idx):
    """single_eye stem of a crop: UBIPr's eye L (odd class) is _L of its own photograph name, eye R (even class) the
    _R of the odd class's name."""
    c = int(class_id)
    return f"C{c}_S{int(session)}_I{int(idx)}_L" if c % 2 else f"C{c - 1}_S{int(session)}_I{int(idx)}_R"


def opening_ends(mask):
    """Left and right end (x, y) of the mask's eye opening (iris + sclera, largest component), or None."""
    eye = np.isin(mask, EYE_VALUES).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(eye, connectivity=8)
    if n < 2:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[big, cv2.CC_STAT_AREA] < 30:
        return None
    ys, xs = np.nonzero(lab == big)
    left = (float(xs.min()), float(np.median(ys[xs <= xs.min() + 1])))
    right = (float(xs.max()), float(np.median(ys[xs >= xs.max() - 1])))
    return left, right


def similarity(src_pts, dst_pts):
    """2 x 3 similarity mapping two source points onto two destination points."""
    (a, b), (c, d) = np.asarray(src_pts, float), np.asarray(dst_pts, float)
    vs, vd = b - a, d - c
    s = np.hypot(*vd) / max(np.hypot(*vs), 1e-6)
    ang = np.arctan2(vd[1], vd[0]) - np.arctan2(vs[1], vs[0])
    R = s * np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    t = c - R @ a
    return np.hstack([R, t[:, None]])


def invert(M):
    return cv2.invertAffineTransform(np.asarray(M, np.float64))


def compose(A, B):
    """A after B, both 2 x 3."""
    A3, B3 = np.vstack([A, [0, 0, 1]]), np.vstack([B, [0, 0, 1]])
    return (A3 @ B3)[:2]


def sift_similarity(eye_gray, photo_gray):
    """Eye -> photo similarity from SIFT + RANSAC, or None."""
    sift = cv2.SIFT_create()
    k1, d1 = sift.detectAndCompute(eye_gray, None)
    k2, d2 = sift.detectAndCompute(photo_gray, None)
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        return None
    good = [a for a, b in (m for m in cv2.BFMatcher().knnMatch(d1, d2, k=2) if len(m) == 2)
            if a.distance < 0.75 * b.distance]
    if len(good) < 8:
        return None
    p1 = np.float32([k1[a.queryIdx].pt for a in good])
    p2 = np.float32([k2[a.trainIdx].pt for a in good])
    M, inl = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None or inl.sum() < 8 or np.hypot(*M[:, 0]) < 1e-3:
        return None
    return M


def region_of(box, shape, margin=0.15):
    x0, y0, w, h = box
    mx, my = int(round(margin * w)), int(round(margin * h))
    a, b = max(0, x0 - mx), max(0, y0 - my)
    c, d = min(shape[1], x0 + w + mx), min(shape[0], y0 + h + my)
    return a, b, c, d


def ncc_over(photo_gray, eye_gray, M_eye2photo, box):
    """Normalised cross-correlation of the photo and the warped eye image over the crop box (inside the photo)."""
    a, b, c, d = region_of(box, photo_gray.shape, 0.0)
    if c - a < 8 or d - b < 8:
        return float("nan")
    T = np.array([[1, 0, -a], [0, 1, -b]], np.float64)
    M = compose(T, M_eye2photo)
    warped = cv2.warpAffine(eye_gray, M, (c - a, d - b), flags=cv2.INTER_LINEAR)
    valid = cv2.warpAffine(np.full(eye_gray.shape, 255, np.uint8), M, (c - a, d - b), flags=cv2.INTER_NEAREST) > 0
    if valid.mean() < 0.5:
        return float("nan")
    x, y = warped[valid].astype(np.float64), photo_gray[b:d, a:c][valid].astype(np.float64)
    if x.std() < 1e-6 or y.std() < 1e-6:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def ecc_refine(photo_gray, eye_gray, M_eye2photo, box, iterations=200):
    """ECC (affine) on the crop region, started at M_eye2photo; returns the refined eye -> photo map or None."""
    a, b, c, d = region_of(box, photo_gray.shape)
    template = photo_gray[b:d, a:c].astype(np.float32)
    if template.shape[0] < 16 or template.shape[1] < 16:
        return None
    # work on the eye image at about the photo's scale (ECC converges better and faster)
    s = float(np.hypot(*np.asarray(M_eye2photo)[:, 0]))
    f = min(1.0, max(s, 0.05))
    small = cv2.resize(eye_gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA).astype(np.float32)
    S = np.array([[f, 0, 0], [0, f, 0]], np.float64)                    # eye -> small
    T = np.array([[1, 0, -a], [0, 1, -b]], np.float64)                  # photo -> region
    M_small2region = compose(T, compose(M_eye2photo, invert(S)))
    warp = invert(M_small2region).astype(np.float32)                    # ECC: region coords -> input (small) coords
    try:
        _, warp = cv2.findTransformECC(template, small, warp, cv2.MOTION_AFFINE,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, 1e-6), None, 5)
    except cv2.error:
        return None
    return compose(invert(T), compose(invert(warp.astype(np.float64)), S))


def label_crop(mask, M_eye2photo, photo_shape, box):
    """The mask in 20's crop geometry (CROP_SIZE) and in the model's (256 x 256), as CLASS_NAMES ids."""
    warped = cv2.warpAffine(mask, M_eye2photo, (photo_shape[1], photo_shape[0]), flags=cv2.INTER_NEAREST,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    x0, y0, w, h = box
    xs, ys = np.arange(x0, x0 + w), np.arange(y0, y0 + h)
    patch = warped[np.clip(ys, 0, photo_shape[0] - 1)][:, np.clip(xs, 0, photo_shape[1] - 1)]   # as 20's crop_image
    crop = np.asarray(Image.fromarray(np.ascontiguousarray(patch)).resize(CROP_SIZE, Image.NEAREST))
    labels = LUT[crop]
    return labels, to_model_geometry(labels)


def iris_distance(mask, M_eye2photo, row, corner_dist):
    """Distance (in corner distances) of the warped mask's iris centre from the annotated iris point; None without iris."""
    ys, xs = np.nonzero(mask == 85)
    if len(xs) < 10:
        return None
    cx, cy = M_eye2photo @ np.array([xs.mean(), ys.mean(), 1.0])
    return float(np.hypot(cx - row["iris_x"], cy - row["iris_y"]) / max(corner_dist, 1e-6))


def process(job):
    """One crop: register, check, label. job = (row dict, photo bytes, eye path, mask path, settings)."""
    row, photo_bytes, eye_path, mask_path, cfg = job
    out = {"relpath": row["relpath"], "eye_file": os.path.basename(eye_path) if eye_path else None, "status": None,
           "method": None, "ncc": np.nan, "iris_dist": np.nan, "scale": np.nan, "angle_deg": np.nan}
    if photo_bytes is None:
        out["status"] = "no_photo"
        return out, None
    if not eye_path or not os.path.exists(eye_path) or not os.path.exists(mask_path):
        out["status"] = "no_mask_file"
        return out, None
    photo = np.asarray(Image.open(io.BytesIO(photo_bytes)).convert("L"))
    eye = cv2.imread(eye_path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if eye is None or mask is None or eye.shape != mask.shape:
        out["status"] = "unreadable_or_size_mismatch"
        return out, None
    box = (int(row["crop_x0"]), int(row["crop_y0"]), int(row["crop_w"]), int(row["crop_h"]))
    corners = sorted([(row["corner_out_x"], row["corner_out_y"]), (row["corner_in_x"], row["corner_in_y"])])
    corner_dist = float(np.hypot(corners[1][0] - corners[0][0], corners[1][1] - corners[0][1]))

    starts = []
    ends = opening_ends(mask)
    if ends is not None:
        starts.append(("corners", similarity(ends, corners)))
    starts.append(("sift", None))                                     # computed only if needed
    best = None
    for method, M0 in starts:
        if method == "sift":
            if best is not None and best["ok"]:
                break
            M0 = sift_similarity(eye, photo)
            if M0 is None:
                continue
        M = ecc_refine(photo, eye, M0, box, cfg["ecc_iterations"]) if cfg["ecc"] else None
        cand = []
        for name, MM in ((method + "+ecc", M), (method, M0)):
            if MM is None:
                continue
            ncc = ncc_over(photo, eye, MM, box)
            dist = iris_distance(mask, MM, row, corner_dist)
            need = cfg["min_ncc"] if dist is not None else max(cfg["min_ncc"], cfg["min_ncc_no_iris"])
            ok = np.isfinite(ncc) and ncc >= need and (dist is None or dist <= cfg["max_iris_dist"])
            cand.append({"method": name, "M": MM, "ncc": ncc, "dist": dist, "ok": bool(ok)})
        for c in cand:
            key = (c["ok"], c["ncc"] if np.isfinite(c["ncc"]) else -2)
            if best is None or key > (best["ok"], best["ncc"] if np.isfinite(best["ncc"]) else -2):
                best = c
    if best is None:
        out["status"] = "no_registration"
        return out, None
    M = best["M"]
    out.update({"method": best["method"], "ncc": best["ncc"],
                "iris_dist": np.nan if best["dist"] is None else best["dist"],
                "scale": float(np.hypot(*M[:, 0])), "angle_deg": float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))})
    if not best["ok"]:
        need = cfg["min_ncc"] if best["dist"] is not None else max(cfg["min_ncc"], cfg["min_ncc_no_iris"])
        low = not (np.isfinite(best["ncc"]) and best["ncc"] >= need)
        out["status"] = "low_ncc" if low else "iris_off"
        return out, None
    crop_labels, model_labels = label_crop(mask, M, photo.shape, box)
    out["status"] = "ok"
    for name in ("iris", "sclera", "brow"):
        out[f"area_{name}"] = float((model_labels == CLASS_NAMES.index(name)).mean())
    return out, model_labels


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="ubipr_manifest.csv of 20_prepare_ubipr.py")
    ap.add_argument("--source", required=True, help="UBIPr's photos: ubipr.tar or its folder (20's --source)")
    ap.add_argument("--masks-dir", required=True, help="the single_eye folder of ubipr1 (eye images + masks)")
    ap.add_argument("--relpaths", default=None, help="CSV with a relpath column: only these crops (default: all usable)")
    ap.add_argument("--sessions", default=None, help="only these sessions, e.g. 2 (default: all)")
    ap.add_argument("--min-ncc", type=float, default=0.8, help="accept: correlation over the crop box at least this")
    ap.add_argument("--min-ncc-no-iris", type=float, default=0.9,
                    help="accept a mask without iris (closed eye: nothing to check the iris against) only above this")
    ap.add_argument("--max-iris-dist", type=float, default=0.12,
                    help="accept: mask iris centre within this many corner distances of the annotated iris")
    ap.add_argument("--no-ecc", action="store_true", help="skip the ECC refinement (checks only)")
    ap.add_argument("--ecc-iterations", type=int, default=200)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--max-images", type=int, default=None, help="smoke run: the first N crops")
    ap.add_argument("--out-dir", default="/kaggle/working/ubipr_masks")
    ap.add_argument("--tag", default="ubipr")
    args = ap.parse_args(argv)
    t0 = time.time()

    df = pd.read_csv(args.manifest)
    missing = set(NEED) - set(df.columns)
    if missing:
        raise SystemExit(f"{args.manifest} lacks {sorted(missing)}: write it with 20_prepare_ubipr.py")
    df = df[df.usable == 1]
    if args.relpaths:
        keep = set(pd.read_csv(args.relpaths).relpath.astype(str).str.replace("\\", "/"))
        df = df[df.relpath.str.replace("\\", "/").isin(keep)]
    if args.sessions:
        df = df[df.session.isin([int(s) for s in str(args.sessions).split(",")])]
    df = df.sort_values("relpath").reset_index(drop=True)
    if args.max_images:
        df = df.head(args.max_images)
    if df.empty:
        raise SystemExit("no crops selected")
    print(f"{len(df)} crops | sessions {dict(df.session.value_counts().sort_index())}", flush=True)

    prep = _load20()
    src = prep.Source(args.source)
    cfg = {"min_ncc": args.min_ncc, "min_ncc_no_iris": args.min_ncc_no_iris, "max_iris_dist": args.max_iris_dist, "ecc": not args.no_ecc,
           "ecc_iterations": args.ecc_iterations}

    def jobs():
        for row in df.to_dict("records"):
            stem = os.path.splitext(os.path.basename(row["relpath"]))[0]
            pair = src.pairs.get(stem, {})
            photo = src.read(pair["jpg"][1]) if "jpg" in pair else None
            e = eye_file_stem(row["class_id"], row["session"], row["image_idx"])
            yield (row, photo, os.path.join(args.masks_dir, e + ".jpg"), os.path.join(args.masks_dir, e + ".png"), cfg)

    qc, relpaths, labels = [], [], []
    done = 0
    pool = ProcessPoolExecutor(args.workers) if args.workers > 1 else None
    results = pool.map(process, jobs(), chunksize=8) if pool else map(process, jobs())
    for out, lab in results:
        qc.append(out)
        if lab is not None:
            relpaths.append(out["relpath"])
            labels.append(lab)
        done += 1
        if done % 250 == 0 or done == len(df):
            ok = sum(q["status"] == "ok" for q in qc)
            print(f"  {done}/{len(df)} | accepted {ok} ({ok / done:.0%}) | {(time.time() - t0) / 60:.1f} min", flush=True)
    if pool:
        pool.shutdown()

    os.makedirs(args.out_dir, exist_ok=True)
    qc = pd.DataFrame(qc).merge(df[["relpath", "class_id", "person_id", "session", "eye", "cam_distance"]]
                                if "person_id" in df.columns else df[["relpath", "class_id", "session"]],
                                on="relpath", how="left")
    qc.to_csv(os.path.join(args.out_dir, f"qc_masks_{args.tag}.csv"), index=False)
    mask_path = os.path.join(args.out_dir, f"masks_{args.tag}.npz")
    meta = {"source": "UBIPr ubipr1.tar (Single Eyes Segmented), registered to 20's photographs by 33_ubipr_masks.py",
            "values": {str(k): v for k, v in UBIPR_VALUES.items()}, "absent_classes": ["lid", "caruncle"],
            "settings": vars(args), "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "licence": "CC BY-NC-SA 4.0; cite Padole & Proenca ICB 2012"}
    if labels:
        save_mask_file(mask_path, relpaths, np.stack(labels), CLASS_NAMES, meta)
    ok = qc[qc.status == "ok"]
    summary = {
        "crops": int(len(qc)), "accepted": int(len(ok)), "accepted_share": float(len(ok) / len(qc)),
        "by_status": {k: int(v) for k, v in qc.status.value_counts().items()},
        "accepted_by_session": {str(k): int(v) for k, v in ok.session.value_counts().sort_index().items()},
        "crops_by_session": {str(k): int(v) for k, v in qc.session.value_counts().sort_index().items()},
        "by_method": {str(k): int(v) for k, v in ok.method.value_counts().items()},
        "ncc_accepted": ok.ncc.describe().round(4).to_dict() if len(ok) else {},
        "iris_dist_accepted": ok.iris_dist.describe().round(4).to_dict() if len(ok) else {},
        "part_area_mean": {p: float(ok[f"area_{p}"].mean()) for p in ("iris", "sclera", "brow")
                           if f"area_{p}" in ok and len(ok)},
        "mask_file": mask_path if labels else None, "class_names": list(CLASS_NAMES),
        "absent_classes": ["lid", "caruncle"], "settings": {k: v for k, v in vars(args).items()},
        "minutes": round((time.time() - t0) / 60, 2)}
    with open(os.path.join(args.out_dir, f"summary_masks_{args.tag}.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"accepted {summary['accepted']} of {summary['crops']} ({summary['accepted_share']:.0%}) | "
          f"{summary['by_status']} | methods {summary['by_method']} | {summary['minutes']} min")
    return summary


if __name__ == "__main__":
    main()
