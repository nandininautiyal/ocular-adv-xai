"""
scripts/28_convert_vit_weights.py

Phase 2: get the ViT weights into the tf-keras ViT of src/models/vit.py, and prove the port is exact.

Two steps, each in its own process (TensorFlow and PyTorch never share one, as everywhere in this repo):

1. ``--step export`` (PyTorch): load the source model (RobustBench downloads the robust checkpoint from
   Google Drive; timm downloads the clean one), write ``vit_<name>.npz`` (timm key names) and
   ``vit_<name>.json`` (source, preset, sha256, keys), and run the torch model on parity images
   (random pixels and smooth random images in [0, 1], 224 x 224), saved with their logits.
2. ``--step parity`` (TensorFlow): build the ImageNet classifier of the preset in tf-keras at 224,
   load the .npz, run the same images, compare with the torch logits. Stops (exit 1) unless the
   top-1 classes agree on every image and the largest logit difference is below --tol.
   Then builds the 256 x 256 backbone the recognition models use (position embeddings resized to
   16 x 16) and checks that it loads and gives finite tokens.

``--step all`` (default) runs export, then parity in a subprocess. Only use the weights after a pass.

Sources (--source): ``robust`` = RobustBench Singh2023Revisiting_ViT-S-ConvStem (adversarially trained,
l_inf 4/255; preset vit_s_convstem; the phase 2 model) or ``clean`` = timm deit_small_patch16_224
(preset vit_s_patch; the clean counterpart). Any ``robustbench:<name>`` / ``timm:<name>`` with a
matching ``--preset`` also works.

Kaggle (CPU is enough, about 5 min; Internet on):
    !pip install -q git+https://github.com/RobustBench/robustbench.git
    !python scripts/28_convert_vit_weights.py --source robust --out-dir /kaggle/working/vit_weights
    !python scripts/28_convert_vit_weights.py --source clean --out-dir /kaggle/working/vit_weights
Save the output as a PRIVATE Kaggle dataset; 03 takes it with --backbone-weights.

Smoke test without downloads (random tiny model, the same code path):
    python scripts/28_convert_vit_weights.py --source random:vit_tiny_test --out-dir /tmp/vitw
"""

import argparse
import datetime
import json
import os
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402


def parity_images(n, size, seed):
    """Half uniform noise, half smooth random images (upsampled 8 x 8 noise): both in [0, 1], float32 NHWC."""
    rng = np.random.default_rng(seed)
    noise = rng.uniform(0, 1, (n - n // 2, size, size, 3))
    coarse = rng.uniform(0, 1, (n // 2, 8, 8, 3))
    smooth = np.repeat(np.repeat(coarse, size // 8, axis=1), size // 8, axis=2)
    return np.clip(np.concatenate([noise, smooth]), 0, 1).astype(np.float32)


def resolve(source):
    from src.models.vit_convert import SOURCES
    return SOURCES.get(source, source)


def sha256(path, chunk=1 << 20):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git_commit():
    try:
        return subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def step_export(args, name):
    import torch
    from src.models import vit_convert as vc

    source = resolve(args.source)
    if source.startswith("random:"):                       # smoke test: random reference model, no download
        preset = source.split(":", 1)[1]
        model = vc.normalised(vc.torch_reference(preset))
    else:
        model, preset = vc.fetch(source, args.model_dir)
    preset = args.preset or preset
    if preset is None:
        raise SystemExit(f"no preset known for {source}: pass --preset")
    state = vc.export_state(model)
    npz = os.path.join(args.out_dir, f"vit_{name}.npz")
    np.savez(npz, **state)

    x = parity_images(args.n_images, args.size, args.seed)
    with torch.no_grad():
        logits = model(torch.from_numpy(x).permute(0, 3, 1, 2)).float().numpy()
    np.savez(os.path.join(args.out_dir, f"parity_{name}.npz"), images=x, logits=logits)

    meta = {"source": source, "preset": preset, "npz": os.path.basename(npz), "sha256": sha256(npz),
            "n_keys": len(state), "n_values": int(sum(v.size for v in state.values())),
            "keys_head": sorted(k for k in state if k.startswith("head.")),
            "torch": torch.__version__, "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "code_commit": git_commit()}
    with open(os.path.join(args.out_dir, f"vit_{name}.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"exported {len(state)} tensors ({meta['n_values']:,} values) of {source} as preset {preset} -> {npz}")
    return meta


def step_parity(args, name):
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
    from src.models.vit import build_vit_classifier, load_vit_weights, vit_backbone
    import tensorflow as tf

    with open(os.path.join(args.out_dir, f"vit_{name}.json")) as f:
        meta = json.load(f)
    npz = os.path.join(args.out_dir, meta["npz"])
    with np.load(os.path.join(args.out_dir, f"parity_{name}.npz")) as z:
        x, ref = z["images"], z["logits"]
    model = build_vit_classifier(meta["preset"], n_classes=ref.shape[1], image_size=x.shape[1])
    report = load_vit_weights(model, npz)
    out = np.concatenate([model(x[i:i + 8], training=False).numpy() for i in range(0, len(x), 8)])
    diff = np.abs(out - ref)
    scale = float(np.abs(ref).max())
    top1 = float(np.mean(out.argmax(1) == ref.argmax(1)))
    result = {"max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()), "max_abs_logit": scale,
              "top1_agreement": top1, "n_images": int(len(x)), "tol": args.tol, "load_report": report}

    # the recognition models' geometry: 256 x 256, 16 x 16 tokens, resized position embeddings
    cfg = {"model": {"input_shape": [256, 256, 3]}, "vit": {"preset": meta["preset"], "freeze_blocks": 0}}
    image, cls, grid = vit_backbone(cfg)
    backbone = tf.keras.Model(image, [cls, grid])
    load_vit_weights(backbone, npz)
    c, g = backbone(np.full((2, 256, 256, 3), 0.5, np.float32), training=False)
    result["backbone_256"] = {"cls_shape": list(c.shape), "grid_shape": list(g.shape),
                              "finite": bool(np.isfinite(c.numpy()).all() and np.isfinite(g.numpy()).all())}
    result["passed"] = bool(top1 == 1.0 and result["max_abs_diff"] < args.tol and result["backbone_256"]["finite"])
    meta["parity"] = result
    with open(os.path.join(args.out_dir, f"vit_{name}.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(result, indent=1))
    print("PARITY", "PASSED" if result["passed"] else "FAILED", f"({name}: {meta['source']})")
    if not result["passed"]:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--source", required=True, help="robust | clean | robustbench:<name> | timm:<name> | random:<preset>")
    ap.add_argument("--preset", default=None, help="vit.py preset (default: known for robust / clean)")
    ap.add_argument("--name", default=None, help="file stem (default: the source name)")
    ap.add_argument("--step", choices=("all", "export", "parity"), default="all")
    ap.add_argument("--out-dir", default="/kaggle/working/vit_weights")
    ap.add_argument("--model-dir", default="./rb_models", help="RobustBench download folder")
    ap.add_argument("--n-images", type=int, default=16)
    ap.add_argument("--size", type=int, default=224, help="parity resolution = the pretraining one (224)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tol", type=float, default=1e-3, help="largest allowed |logit difference|")
    args = ap.parse_args()
    name = args.name or {"robust": "robust", "clean": "clean"}.get(args.source,
                                                                    args.source.replace(":", "_").replace("/", "_"))
    os.makedirs(args.out_dir, exist_ok=True)
    if args.step in ("all", "export"):
        step_export(args, name)
    if args.step == "parity":
        step_parity(args, name)
    elif args.step == "all":                      # TensorFlow in its own process
        cmd = [sys.executable, os.path.abspath(__file__), "--step", "parity", "--source", args.source,
               "--name", name, "--out-dir", args.out_dir, "--tol", str(args.tol)]
        sys.exit(subprocess.run(cmd).returncode)


if __name__ == "__main__":
    main()
