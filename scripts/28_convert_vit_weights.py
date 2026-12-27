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

ResNet-50 (the phase 2 robust CNN, src/models/resnet.py): ``robust_r50`` = RobustBench Salman2020Do_R50
(adversarially trained, l_inf 4/255; Salman et al., NeurIPS 2020) and ``clean_r50`` = torchvision resnet50
IMAGENET1K_V1, both preset resnet50; files rn_<name>.npz / .json (torchvision key names).

Swin-B (the phase 2 third pair, src/models/swin.py): ``robust_swin`` = RobustBench Liu2023Comprehensive_Swin-B
(ARES; adversarially trained, l_inf 4/255) and ``clean_swin`` = timm swin_base_patch4_window7_224.ms_in1k (ImageNet-1k
only, as the robust one), both preset swin_b; files swin_<name>.npz / .json (timm key names). About 0.35 GB each.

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
    prefix = vc.family(preset)
    npz = os.path.join(args.out_dir, f"{prefix}_{name}.npz")
    np.savez(npz, **state)

    x = parity_images(args.n_images, args.size, args.seed)
    with torch.no_grad():
        logits = model(torch.from_numpy(x).permute(0, 3, 1, 2)).float().numpy()
    np.savez(os.path.join(args.out_dir, f"parity_{name}.npz"), images=x, logits=logits)

    meta = {"source": source, "preset": preset, "npz": os.path.basename(npz), "sha256": sha256(npz),
            "n_keys": len(state), "n_values": int(sum(v.size for v in state.values())),
            "keys_head": sorted(k for k in state if k.startswith(("head.", "fc."))),
            "torch": torch.__version__, "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "code_commit": git_commit()}
    with open(os.path.join(args.out_dir, f"{prefix}_{name}.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"exported {len(state)} tensors ({meta['n_values']:,} values) of {source} as preset {preset} -> {npz}")
    return meta


def step_parity(args, name):
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
    from src.models import resnet as rn
    from src.models import swin as sw
    from src.models.vit import build_vit_classifier, load_vit_weights, vit_backbone
    import tensorflow as tf

    meta_path = next((p for p in (os.path.join(args.out_dir, f"{f}_{name}.json") for f in ("vit", "rn", "swin"))
                      if os.path.exists(p)), None)
    if meta_path is None:
        raise SystemExit(f"no vit_ / rn_ / swin_{name}.json in {args.out_dir}: run --step export first")
    with open(meta_path) as f:
        meta = json.load(f)
    is_rn = meta["preset"] in rn.RESNET_PRESETS
    is_swin = meta["preset"] in sw.SWIN_PRESETS
    npz = os.path.join(args.out_dir, meta["npz"])
    with np.load(os.path.join(args.out_dir, f"parity_{name}.npz")) as z:
        x, ref = z["images"], z["logits"]
    build, load = ((rn.build_resnet_classifier, rn.load_resnet_weights) if is_rn
                   else (sw.build_swin_classifier, sw.load_swin_weights) if is_swin
                   else (build_vit_classifier, load_vit_weights))
    model = build(meta["preset"], n_classes=ref.shape[1], image_size=x.shape[1])
    report = load(model, npz)
    out = np.concatenate([model(x[i:i + 8], training=False).numpy() for i in range(0, len(x), 8)])
    diff = np.abs(out - ref)
    scale = float(np.abs(ref).max())
    top1 = float(np.mean(out.argmax(1) == ref.argmax(1)))
    result = {"max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()), "max_abs_logit": scale,
              "top1_agreement": top1, "n_images": int(len(x)), "tol": args.tol, "load_report": report}

    # the recognition models' geometry: 256 x 256 (ViT: 16 x 16 tokens, resized position embeddings; ResNet: 8 x 8)
    if is_swin:                                  # 256 x 256 in, resized to 224 inside: the 7 x 7 grid
        cfg = {"model": {"input_shape": [256, 256, 3]}, "swin": {"preset": meta["preset"], "freeze_stages": 0}}
        image, grid = sw.swin_backbone(cfg)
        backbone = tf.keras.Model(image, grid)
        sw.load_swin_weights(backbone, npz)
        g = backbone(np.full((2, 256, 256, 3), 0.5, np.float32), training=False)
        result["backbone_256"] = {"grid_shape": list(g.shape), "finite": bool(np.isfinite(g.numpy()).all())}
    elif is_rn:
        cfg = {"model": {"input_shape": [256, 256, 3]}, "resnet": {"preset": meta["preset"], "freeze_stages": 0}}
        image, grid = rn.resnet_backbone(cfg)
        backbone = tf.keras.Model(image, grid)
        rn.load_resnet_weights(backbone, npz)
        g = backbone(np.full((2, 256, 256, 3), 0.5, np.float32), training=False)
        result["backbone_256"] = {"grid_shape": list(g.shape), "finite": bool(np.isfinite(g.numpy()).all())}
    else:
        cfg = {"model": {"input_shape": [256, 256, 3]}, "vit": {"preset": meta["preset"], "freeze_blocks": 0}}
        image, cls, grid = vit_backbone(cfg)
        backbone = tf.keras.Model(image, [cls, grid])
        load_vit_weights(backbone, npz)
        c, g = backbone(np.full((2, 256, 256, 3), 0.5, np.float32), training=False)
        result["backbone_256"] = {"cls_shape": list(c.shape), "grid_shape": list(g.shape),
                                  "finite": bool(np.isfinite(c.numpy()).all() and np.isfinite(g.numpy()).all())}
    result["passed"] = bool(top1 == 1.0 and result["max_abs_diff"] < args.tol and result["backbone_256"]["finite"])
    meta["parity"] = result
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(result, indent=1))
    print("PARITY", "PASSED" if result["passed"] else "FAILED", f"({name}: {meta['source']})")
    if not result["passed"]:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--source", required=True, help="robust | clean | robust_r50 | clean_r50 | robust_swin | "
                                                    "clean_swin | robustbench:<name> | "
                                                    "timm:<name> | torchvision:<name> | random:<preset>")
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
    name = args.name or {"robust": "robust", "clean": "clean", "robust_r50": "robust_r50",
                         "clean_r50": "clean_r50", "robust_swin": "robust_swin",
                         "clean_swin": "clean_swin"}.get(args.source,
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
