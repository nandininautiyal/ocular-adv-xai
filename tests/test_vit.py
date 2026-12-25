"""Phase 2 ViTs (src/models/vit.py, src/models/vit_convert.py, scripts/28, 03 --arch vit_*): the port is exact,
the models keep the pipeline's contract, and 03 trains, records and reloads them. CPU, tiny preset."""
import copy
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import tensorflow as tf
import yaml

from conftest import REPO, make_images
from src.models import anatomy_model as am
from src.models import vit
from src.models.arcface_inference import find_feature_layer, get_margin_free, load_checkpoint
from test_anatomy_model import _train, split_tree, train_script  # noqa: F401  (split_tree is a fixture)

N_CLASSES = 3
HAVE_TORCH = all(__import__("importlib").util.find_spec(m) is not None for m in ("torch", "timm"))


def vit_cfg(preset="vit_tiny_test", freeze_blocks=1, **training):
    with open(os.path.join(REPO, "configs", "vit_robust.yml")) as f:
        cfg = yaml.safe_load(f)
    cfg["model"].update({"dense_units": 16, "n_classes": N_CLASSES})
    cfg["anatomy"]["hidden"] = 8
    cfg["vit"].update({"preset": preset, "freeze_blocks": freeze_blocks})
    cfg["training"].update({"learning_rate": 1e-3, **training})
    return cfg


@pytest.fixture(scope="module")
def models():
    tf.keras.utils.set_random_seed(0)
    return {arch: am.build_anatomy_model(vit_cfg(), arch) for arch in vit.VIT_ARCHS}


@pytest.fixture(scope="module")
def x():
    return make_images(4)


@pytest.fixture(scope="module")
def tiny_weights(tmp_path_factory):
    """Random torch reference of vit_tiny_test exported by script 28 (export step only, torch process)."""
    if not HAVE_TORCH:
        pytest.skip("torch / timm not installed")
    out = tmp_path_factory.mktemp("vitw")
    subprocess.run([sys.executable, os.path.join(REPO, "scripts", "28_convert_vit_weights.py"), "--source",
                    "random:vit_tiny_test", "--name", "tiny", "--step", "export", "--out-dir", str(out)],
                   check=True, capture_output=True)
    return out


# ------------------------------------------------------------------ the models keep the contract

def test_vit_archs_build_run_and_keep_the_contract(models, x):
    for arch, model in models.items():
        assert model.name == f"anatomy_{arch}" and am.model_arch(model) == arch
        assert len(model.inputs) == 2 and tuple(model.inputs[0].shape[1:]) == (256, 256, 3)
        probs = model.predict_on_batch([x, np.zeros((len(x), N_CLASSES), np.float32)])
        assert probs.shape == (4, N_CLASSES)
        np.testing.assert_allclose(probs.sum(1), 1.0, rtol=1e-5)
        assert find_feature_layer(model) == vit.TOKEN_GRID_LAYER and am.feature_grid(model) == (16, 16)
        features, logits = get_margin_free(model, find_feature_layer(model))(x)
        assert features.shape == (4, 16, 16, 32) and logits.shape == (4, N_CLASSES)
        assert np.isfinite(logits.numpy()).all() and np.abs(logits.numpy()).max() <= 64.0 + 1e-4
    assert am.attention_maps(models["vit_attn"], x).shape == (4, 16, 16, 1)
    with pytest.raises(ValueError):
        am.attention_maps(models["vit_cls"], x)


def test_save_and_reload_give_identical_outputs(models, x, tmp_path):
    for arch, model in models.items():
        path = tmp_path / f"{arch}.keras"
        model.save(path)
        again = load_checkpoint(str(path))
        assert am.model_arch(again) == arch
        np.testing.assert_allclose(get_margin_free(again)(x).numpy(), get_margin_free(model)(x).numpy(), atol=1e-5)


def test_freezing_follows_freeze_blocks(models):
    model = models["vit_cls"]                            # tiny: 2 blocks, freeze_blocks 1
    trainable = {layer.name: layer.trainable for layer in model.layers}
    assert not trainable["vit_block_0"] and trainable["vit_block_1"]
    assert not any(v for k, v in trainable.items() if k.startswith(("vit_stem_", "vit_normalize")))
    assert not trainable["vit_embed"]
    assert trainable["vit_norm"] and trainable["head_dense"] and trainable["arcface"]
    frozen = am.build_anatomy_model(vit_cfg(freeze_blocks=2), "vit_cls")
    assert not frozen.get_layer("vit_block_1").trainable
    with pytest.raises(ValueError):
        vit.vit_settings(vit_cfg(freeze_blocks=3))


def test_real_presets_need_weights():
    cfg = vit_cfg(preset="vit_s_convstem")
    with pytest.raises(ValueError, match="no ViT weights"):
        am.build_anatomy_model(cfg, "vit_cls")
    with pytest.raises(ValueError, match="unknown vit preset"):
        vit.vit_settings(vit_cfg(preset="vit_huge"))


def test_vit_configs_are_the_anatomy_recipe_plus_the_vit_section():
    with open(os.path.join(REPO, "configs", "anatomy.yml")) as f:
        anatomy = yaml.safe_load(f)
    for name, preset in (("vit_robust", "vit_s_convstem"), ("vit_clean", "vit_s_patch")):
        with open(os.path.join(REPO, "configs", f"{name}.yml")) as f:
            cfg = yaml.safe_load(f)
        assert cfg.pop("vit") == {"preset": preset, "weights": None, "freeze_blocks": 9, "allow_random_init": False}
        assert cfg == anatomy


# ------------------------------------------------------------------ the port is exact

def test_conv_stem_pads_like_torch():
    """A stride-2 3 x 3 convolution must see one zero pixel on EVERY side (Keras 'same' pads bottom/right only)."""
    model = vit.build_vit_classifier("vit_tiny_test", n_classes=2)
    pad = model.get_layer("vit_stem_pad0")
    out = pad(np.ones((1, 224, 224, 3), np.float32)).numpy()
    assert out.shape == (1, 226, 226, 3) and out[0, 0].sum() == 0 and out[0, -1].sum() == 0
    assert model.get_layer("vit_stem_conv0").padding == "valid"


def test_weights_match_the_torch_reference(tiny_weights):
    """Same logits as the torch model (timm ViT + RobustBench's ConvBlock) on the parity images: the whole port."""
    with np.load(tiny_weights / "parity_tiny.npz") as z:
        images, want = z["images"], z["logits"]
    model = vit.build_vit_classifier("vit_tiny_test", n_classes=want.shape[1])
    report = vit.load_vit_weights(model, tiny_weights / "vit_tiny.npz")
    assert report["keys_ignored"] == [] and report["keys_used"] == report["keys_in_file"]
    np.testing.assert_allclose(model(images).numpy(), want, atol=1e-5)


def test_script_28_parity_step_passes_and_records(tiny_weights):
    run = subprocess.run([sys.executable, os.path.join(REPO, "scripts", "28_convert_vit_weights.py"), "--source",
                          "random:vit_tiny_test", "--name", "tiny", "--step", "parity", "--out-dir", str(tiny_weights)],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    meta = json.loads((tiny_weights / "vit_tiny.json").read_text())
    assert meta["parity"]["passed"] and meta["parity"]["top1_agreement"] == 1.0
    assert meta["sha256"] == hashlib.sha256((tiny_weights / "vit_tiny.npz").read_bytes()).hexdigest()
    assert meta["parity"]["backbone_256"]["grid_shape"] == [2, 16, 16, 32]


def test_recognition_model_loads_the_weights_at_256(tiny_weights):
    cfg = vit_cfg()
    cfg["vit"]["weights"] = str(tiny_weights / "vit_tiny.npz")
    model = am.build_anatomy_model(cfg, "vit_attn")
    with np.load(tiny_weights / "vit_tiny.npz") as z:
        state = {k: z[k] for k in z.files}
    np.testing.assert_array_equal(model.get_layer("vit_stem_conv0").get_weights()[0],
                                  np.transpose(state["patch_embed.proj.stem.0.weight"], (2, 3, 1, 0)))
    cls_token, pos = model.get_layer("vit_embed").get_weights()
    np.testing.assert_array_equal(cls_token, state["cls_token"])
    assert pos.shape == (1, 257, 32)                                 # 14 x 14 resized to 16 x 16
    np.testing.assert_array_equal(pos[:, 0], state["pos_embed"][:, 0])
    np.testing.assert_array_equal(model.get_layer("vit_block_1").fc2.get_weights()[0], state["blocks.1.mlp.fc2.weight"].T)


def test_loader_is_strict(tiny_weights):
    with np.load(tiny_weights / "vit_tiny.npz") as z:
        state = {k: z[k] for k in z.files}
    model = vit.build_vit_classifier("vit_tiny_test", n_classes=state["head.bias"].shape[0])
    missing = {k: v for k, v in state.items() if k != "blocks.0.attn.qkv.bias"}
    with pytest.raises(KeyError, match="blocks.0.attn.qkv.bias"):
        vit.load_vit_weights(model, missing)
    with pytest.raises(ValueError, match="not used"):
        vit.load_vit_weights(model, {**state, "dist_token": np.zeros((1, 1, 32), np.float32)})
    wrong = copy.deepcopy(state)
    wrong["norm.weight"] = np.ones(31, np.float32)
    with pytest.raises(ValueError, match="shape"):
        vit.load_vit_weights(model, wrong)


def test_resize_pos_embed_keeps_the_class_token_and_constant_fields():
    pos = np.concatenate([np.full((1, 1, 4), 7.0), np.full((1, 196, 4), 0.25)], axis=1).astype(np.float32)
    out = vit.resize_pos_embed(pos, (16, 16))
    assert out.shape == (1, 257, 4) and (out[:, 0] == 7).all()
    np.testing.assert_allclose(out[:, 1:], 0.25, atol=1e-5)
    assert vit.resize_pos_embed(pos, (14, 14)) is not None and vit.resize_pos_embed(pos, (14, 14)).shape == pos.shape


def test_attention_weights_and_rollout(models, x):
    w = vit.attention_weights(models["vit_cls"], x[:2])
    assert w.shape == (2, 2, 2, 257, 257)
    np.testing.assert_allclose(w.sum(-1), 1.0, atol=1e-5)
    roll = vit.attention_rollout(w)
    assert roll.shape == (2, 256) and (roll >= 0).all()
    np.testing.assert_allclose(roll.sum(1), 1.0, atol=1e-6)
    uniform = np.full((1, 1, 1, 5, 5), 0.2)
    np.testing.assert_allclose(vit.attention_rollout(uniform), 0.25, atol=1e-6)


# ------------------------------------------------------------------ 03 trains them

@pytest.mark.parametrize("arch", vit.VIT_ARCHS)
def test_03_trains_a_vit_and_records_the_weights(split_tree, tmp_path, monkeypatch, tiny_weights, arch):  # noqa: F811
    tree, _, _ = split_tree
    cfg_path = tmp_path / "vit_tiny.yml"
    cfg_path.write_text(yaml.safe_dump(vit_cfg(epochs=2), sort_keys=False))
    weights = tiny_weights / "vit_tiny.npz"
    out = tmp_path / "models"
    run = _train(monkeypatch, tree, out, "--cfg", cfg_path, "--arch", arch, "--backbone-weights", weights)
    assert run["arch"] == arch and run["epochs_run"] == 2
    assert run["cfg"]["vit"]["preset"] == "vit_tiny_test" and run["cfg"]["vit"]["freeze_blocks"] == 1
    assert run["cfg"]["vit"]["weights_sha256"] == hashlib.sha256(weights.read_bytes()).hexdigest()
    model = load_checkpoint(str(out / "Xception_ArcFace_t.keras"))
    assert am.model_arch(model) == arch
    with np.load(weights) as z:                          # the frozen block kept the pretrained weights
        np.testing.assert_array_equal(model.get_layer("vit_block_0").qkv.get_weights()[0],
                                      z["blocks.0.attn.qkv.weight"].T)
    results = json.loads((out / "results_t.json").read_text())
    assert 0 <= results["test_acc_margin_free"] <= 1


def test_03_refuses_backbone_weights_for_other_archs(split_tree, tmp_path, monkeypatch):  # noqa: F811
    tree, _, cfg_path = split_tree
    with pytest.raises(SystemExit):
        _train(monkeypatch, tree, tmp_path / "m", "--cfg", cfg_path, "--arch", "gap", "--backbone-weights", "w.npz")


# ------------------------------------------------------------------ the rest of the pipeline runs on them

def test_cam_layer_gets_gradients_in_both_heads(models, x):
    from src.xai.attribution import layercam
    for arch, model in models.items():
        net = get_margin_free(model, vit.TOKEN_GRID_LAYER)
        with tf.GradientTape() as tape:
            features, logits = net(x[:2])
            score = tf.reduce_sum(logits[:, 0])
        grad = tape.gradient(score, features)
        assert grad is not None and float(tf.reduce_max(tf.abs(grad))) > 0, arch
        maps = layercam(model, x[:2], class_idx=0, target_layer=vit.TOKEN_GRID_LAYER, size=None)
        assert maps.shape[-2:] == (16, 16) and np.isfinite(maps).all()


def test_pgd_runs_on_a_vit_within_the_budget(models, x):
    from src.attacks.whitebox import pgd
    model = models["vit_attn"]
    eps = 4 / 255
    adv = pgd(x[:2], model, eps, steps=3)
    assert adv.shape == x[:2].shape and np.abs(adv - x[:2]).max() <= eps + 1e-6
    assert adv.min() >= 0 and adv.max() <= 1


# ------------------------------------------------------------------ 24 and 22 (-> 23) run on the ViTs

from test_masking import SMALL, _write_images, masking_script  # noqa: E402,F401  (masking_script is a fixture)
from test_anatomical_shapley import analyse, common, inputs, script  # noqa: E402,F401  (fixtures)


def _perturbed(arch, seed=5, n_classes=N_CLASSES):
    """A tiny ViT with a non-trivial head (random weights moved), so attacks and Shapley values are not degenerate."""
    tf.keras.utils.set_random_seed(seed)
    cfg = vit_cfg()
    cfg["model"]["n_classes"] = n_classes
    model = am.build_anatomy_model(cfg, arch)
    rng = np.random.default_rng(seed)
    model.set_weights([w + rng.normal(0, 0.3, w.shape).astype(np.float32) for w in model.get_weights()])
    return model


@pytest.mark.parametrize("arch", vit.VIT_ARCHS)
def test_24_gradient_masking_runs_on_a_vit(masking_script, tmp_path, arch):  # noqa: F811
    net = _perturbed(arch)
    clean = (np.round(make_images(N_CLASSES, seed=1) * 255.0) / 255.0).astype(np.float32)
    from src.models.arcface_inference import predict_logits
    truth = predict_logits(net, clean).argmax(1)
    ckpt = tmp_path / f"{arch}.keras"
    net.save(ckpt)
    correct = _write_images(tmp_path, clean[:3], truth[:3])
    out = tmp_path / "out"
    masking_script.main(["--ckpt", str(ckpt), "--correct-csv", str(correct), "--out-dir", str(out),
                         "--max-images", "3", "--per-class", "3", "--tag", arch] + SMALL)
    rows = pd.read_csv(out / f"rows_masking_{arch}.csv")
    summary = json.loads((out / f"summary_masking_{arch}.json").read_text())
    attacked = rows[rows.test != "gradient"]
    assert (attacked.pert_linf_levels <= attacked.budget_levels).all()
    assert (attacked.success == (attacked.pred != attacked.true_idx)).all()
    assert rows[rows.test == "gradient"].grad_l2.notna().all()
    assert summary["arch"] == arch and summary["has_attention"] == (arch == "vit_attn")
    assert isinstance(summary["masking_flags"], list)
    if arch == "vit_attn":                                   # 256 tokens: weights in [1/256, 1]
        g = rows[rows.test == "gradient"]
        assert g.attn_max_weight.between(1 / 256 - 1e-6, 1).all()


@pytest.mark.parametrize("arch", vit.VIT_ARCHS)
def test_22_asa_and_23_run_on_a_vit(script, analyse, inputs, tmp_path, arch):  # noqa: F811
    ckpt = tmp_path / f"{arch}.keras"
    _perturbed(arch, n_classes=int(inputs["frame"].true_idx.max()) + 1).save(ckpt)
    out = tmp_path / "out"
    args = common(inputs, out)
    args[1] = str(ckpt)
    script.main(args + ["--max-images", "2", "--levels", "2", "--attacks", "fgsm,pgd,bpda_pgd", "--defences", "jpeg",
                        "--steps", "2", "--baselines", "mean", "--cams", "layercam", "--tag", arch])
    rows = pd.read_csv(out / f"rows_asa_{arch}.csv")
    summary = json.loads((out / f"summary_asa_{arch}.json").read_text())
    assert len(rows) and rows.filter(like="phi_").notna().all().all()
    assert summary["anatomy"]["arch"] == arch
    checks = analyse.check_rows(rows, summary)
    assert checks


@pytest.mark.parametrize("arch", vit.VIT_ARCHS)
def test_14_adaptive_attacks_run_on_a_vit(tmp_path, arch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("adaptive_14", os.path.join(REPO, "scripts", "14_adaptive_attacks.py"))
    script14 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script14)
    net = _perturbed(arch)
    clean = (np.round(make_images(N_CLASSES, seed=1) * 255.0) / 255.0).astype(np.float32)
    from src.models.arcface_inference import predict_logits
    truth = predict_logits(net, clean).argmax(1)
    ckpt = tmp_path / f"{arch}.keras"
    net.save(ckpt)
    correct = _write_images(tmp_path, clean[:2], truth[:2])
    out = tmp_path / "out"
    script14.main(["--ckpt", str(ckpt), "--correct-csv", str(correct), "--out-dir", str(out), "--epsilons", "0.0078431",
                   "--batch-size", "2", "--max-images", "2", "--steps", "2", "--xai", "layercam", "--tag", arch])
    table = pd.read_csv(out / f"rows_adaptive_{arch}.csv")
    n = table.image_id.nunique()                       # one image per predicted class (--per-class 1)
    assert n >= 1 and len(table) == n * 3 * 2          # 3 attacks x 2 defences per image
    assert (table.pert_linf_levels <= 2).all() and table.layercam_vs_defended_clean_spearman.notna().any()


# ------------------------------------------------------------------ 29: transfer attacks

def _script29():
    import importlib.util
    spec = importlib.util.spec_from_file_location("transfer_29", os.path.join(REPO, "scripts", "29_transfer_attacks.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_29_transfer_matrix(tmp_path):
    """29: images correct for every model, a source x target matrix, white-box on the diagonal, budgets kept.

    Two random tiny ViTs rarely agree on labels, so the two "models" are one perturbed vit_cls saved twice
    (a and b): every transfer then equals the white-box attack, which the test checks."""
    from src.models.arcface_inference import predict_logits
    net = _perturbed("vit_cls")
    clean = (np.round(make_images(N_CLASSES, seed=1) * 255.0) / 255.0).astype(np.float32)
    truth = predict_logits(net, clean).argmax(1)
    ckpts = {"a": tmp_path / "a.keras", "b": tmp_path / "b.keras"}
    for p in ckpts.values():
        net.save(p)
    path = _write_images(tmp_path, clean, truth)
    out = tmp_path / "transfer"
    s29 = _script29()
    s29.main(["--models", ",".join(f"{a}={p}" for a, p in ckpts.items()),
              "--correct-csvs", ",".join(f"{a}={path}" for a in ckpts), "--per-class", "5",
              "--epsilons", "0.0078431,0.0313725", "--steps", "2", "--batch-size", "2", "--out-dir", str(out),
              "--tag", "t"])
    rows = pd.read_csv(out / "rows_transfer_t.csv")
    n = rows.image_id.nunique()
    assert n == len(clean) and len(rows) == n * 2 * 2 * 2 * 2 * 2   # images x sources x attacks x budgets x defences x targets
    assert (rows.white_box == (rows.source == rows.target)).all()
    assert (rows.pert_linf_levels <= rows.budget_levels + 1e-3).all()
    wide = rows.pivot_table(index=["image_id", "source", "attack", "budget_levels", "defence"], columns="target",
                            values="success")
    assert (wide["a"] == wide["b"]).all()                     # identical models: transfer = white-box
    matrix = pd.read_csv(out / "matrix_transfer_t.csv")
    assert len(matrix) == 2 * 2 * 2 * 2 * 2 and matrix.success_rate.between(0, 1).all()
    summary = json.loads((out / "summary_transfer_t.json").read_text())
    assert set(summary["models"]) == {"a", "b"} and summary["budget_levels"] == [2, 8]

    other_dir = tmp_path / "other"                            # the same images under other class indexes: refused
    other_dir.mkdir()
    other = _write_images(other_dir, clean, (truth + 1) % N_CLASSES)
    shifted = pd.read_csv(other).assign(relpath=pd.read_csv(path).relpath)
    shifted.to_csv(other, index=False)
    with pytest.raises(SystemExit, match="true_idx"):
        s29.main(["--models", f"a={ckpts['a']},b={ckpts['b']}", "--correct-csvs", f"a={path},b={other}"])
    with pytest.raises(SystemExit):
        s29.main(["--models", f"a={ckpts['a']}", "--correct-csvs", f"a={path}"])


# ------------------------------------------------------------------ DeepLIFT (src/xai/deeplift.py, 22 --deeplift)

def _arcface_model(emb_fn, n_classes=3, size=16):
    from src.models.recognition_model import ArcFace
    img, lab = tf.keras.Input((size, size, 3), name="image"), tf.keras.Input((n_classes,), name="label")
    out = ArcFace(n_classes=n_classes, s=64.0, m=0.5, name="arcface")([emb_fn(img), lab])
    return tf.keras.Model([img, lab], out)


def test_deeplift_matches_the_closed_form_of_a_one_layer_relu_network():
    from src.xai.deeplift import deeplift
    tf.keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    x, x0 = rng.uniform(0, 1, (2, 2, 16, 16, 3)).astype(np.float32)
    hidden, readout = tf.keras.layers.Dense(5, activation="relu"), tf.keras.layers.Dense(4)
    model = _arcface_model(lambda i: readout(hidden(tf.keras.layers.Flatten()(i))))
    w = rng.normal(size=4).astype(np.float32)
    res = deeplift(model, x, x0, direction=w)
    (W1, b1), (W2, _) = hidden.get_weights(), readout.get_weights()
    X, X0 = x.reshape(2, -1), x0.reshape(2, -1)
    z, z0 = X @ W1 + b1, X0 @ W1 + b1
    mult = (np.maximum(z, 0) - np.maximum(z0, 0)) / (z - z0)              # the Rescale rule, by hand
    want = ((X - X0) * ((mult * (W2 @ w)) @ W1.T)).reshape(2, 16, 16, 3).sum(-1)
    np.testing.assert_allclose(res["maps"], want, atol=1e-6)


def test_deeplift_sums_to_delta_on_relu_networks_through_the_arcface_head():
    """Conv, batch norm, ReLU, residual add, GAP, Dense(ReLU), then the ArcFace margin: summation-to-delta."""
    from src.xai.deeplift import deeplift, deeplift_model

    def net(i):
        h = tf.keras.layers.Activation("relu")(tf.keras.layers.BatchNormalization()(
            tf.keras.layers.Conv2D(6, 3, padding="same")(i), training=False))
        h = tf.keras.layers.Add()([h, tf.keras.layers.Activation("relu")(tf.keras.layers.Conv2D(6, 3, padding="same")(h))])
        return tf.keras.layers.Dense(4)(tf.keras.layers.Dense(8, activation="relu")(
            tf.keras.layers.GlobalAveragePooling2D()(h)))
    tf.keras.utils.set_random_seed(1)
    model = _arcface_model(net)
    rng = np.random.default_rng(1)
    x, x0 = rng.uniform(0, 1, (2, 5, 16, 16, 3)).astype(np.float32)
    from src.models.arcface_inference import predict_logits
    y = predict_logits(model, x).argmax(1)
    res = deeplift(model, x, x0, y)
    logits = predict_logits(model, x)
    others = logits.copy()
    others[np.arange(5), y] = -np.inf
    np.testing.assert_allclose(res["score"], logits[np.arange(5), y] - others.max(1), atol=1e-3)   # the ASA margin
    np.testing.assert_allclose(res["gap"], 0.0, atol=1e-3 * np.abs(res["delta"]).max())
    report = deeplift_model(model)[3]
    assert report["rescale"] == 3 and report["gradient"] == []


def test_deeplift_on_the_vits_reports_its_gap(models, x):
    from src.xai.deeplift import deeplift, deeplift_model
    from src.models.arcface_inference import predict_logits
    for arch, model in models.items():
        y = predict_logits(model, x).argmax(1)
        res = deeplift(model, x, np.full_like(x, 0.5), y)
        assert res["maps"].shape == (len(x), 256, 256) and np.isfinite(res["maps"]).all()
        np.testing.assert_allclose(res["total"] - res["delta"], res["gap"], atol=1e-6)
        report = deeplift_model(model)[3]
        assert report["transformer_blocks"] == 2 and "vit_norm" in report["gradient"]   # LayerNorm: no rule


@pytest.mark.parametrize("arch", vit.VIT_ARCHS)
def test_22_deeplift_columns_and_23_faithfulness(script, analyse, inputs, tmp_path, arch):  # noqa: F811
    ckpt = tmp_path / f"{arch}.keras"
    _perturbed(arch, n_classes=int(inputs["frame"].true_idx.max()) + 1).save(ckpt)
    out = tmp_path / "out"
    args = common(inputs, out)
    args[1] = str(ckpt)
    script.main(args + ["--max-images", "2", "--levels", "2", "--attacks", "pgd", "--defences", "jpeg", "--steps", "2",
                        "--baselines", "blur,mean", "--cams", "layercam", "--deeplift", "--tag", arch])
    rows = pd.read_csv(out / f"rows_asa_{arch}.csv")
    summary = json.loads((out / f"summary_asa_{arch}.json").read_text())
    groups = ["iris", "sclera", "lid", "brow", "skin"]
    cls = rows[rows.target.isin(["true", "pred"])]
    assert cls[[f"mass_deeplift_{g}" for g in groups] + ["dl_delta", "dl_gap", "del_auc_deeplift"]].notna().all().all()
    np.testing.assert_allclose(cls.dl_total - cls.dl_delta, cls.dl_gap, atol=1e-4)
    # parts + rest = total, after undoing the orientation
    sign = np.where(cls.v_full < cls.v_empty, -1.0, 1.0)
    parts = cls[[f"mass_deeplift_{g}" for g in groups]].sum(axis=1) * sign
    np.testing.assert_allclose(parts + cls.dl_rest, cls.dl_total, rtol=1e-4, atol=1e-3)
    assert summary["deeplift"]["reference"].startswith("ASA's empty-coalition")
    checks = analyse.check_rows(rows, summary)
    assert checks
    analyse.main(["--rows", str(out / f"rows_asa_{arch}.csv"), "--n-boot", "20", "--out-dir", str(tmp_path / "an")])
    faith = pd.read_csv(tmp_path / "an" / "faithfulness.csv")
    assert "deeplift" in set(faith.source) and faith[faith.source == "deeplift"].dl_rel_gap_median.notna().any()


def test_deeplift_is_exact_through_max_pooling():
    """Captum's max-pool rule: conv / ReLU / max-pool stacks sum to the delta (the plain gradient does not)."""
    from src.xai.deeplift import deeplift, deeplift_model

    def net(i):
        h = i
        for c in (6, 8):
            h = tf.keras.layers.Activation("relu")(tf.keras.layers.Conv2D(c, 3, padding="same")(h))
            h = tf.keras.layers.MaxPooling2D(3, 2, padding="same")(h)
        return tf.keras.layers.Dense(4)(tf.keras.layers.GlobalAveragePooling2D()(h))
    tf.keras.utils.set_random_seed(3)
    model = _arcface_model(net, size=32)
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 1, (4, 32, 32, 3)).astype(np.float32)
    x0 = np.repeat(np.repeat(x[:, ::8, ::8], 8, 1), 8, 2)
    res = deeplift(model, x, x0, [0, 1, 2, 0])
    np.testing.assert_allclose(res["gap"], 0.0, atol=1e-3 * np.abs(res["delta"]).max())
    assert deeplift_model(model)[3]["maxpool"] == 2


def test_deeplift_is_exact_on_the_attention_head():
    """The attention pool and the ArcFace head form one block: the attn model sums to the delta."""
    from src.xai.deeplift import deeplift, deeplift_model
    from src.models.arcface_inference import predict_logits
    from test_anatomy_model import tiny_cfg
    tf.keras.utils.set_random_seed(4)
    model = am.build_anatomy_model(tiny_cfg(), "attn")
    x = make_images(3)
    res = deeplift(model, x, np.full_like(x, 0.5), predict_logits(model, x).argmax(1))
    report = deeplift_model(model)[3]
    assert report["head_block"].startswith("attention pool") and "attention_pool" not in report["gradient"]
    np.testing.assert_allclose(res["gap"], 0.0, atol=1e-3 * max(np.abs(res["delta"]).max(), 1.0))


# ---------------------------------------------------------------------------
# Shapley Flow (src/xai/shapley_flow.py)
# ---------------------------------------------------------------------------

def _two_layer_game(seed=0, n_parts=3, n_middle=3):
    """A small nonlinear parts -> middle -> output graph, as functions and as the generic graph."""
    rng = np.random.default_rng(seed)
    w, v = rng.normal(size=(n_middle, n_parts)), rng.normal(size=n_middle)

    def mid(r, on):
        return float(np.tanh(w[r] @ on + 0.3 * on[0] * on[1]))

    def out(m):
        return float(v @ m + 0.5 * m[0] * m[-1])

    parts, mids = [f"p{i}" for i in range(n_parts)], [f"m{r}" for r in range(n_middle)]
    parents = {**{p: [] for p in parts}, **{m: parts for m in mids}, "y": mids}
    functions = {m: (lambda r: lambda vis: mid(r, np.array([vis[p] for p in parts])))(r) for r, m in enumerate(mids)}
    functions["y"] = lambda vis: out(np.array([vis[m] for m in mids]))

    def state_value(state):                    # state: the coalition (bitmask) each middle node sees
        return out(np.array([mid(r, np.array([(s >> p) & 1 for p in range(n_parts)], float))
                             for r, s in enumerate(state)]))
    return parts, mids, parents, functions, state_value


def test_shapley_flow_exact_matches_the_authors_sampling_algorithm():
    from src.xai.shapley_flow import exact_flow, flow_states, monte_carlo_flow
    parts, mids, parents, functions, state_value = _two_layer_game()
    mc = monte_carlo_flow(parents, functions, {p: 0.0 for p in parts}, {p: 1.0 for p in parts}, "y", 30000, seed=1)
    states, plan = flow_states(np.ones(3, bool), 3)
    exact = exact_flow([state_value(s) for s in states], plan, 3, 3)
    sampled = np.array([[mc[(p, m)] for m in mids] for p in parts])
    np.testing.assert_allclose(exact, sampled, atol=0.01)
    np.testing.assert_allclose(exact.sum(axis=0), [mc[(m, "y")] for m in mids], atol=0.01)   # the second boundary


def test_shapley_flow_axioms():
    from src.xai.shapley import exact_shapley
    from src.xai.shapley_flow import exact_flow, flow_states, uniform_values
    _, _, _, _, state_value = _two_layer_game(seed=3, n_parts=4, n_middle=3)
    present = np.array([True, False, True, True])                 # part 1 is absent: no edges, no credit
    states, plan = flow_states(present, 3)
    values = np.array([state_value(s) for s in states])
    credit = exact_flow(values, plan, 4, 3)
    v = uniform_values(states, values, 4)
    np.testing.assert_allclose(credit.sum(axis=1)[present], exact_shapley(v[[0, 1, 4, 5, 8, 9, 12, 13]]), atol=1e-12)
    assert np.all(credit[1] == 0)
    np.testing.assert_allclose(credit.sum(), v[13] - v[0], atol=1e-12)                   # efficiency on both cuts
    assert len(states) <= 3 * 4 * 8 + 8


def test_shapley_flow_reduces_to_shapley_values_when_each_region_sees_one_part():
    from src.xai.shapley import exact_shapley
    from src.xai.shapley_flow import exact_flow, flow_states, uniform_values
    a = np.array([1.0, -2.0, 0.5])

    def value(state):                                              # middle node r reads only part r
        on = np.array([(s >> r) & 1 for r, s in enumerate(state)], float)
        return float(a @ on + on[0] * on[2])
    states, plan = flow_states(np.ones(3, bool), 3)
    values = np.array([value(s) for s in states])
    credit = exact_flow(values, plan, 3, 3)
    np.testing.assert_allclose(credit, np.diag(exact_shapley(uniform_values(states, values, 3))), atol=1e-12)


def test_cell_owners_and_middle_nodes():
    from src.xai.shapley_flow import cell_owners, middle_nodes
    masks = np.zeros((3, 4, 4), bool)
    masks[0, :2] = True                                            # top half: part 0
    masks[2, 2:, :2] = True                                        # bottom left: part 2; bottom right: no group
    owners = cell_owners(masks, (2, 2))
    assert owners.tolist() == [0, 0, 2, -1]
    nodes, cell_node = middle_nodes(owners, ["a", "b", "c"], has_cls=True)
    assert nodes == ["a", "c", "rest", "cls"] and cell_node.tolist() == [0, 0, 1, 2]


@pytest.mark.parametrize("which", ["vit_cls", "vit_attn", "cnn"])
def test_shapley_flow_on_a_model_sums_to_asa(which):
    """Each part's credits equal its ASA value computed on the full model: the head on cached features
    is the model."""
    from src.xai.shapley import coalition_outputs, exact_shapley, group_masks, score_values
    from src.xai.shapley_flow import flow_model, shapley_flow
    from test_anatomy_model import tiny_cfg
    if which == "cnn":
        tf.keras.utils.set_random_seed(6)
        model = am.build_anatomy_model(tiny_cfg(), "attn")
    else:
        model = _perturbed(which)
    x = make_images(1, seed=4)[0]
    labels = np.zeros((256, 256), np.uint8)
    labels[64:128] = 1
    labels[128:160, :100] = 2
    labels[160:200] = 3
    names = ["iris", "sclera", "lid", "brow", "skin"]
    class_names = ["skin", "iris", "sclera", "lid", "caruncle", "brow"]
    groups = [("iris", ["iris"]), ("sclera", ["sclera", "caruncle"]), ("lid", ["lid"]), ("brow", ["brow"]),
              ("skin", ["skin"])]
    masks = group_masks(labels, class_names, groups)
    outputs, present, _ = coalition_outputs(model, x, masks, ["blur"])
    target = int(outputs["blur"][-1].argmax())
    phi = exact_shapley(score_values(outputs["blur"], "margin", target=target))
    res = shapley_flow(model, x, masks, names, {"true": target}, "blur")
    credit = res["credit"]["true"]
    np.testing.assert_allclose(credit.sum(axis=1), phi, atol=1e-3 * max(1.0, np.abs(phi).sum()))
    assert np.all(credit[~present] == 0)
    assert ("cls" in res["nodes"]) == (which != "cnn") and flow_model(model).has_cls == (which != "cnn")
    assert res["n_images"] == 2 ** int(present.sum())


@pytest.mark.parametrize("arch", vit.VIT_ARCHS)
def test_22_flow_columns_and_23_flow_shift(script, analyse, inputs, tmp_path, arch):  # noqa: F811
    ckpt = tmp_path / f"{arch}.keras"
    _perturbed(arch, n_classes=int(inputs["frame"].true_idx.max()) + 1).save(ckpt)
    out = tmp_path / "out"
    args = common(inputs, out)
    args[1] = str(ckpt)
    script.main(args + ["--max-images", "2", "--levels", "2", "--attacks", "pgd", "--defences", "jpeg", "--steps", "2",
                        "--baselines", "blur,mean", "--cams", "layercam", "--flow", "--tag", arch])
    rows = pd.read_csv(out / f"rows_asa_{arch}.csv")
    summary = json.loads((out / f"summary_asa_{arch}.json").read_text())
    groups = ["iris", "sclera", "lid", "brow", "skin"]
    cls = rows[rows.target.isin(["true", "pred"])]
    has = cls[cls.baseline == "blur"]
    assert has.flow_phi_gap.notna().all() and cls[cls.baseline == "mean"].flow_phi_gap.isna().all()
    assert has.filter(like="__cls").notna().any().any()                     # the class token node
    assert rows[~rows.target.isin(["true", "pred"])].flow_phi_gap.isna().all()
    totals = np.stack([has.filter(like=f"flow_{g}__").sum(axis=1) for g in groups], axis=1)
    np.testing.assert_allclose(totals, has[[f"phi_{g}" for g in groups]], atol=1e-2)
    assert summary["shapley_flow"]["baselines"] == ["blur"]
    checks = analyse.check_rows(rows, summary)
    assert any("Shapley Flow" in c for c in checks)
    analyse.main(["--rows", str(out / f"rows_asa_{arch}.csv"), "--n-boot", "20", "--out-dir", str(tmp_path / "an")])
    flow = pd.read_csv(tmp_path / "an" / "flow_shift.csv")
    assert {"through_cls", "local_iris"} <= set(flow.measure)
    assert "Shapley Flow" in (tmp_path / "an" / "report_asa.md").read_text()


def _load(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"s_{name}", os.path.join(REPO, "scripts", f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_30_explanation_warning_on_22_rows(script, inputs, tmp_path):  # noqa: F811
    """30 scores 22's rows (flow + DeepLIFT on a tiny ViT) and writes AUROCs for every score it can compute."""
    ckpt = tmp_path / "vit_cls.keras"
    _perturbed("vit_cls", n_classes=int(inputs["frame"].true_idx.max()) + 1).save(ckpt)
    out = tmp_path / "out"
    args = common(inputs, out)
    args[1] = str(ckpt)
    script.main(args + ["--max-images", "3", "--levels", "1,2", "--attacks", "pgd", "--defences", "jpeg",
                        "--steps", "2", "--baselines", "blur", "--cams", "layercam", "--flow", "--deeplift",
                        "--tag", "w"])
    warn = _load("30_explanation_warning")
    table = warn.main(["--rows", str(out / "rows_asa_w.csv"), "--names", "tiny", "--n-boot", "20",
                       "--out-dir", str(tmp_path / "warn"), "--tag", "t"])
    assert {"margin", "cls_route", "locality", "asa_vs_deeplift", "asa_vs_layercam"} <= set(table.score)
    assert any(s.startswith("margin+") for s in table.score)
    assert table.auroc.between(0, 1).all()
    assert (tmp_path / "warn" / "warning_t.md").read_text().startswith("# Can the explanation")


def test_30_auroc_and_out_of_fold_combination():
    warn = _load("30_explanation_warning")
    rng = np.random.default_rng(0)
    subjects = np.repeat(np.arange(20), 4)
    labels = np.tile([0, 0, 1, 1], 20).astype(float)
    margin = rng.normal(size=80) + 0.2 * labels
    extra = rng.normal(size=80) + 2.0 * labels          # an informative second score
    comb = warn.combined_score(np.column_stack([margin, extra]), labels, subjects)
    assert np.isfinite(comb).all()
    assert warn.auroc(comb[labels == 0], comb[labels == 1]) > warn.auroc(margin[labels == 0], margin[labels == 1])
    est, lo, hi = warn.auroc_ci(margin[labels == 0], margin[labels == 1], subjects[labels == 0],
                                subjects[labels == 1], 200)
    assert lo <= est <= hi
