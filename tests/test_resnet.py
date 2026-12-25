"""Phase 2 robust CNN (src/models/resnet.py, scripts/28 robust_r50 / clean_r50, 03 --arch rn_gap): the port matches
torchvision exactly, the model keeps the pipeline's contract, and ASA, DeepLIFT and Shapley Flow run on it. CPU,
tiny preset (resnet_tiny_test: one bottleneck per stage)."""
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
from src.models import resnet as rn
from src.models.arcface_inference import find_feature_layer, load_checkpoint, predict_logits
from test_anatomy_model import _train, split_tree, train_script  # noqa: F401  (fixtures)
from test_anatomical_shapley import analyse, common, inputs, script  # noqa: F401  (fixtures)

N_CLASSES = 3
HAVE_TORCH = all(__import__("importlib").util.find_spec(m) is not None for m in ("torch", "torchvision"))


def rn_cfg(preset="resnet_tiny_test", freeze_stages=3, **training):
    with open(os.path.join(REPO, "configs", "rn_robust.yml")) as f:
        cfg = yaml.safe_load(f)
    cfg["model"].update({"dense_units": 16, "n_classes": N_CLASSES})
    cfg["resnet"].update({"preset": preset, "freeze_stages": freeze_stages})
    cfg["training"].update({"learning_rate": 1e-3, **training})
    return cfg


def _perturbed(seed=5, n_classes=N_CLASSES):
    """A tiny ResNet with its weights moved off their initial values (non-degenerate attacks and Shapley values).
    BatchNorm variances stay positive."""
    tf.keras.utils.set_random_seed(seed)
    cfg = rn_cfg()
    cfg["model"]["n_classes"] = n_classes
    model = am.build_anatomy_model(cfg, "rn_gap")
    rng = np.random.default_rng(seed)
    moved = []
    for v, w in zip(model.weights, model.get_weights()):
        if "moving_variance" in v.name:
            moved.append(np.abs(w + rng.normal(0, 0.1, w.shape)).astype(np.float32) + 0.5)
        else:
            moved.append(w + rng.normal(0, 0.1, w.shape).astype(np.float32))
    model.set_weights(moved)
    return model


@pytest.fixture(scope="module")
def tiny_weights(tmp_path_factory):
    """Random torchvision reference of resnet_tiny_test exported by script 28 (export step, torch process)."""
    if not HAVE_TORCH:
        pytest.skip("torch / torchvision not installed")
    out = tmp_path_factory.mktemp("rnw")
    subprocess.run([sys.executable, os.path.join(REPO, "scripts", "28_convert_vit_weights.py"), "--source",
                    "random:resnet_tiny_test", "--name", "tiny", "--step", "export", "--out-dir", str(out)],
                   check=True, capture_output=True)
    return out


def test_model_keeps_the_contract_and_reloads(tmp_path):
    tf.keras.utils.set_random_seed(0)
    model = am.build_anatomy_model(rn_cfg(), "rn_gap")
    assert am.model_arch(model) == "rn_gap" and rn.is_resnet(model)
    assert find_feature_layer(model) == rn.FEATURE_LAYER
    assert tuple(model.get_layer(rn.FEATURE_LAYER).output.shape[1:]) == (8, 8, 2048)
    x = make_images(2)
    logits = predict_logits(model, x)
    assert logits.shape == (2, N_CLASSES) and np.isfinite(logits).all()
    model.save(tmp_path / "rn.keras")
    again = load_checkpoint(str(tmp_path / "rn.keras"))
    np.testing.assert_allclose(predict_logits(again, x), logits, atol=1e-5)
    assert am.model_arch(again) == "rn_gap"


def test_freezing_follows_freeze_stages():
    model = am.build_anatomy_model(rn_cfg(freeze_stages=3), "rn_gap")
    assert not model.get_layer("rn_conv1").trainable and not model.get_layer("rn_layer3_0_conv2").trainable
    assert model.get_layer("rn_layer4_0_conv2").trainable and model.get_layer("head_dense").trainable
    model = am.build_anatomy_model(rn_cfg(freeze_stages=0), "rn_gap")
    assert model.get_layer("rn_conv1").trainable and model.get_layer("rn_layer1_0_bn1").trainable


def test_real_preset_needs_weights():
    with pytest.raises(ValueError, match="no ResNet weights"):
        am.build_anatomy_model(rn_cfg(preset="resnet50"), "rn_gap")


def test_rn_configs_are_the_anatomy_recipe_plus_the_resnet_section():
    def load(name):
        with open(os.path.join(REPO, "configs", name)) as f:
            return yaml.safe_load(f)
    vit_cfg, robust, clean = load("vit_robust.yml"), load("rn_robust.yml"), load("rn_clean.yml")
    for cfg in (robust, clean):
        assert {k: v for k, v in cfg.items() if k != "resnet"} == {k: v for k, v in vit_cfg.items() if k != "vit"}
        assert cfg["resnet"]["preset"] == "resnet50" and cfg["resnet"]["freeze_stages"] == 3


TORCH_BN_REFERENCE = """
import sys
import numpy as np
import torch
sys.path.insert(0, sys.argv[2])
from src.models.vit_convert import torch_reference
tm = torch_reference("resnet_tiny_test")
for m in tm.modules():
    if isinstance(m, torch.nn.BatchNorm2d):          # non-trivial statistics: BN must be ported, not just shaped
        m.running_mean.uniform_(-0.2, 0.2)
        m.running_var.uniform_(0.5, 1.5)
        m.weight.data.uniform_(0.5, 1.5)
        m.bias.data.uniform_(-0.2, 0.2)
x = np.random.default_rng(0).uniform(0, 1, (3, 64, 64, 3)).astype(np.float32)
mean, std = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
with torch.no_grad():
    ref = tm(torch.from_numpy((x - mean) / std).permute(0, 3, 1, 2)).numpy()
state = {k: v.numpy() for k, v in tm.state_dict().items()}
np.savez(sys.argv[1], __x=x, __ref=ref, **state)
"""


@pytest.mark.skipif(not HAVE_TORCH, reason="torch / torchvision not installed")
def test_port_matches_torchvision_with_batchnorm_statistics(tmp_path):
    out = tmp_path / "ref.npz"
    subprocess.run([sys.executable, "-c", TORCH_BN_REFERENCE, str(out), REPO], check=True, capture_output=True)
    with np.load(out) as z:
        x, ref = z["__x"], z["__ref"]
        state = {k: z[k] for k in z.files if not k.startswith("__")}
    model = rn.build_resnet_classifier("resnet_tiny_test", 1000, 64)
    report = rn.load_resnet_weights(model, state)
    np.testing.assert_allclose(model(x, training=False).numpy(), ref, atol=1e-4)
    assert (ref.argmax(1) == model(x, training=False).numpy().argmax(1)).all()
    assert not [k for k in report.get("keys_ignored", []) if not k.endswith("num_batches_tracked")]


def test_script_28_resnet_parity_passes_and_records(tiny_weights):
    run = subprocess.run([sys.executable, os.path.join(REPO, "scripts", "28_convert_vit_weights.py"), "--source",
                          "random:resnet_tiny_test", "--name", "tiny", "--step", "parity", "--out-dir", str(tiny_weights)],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    meta = json.loads((tiny_weights / "rn_tiny.json").read_text())
    assert meta["parity"]["passed"] and meta["parity"]["top1_agreement"] == 1.0
    assert meta["sha256"] == hashlib.sha256((tiny_weights / "rn_tiny.npz").read_bytes()).hexdigest()
    assert meta["parity"]["backbone_256"]["grid_shape"] == [2, 8, 8, 2048]


def test_loader_is_strict(tiny_weights):
    with np.load(tiny_weights / "rn_tiny.npz") as z:
        state = {k: z[k] for k in z.files}
    model = am.build_anatomy_model(rn_cfg(), "rn_gap")
    with pytest.raises(ValueError, match="not used"):
        rn.load_resnet_weights(model, {**state, "layer9.0.conv1.weight": np.zeros(1)})
    bad = dict(state)
    bad["conv1.weight"] = bad["conv1.weight"][:, :, :3, :3]
    with pytest.raises(ValueError, match="shape"):
        rn.load_resnet_weights(model, bad)


def test_03_trains_rn_gap_and_records_the_weights(split_tree, tmp_path, monkeypatch, tiny_weights):  # noqa: F811
    tree, _, _ = split_tree
    cfg_path = tmp_path / "rn_tiny.yml"
    cfg_path.write_text(yaml.safe_dump(rn_cfg(epochs=2), sort_keys=False))
    weights = tiny_weights / "rn_tiny.npz"
    out = tmp_path / "models"
    run = _train(monkeypatch, tree, out, "--cfg", cfg_path, "--arch", "rn_gap", "--backbone-weights", weights)
    assert run["arch"] == "rn_gap" and run["epochs_run"] == 2
    assert run["cfg"]["resnet"]["weights_sha256"] == hashlib.sha256(weights.read_bytes()).hexdigest()
    model = load_checkpoint(str(out / "Xception_ArcFace_t.keras"))
    assert am.model_arch(model) == "rn_gap"
    with np.load(weights) as z:                          # a frozen stage kept the pretrained weights
        np.testing.assert_array_equal(model.get_layer("rn_layer2_0_conv2").get_weights()[0],
                                      np.transpose(z["layer2.0.conv2.weight"], (2, 3, 1, 0)))


def test_deeplift_is_exact_on_the_resnet():
    """ReLU, BatchNorm (linear at inference), max pooling (Captum's rule) and residual adds: summation holds."""
    from src.xai.deeplift import deeplift, deeplift_model
    model = _perturbed()
    x = make_images(3, seed=2)
    res = deeplift(model, x, np.full_like(x, 0.5), predict_logits(model, x).argmax(1))
    np.testing.assert_allclose(res["gap"], 0.0, atol=1e-3 * max(np.abs(res["delta"]).max(), 1.0))
    assert deeplift_model(model)[3]["maxpool"] == 1


def test_shapley_flow_on_the_resnet_sums_to_asa():
    from src.xai.shapley import coalition_outputs, exact_shapley, group_masks, score_values
    from src.xai.shapley_flow import shapley_flow
    model = _perturbed()
    x = make_images(1, seed=4)[0]
    labels = np.zeros((256, 256), np.uint8)
    labels[64:128] = 1
    labels[128:160, :100] = 2
    labels[160:200] = 3
    groups = [("iris", ["iris"]), ("sclera", ["sclera", "caruncle"]), ("lid", ["lid"]), ("brow", ["brow"]),
              ("skin", ["skin"])]
    masks = group_masks(labels, ["skin", "iris", "sclera", "lid", "caruncle", "brow"], groups)
    outputs, present, _ = coalition_outputs(model, x, masks, ["blur"])
    target = int(outputs["blur"][-1].argmax())
    phi = exact_shapley(score_values(outputs["blur"], "margin", target=target))
    res = shapley_flow(model, x, masks, [g for g, _ in groups], {"true": target}, "blur")
    np.testing.assert_allclose(res["credit"]["true"].sum(axis=1), phi, atol=1e-3 * max(1.0, np.abs(phi).sum()))
    assert "cls" not in res["nodes"]


def test_22_asa_flow_deeplift_and_23_run_on_the_resnet(script, analyse, inputs, tmp_path):  # noqa: F811
    ckpt = tmp_path / "rn.keras"
    _perturbed(n_classes=int(inputs["frame"].true_idx.max()) + 1).save(ckpt)
    out = tmp_path / "out"
    args = common(inputs, out)
    args[1] = str(ckpt)
    script.main(args + ["--max-images", "2", "--levels", "2", "--attacks", "fgsm,pgd,bpda_pgd", "--defences", "jpeg",
                        "--steps", "2", "--baselines", "blur", "--cams", "layercam", "--flow", "--deeplift",
                        "--tag", "rn"])
    rows = pd.read_csv(out / "rows_asa_rn.csv")
    summary = json.loads((out / "summary_asa_rn.json").read_text())
    assert summary["anatomy"]["arch"] == "rn_gap" and summary["cam_layer"] == rn.FEATURE_LAYER
    assert rows[rows.target == "true"].dl_rel_gap.abs().max() < 1e-2           # DeepLIFT exact here
    checks = analyse.check_rows(rows, summary)
    assert any("Shapley Flow" in c for c in checks)


from test_masking import SMALL, _write_images, masking_script  # noqa: E402,F401  (masking_script is a fixture)


def _saved(tmp_path, n):
    net = _perturbed()
    clean = (np.round(make_images(N_CLASSES, seed=1) * 255.0) / 255.0).astype(np.float32)
    truth = predict_logits(net, clean).argmax(1)
    ckpt = tmp_path / "rn.keras"
    net.save(ckpt)
    return ckpt, _write_images(tmp_path, clean[:n], truth[:n])


def test_24_gradient_masking_runs_on_the_resnet(masking_script, tmp_path):  # noqa: F811
    ckpt, correct = _saved(tmp_path, 3)
    out = tmp_path / "out"
    masking_script.main(["--ckpt", str(ckpt), "--correct-csv", str(correct), "--out-dir", str(out),
                         "--max-images", "3", "--per-class", "3", "--tag", "rn"] + SMALL)
    rows = pd.read_csv(out / "rows_masking_rn.csv")
    summary = json.loads((out / "summary_masking_rn.json").read_text())
    attacked = rows[rows.test != "gradient"]
    assert (attacked.pert_linf_levels <= attacked.budget_levels).all()
    assert summary["arch"] == "rn_gap" and not summary["has_attention"]
    assert rows[rows.test == "gradient"].grad_l2.notna().all()


def test_14_adaptive_attacks_run_on_the_resnet(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("adaptive_14", os.path.join(REPO, "scripts", "14_adaptive_attacks.py"))
    script14 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script14)
    ckpt, correct = _saved(tmp_path, 2)
    out = tmp_path / "out"
    script14.main(["--ckpt", str(ckpt), "--correct-csv", str(correct), "--out-dir", str(out), "--epsilons", "0.0078431",
                   "--batch-size", "2", "--max-images", "2", "--steps", "2", "--xai", "layercam", "--tag", "rn"])
    table = pd.read_csv(out / "rows_adaptive_rn.csv")
    assert len(table) and (table.pert_linf_levels <= 2).all()
