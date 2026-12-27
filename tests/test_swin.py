"""Phase 2 third pair (src/models/swin.py, scripts/28 robust_swin / clean_swin, 03 --arch swin_gap): the port matches
timm's Swin exactly, the model keeps the pipeline's contract (256 x 256 in, 7 x 7 feature grid), and ASA, DeepLIFT,
Shapley Flow, the attacks and AutoAttack run on it. CPU, tiny preset (swin_tiny_test: embed 32, 2 blocks per stage)."""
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
from src.models import swin as sw
from src.models.arcface_inference import find_feature_layer, load_checkpoint, predict_logits
from test_anatomy_model import _train, split_tree, train_script  # noqa: F401  (fixtures)
from test_anatomical_shapley import analyse, common, inputs, script  # noqa: F401  (fixtures)

N_CLASSES = 3
HAVE_TORCH = all(__import__("importlib").util.find_spec(m) is not None for m in ("torch", "timm"))


def sw_cfg(preset="swin_tiny_test", freeze_stages=3, **training):
    with open(os.path.join(REPO, "configs", "swin_robust.yml")) as f:
        cfg = yaml.safe_load(f)
    cfg["model"].update({"dense_units": 16, "n_classes": N_CLASSES})
    cfg["swin"].update({"preset": preset, "freeze_stages": freeze_stages})
    cfg["training"].update({"learning_rate": 1e-3, **training})
    return cfg


def _perturbed(seed=5, n_classes=N_CLASSES):
    """A tiny Swin with its weights moved off their initial values (non-degenerate attacks and Shapley values)."""
    tf.keras.utils.set_random_seed(seed)
    cfg = sw_cfg()
    cfg["model"]["n_classes"] = n_classes
    model = am.build_anatomy_model(cfg, "swin_gap")
    rng = np.random.default_rng(seed)
    model.set_weights([w + rng.normal(0, 0.1, w.shape).astype(np.float32) for w in model.get_weights()])
    return model


@pytest.fixture(scope="module")
def tiny_weights(tmp_path_factory):
    """Random timm reference of swin_tiny_test exported by script 28 (export step, torch process)."""
    if not HAVE_TORCH:
        pytest.skip("torch / timm not installed")
    out = tmp_path_factory.mktemp("sww")
    subprocess.run([sys.executable, os.path.join(REPO, "scripts", "28_convert_vit_weights.py"), "--source",
                    "random:swin_tiny_test", "--name", "tiny", "--step", "export", "--out-dir", str(out)],
                   check=True, capture_output=True)
    return out


def test_geometry_helpers_match_timm_rules():
    idx = sw.relative_position_index(7)
    assert idx.shape == (49, 49) and idx.min() == 0 and idx.max() == 13 * 13 - 1
    assert idx[0, 0] == idx[48, 48] == 6 * 13 + 6                    # zero offset: the table's centre
    mask = sw.shift_mask(14, 14, 7, 3)
    assert mask.shape == (4, 49, 49) and set(np.unique(mask)) == {0.0, -100.0}
    assert not mask[0].any()                                          # the top-left window is one region
    assert sw._stage_shift(56, 7) == 3 and sw._stage_shift(7, 7) == 0  # no shift in a one-window stage


def test_model_keeps_the_contract_and_reloads(tmp_path):
    tf.keras.utils.set_random_seed(0)
    model = am.build_anatomy_model(sw_cfg(), "swin_gap")
    assert am.model_arch(model) == "swin_gap" and sw.is_swin(model)
    assert find_feature_layer(model) == sw.FEATURE_LAYER and am.feature_grid(model) == (7, 7)
    assert tuple(model.get_layer(sw.FEATURE_LAYER).output.shape[1:]) == (7, 7, 256)
    assert tuple(model.inputs[0].shape[1:]) == (256, 256, 3)
    x = make_images(2)
    logits = predict_logits(model, x)
    assert logits.shape == (2, N_CLASSES) and np.isfinite(logits).all()
    model.save(tmp_path / "swin.keras")
    again = load_checkpoint(str(tmp_path / "swin.keras"))
    np.testing.assert_allclose(predict_logits(again, x), logits, atol=1e-5)
    assert am.model_arch(again) == "swin_gap"


def test_freezing_follows_freeze_stages():
    model = am.build_anatomy_model(sw_cfg(freeze_stages=3), "swin_gap")
    assert not model.get_layer("swin_patch_embed").trainable and not model.get_layer("swin_stage3_1").trainable
    assert not model.get_layer("swin_stage3_merge").trainable
    assert model.get_layer("swin_stage4_merge").trainable and model.get_layer("swin_stage4_0").trainable
    assert model.get_layer(sw.FEATURE_LAYER).trainable and model.get_layer("head_dense").trainable
    model = am.build_anatomy_model(sw_cfg(freeze_stages=0), "swin_gap")
    assert model.get_layer("swin_patch_embed").trainable and model.get_layer("swin_stage1_0").trainable


def test_real_preset_needs_weights():
    with pytest.raises(ValueError, match="no Swin weights"):
        am.build_anatomy_model(sw_cfg(preset="swin_b"), "swin_gap")


def test_swin_configs_are_the_anatomy_recipe_plus_the_swin_section():
    def load(name):
        with open(os.path.join(REPO, "configs", name)) as f:
            return yaml.safe_load(f)
    vit_cfg, robust, clean = load("vit_robust.yml"), load("swin_robust.yml"), load("swin_clean.yml")
    for cfg in (robust, clean):
        assert {k: v for k, v in cfg.items() if k != "swin"} == {k: v for k, v in vit_cfg.items() if k != "vit"}
        assert cfg["swin"]["preset"] == "swin_b" and cfg["swin"]["freeze_stages"] == 3


def test_swin_b_size():
    assert 86e6 < sw.swin_parameter_count("swin_b") < 88e6


@pytest.mark.skipif(not HAVE_TORCH, reason="torch / timm not installed")
def test_script_28_swin_parity_passes_and_records(tiny_weights):
    run = subprocess.run([sys.executable, os.path.join(REPO, "scripts", "28_convert_vit_weights.py"), "--source",
                          "random:swin_tiny_test", "--name", "tiny", "--step", "parity", "--out-dir", str(tiny_weights)],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    meta = json.loads((tiny_weights / "swin_tiny.json").read_text())
    assert meta["parity"]["passed"] and meta["parity"]["top1_agreement"] == 1.0
    assert meta["parity"]["max_abs_diff"] < 1e-4                      # exact port (float32 rounding only)
    assert meta["sha256"] == hashlib.sha256((tiny_weights / "swin_tiny.npz").read_bytes()).hexdigest()
    assert meta["parity"]["backbone_256"]["grid_shape"] == [2, 7, 7, 256]


def test_loader_is_strict(tiny_weights):
    with np.load(tiny_weights / "swin_tiny.npz") as z:
        state = {k: z[k] for k in z.files}
    model = am.build_anatomy_model(sw_cfg(), "swin_gap")
    report = sw.load_swin_weights(model, state)
    assert report["keys_ignored"] == []
    with pytest.raises(ValueError, match="not used"):
        sw.load_swin_weights(model, {**state, "layers.9.blocks.0.norm1.weight": np.zeros(1)})
    bad = dict(state)
    key = "layers.0.blocks.0.attn.relative_position_bias_table"
    bad[key] = bad[key][:10]
    with pytest.raises(ValueError, match="bias table"):
        sw.load_swin_weights(model, bad)


def test_03_trains_swin_gap_and_records_the_weights(split_tree, tmp_path, monkeypatch, tiny_weights):  # noqa: F811
    tree, _, _ = split_tree
    cfg_path = tmp_path / "sw_tiny.yml"
    cfg_path.write_text(yaml.safe_dump(sw_cfg(epochs=2), sort_keys=False))
    weights = tiny_weights / "swin_tiny.npz"
    out = tmp_path / "models"
    run = _train(monkeypatch, tree, out, "--cfg", cfg_path, "--arch", "swin_gap", "--backbone-weights", weights)
    assert run["arch"] == "swin_gap" and run["epochs_run"] == 2
    assert run["cfg"]["swin"]["weights_sha256"] == hashlib.sha256(weights.read_bytes()).hexdigest()
    model = load_checkpoint(str(out / "Xception_ArcFace_t.keras"))
    assert am.model_arch(model) == "swin_gap"
    with np.load(weights) as z:                          # a frozen stage kept the pretrained weights
        np.testing.assert_array_equal(model.get_layer("swin_stage2_1").fc1.get_weights()[0],
                                      z["layers.1.blocks.1.mlp.fc1.weight"].T)


def test_deeplift_runs_on_the_swin_and_reports_its_gap():
    """GELU under the Rescale rule inside every block; LayerNorm and softmax keep their gradient (approximate)."""
    from src.xai.deeplift import deeplift, deeplift_model
    model = _perturbed()
    x = make_images(2, seed=2)
    res = deeplift(model, x, np.full_like(x, 0.5), predict_logits(model, x).argmax(1))
    assert np.isfinite(res["gap"]).all() and np.isfinite(res["delta"]).all()
    report = deeplift_model(model)[3]
    assert report["transformer_blocks"] == 8                          # every SwinBlock wrapped


def test_cell_owners_on_a_grid_that_does_not_divide_the_image():
    from src.xai.shapley_flow import cell_owners
    masks = np.zeros((2, 256, 256), bool)
    masks[0, :37, :37] = True                                         # exactly the first cell of a 7 x 7 grid
    masks[1, 219:, 219:] = True                                       # exactly the last cell
    owners = cell_owners(masks, (7, 7))
    assert owners.shape == (49,) and owners[0] == 0 and owners[48] == 1 and (owners[1:48] == -1).all()
    even = np.zeros((1, 256, 256), bool)
    even[0, :32, :32] = True                                          # divisible grids: unchanged behaviour
    assert cell_owners(even, (8, 8))[0] == 0 and (cell_owners(even, (8, 8))[1:] == -1).all()


def test_shapley_flow_on_the_swin_sums_to_asa():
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


def test_22_asa_flow_deeplift_and_23_run_on_the_swin(script, analyse, inputs, tmp_path):  # noqa: F811
    ckpt = tmp_path / "swin.keras"
    _perturbed(n_classes=int(inputs["frame"].true_idx.max()) + 1).save(ckpt)
    out = tmp_path / "out"
    args = common(inputs, out)
    args[1] = str(ckpt)
    script.main(args + ["--max-images", "2", "--levels", "2", "--attacks", "fgsm,pgd,bpda_pgd", "--defences", "jpeg",
                        "--steps", "2", "--baselines", "blur", "--cams", "layercam", "--flow", "--deeplift",
                        "--tag", "sw"])
    rows = pd.read_csv(out / "rows_asa_sw.csv")
    summary = json.loads((out / "summary_asa_sw.json").read_text())
    assert summary["anatomy"]["arch"] == "swin_gap" and summary["cam_layer"] == sw.FEATURE_LAYER
    assert rows.dl_rel_gap.notna().any()
    checks = analyse.check_rows(rows, summary)
    assert any("Shapley Flow" in c for c in checks)


from test_masking import SMALL, _write_images, masking_script  # noqa: E402,F401  (masking_script is a fixture)


def _saved(tmp_path, n):
    net = _perturbed()
    clean = (np.round(make_images(N_CLASSES, seed=1) * 255.0) / 255.0).astype(np.float32)
    truth = predict_logits(net, clean).argmax(1)
    ckpt = tmp_path / "swin.keras"
    net.save(ckpt)
    return ckpt, _write_images(tmp_path, clean[:n], truth[:n])


def test_24_gradient_masking_runs_on_the_swin(masking_script, tmp_path):  # noqa: F811
    ckpt, correct = _saved(tmp_path, 3)
    out = tmp_path / "out"
    masking_script.main(["--ckpt", str(ckpt), "--correct-csv", str(correct), "--out-dir", str(out),
                         "--max-images", "3", "--per-class", "3", "--tag", "sw"] + SMALL)
    rows = pd.read_csv(out / "rows_masking_sw.csv")
    summary = json.loads((out / "summary_masking_sw.json").read_text())
    attacked = rows[rows.test != "gradient"]
    assert (attacked.pert_linf_levels <= attacked.budget_levels).all()
    assert summary["arch"] == "swin_gap" and not summary["has_attention"]


def test_autoattack_runs_on_the_swin(tmp_path):
    from src.attacks import autoattack as aa
    net = _perturbed(n_classes=5)
    x = make_images(3, seed=3)
    y = predict_logits(net, x).argmax(1)
    adv, success, _ = aa.apgd(net, x, y, 8 / 255, n_iter=5, loss="dlr", seed=0)
    assert np.abs(adv - x).max() <= 8 / 255 + 1e-6
    assert np.array_equal(predict_logits(net, adv).argmax(1) != y, success)


def test_29_transfer_runs_between_a_swin_and_another_model(tmp_path):
    """29 with a Swin among the models (the Swin saved twice: transfer = white-box, as in test_vit)."""
    from test_vit import _script29
    net = _perturbed()
    clean = (np.round(make_images(N_CLASSES, seed=1) * 255.0) / 255.0).astype(np.float32)
    truth = predict_logits(net, clean).argmax(1)
    ckpts = {"rswin": tmp_path / "a.keras", "cswin": tmp_path / "b.keras"}
    for p in ckpts.values():
        net.save(p)
    path = _write_images(tmp_path, clean, truth)
    out = tmp_path / "transfer"
    _script29().main(["--models", ",".join(f"{a}={p}" for a, p in ckpts.items()),
                      "--correct-csvs", ",".join(f"{a}={path}" for a in ckpts), "--per-class", "5",
                      "--epsilons", "0.0313725", "--steps", "2", "--batch-size", "2", "--out-dir", str(out),
                      "--tag", "sw"])
    rows = pd.read_csv(out / "rows_transfer_sw.csv")
    assert (rows.pert_linf_levels <= rows.budget_levels + 1e-3).all()
    wide = rows.pivot_table(index=["image_id", "source", "attack", "budget_levels", "defence"], columns="target",
                            values="success")
    assert (wide["rswin"] == wide["cswin"]).all()


def test_34_part_attacks_run_on_the_swin(inputs, tmp_path):  # noqa: F811
    from test_part_attacks import p34
    ckpt = tmp_path / "swin.keras"
    _perturbed(n_classes=int(inputs["frame"].true_idx.max()) + 1).save(ckpt)
    s = p34.main(["--ckpt", str(ckpt), "--masks", str(inputs["masks"]), "--correct-csv", str(inputs["csv"]),
                  "--max-images", "2", "--levels", "8", "--steps", "2", "--parts", "iris,skin", "--batch-size", "2",
                  "--n-boot", "20", "--out-dir", str(tmp_path), "--tag", "sw"])
    rows = pd.read_csv(tmp_path / "rows_parts_sw.csv")
    att = rows[rows.region != "clean"]
    assert set(att.region) == {"part", "control", "whole"}
    assert (att.changed_share <= att.area + 1e-9).all() and rows.phi_iris.notna().all()
    assert {"success", "part_minus_control"} <= set(s if isinstance(s, dict) else
                                                     json.loads((tmp_path / "summary_parts_sw.json").read_text()))
