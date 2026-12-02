"""scripts/25_adversarial_finetune.py: the FGSM-random-start attack stays within the budget, the trainer's logits
are the margin-free logits every attack uses, one training step runs for a plain model and for attn_mask (mask
loss on the adversarial image), the saved checkpoint loads back as the same inference model, and the best epoch
is chosen by PGD accuracy and survives a resume."""
import importlib.util
import json
import os

import numpy as np
import pytest
import tensorflow as tf
import yaml

from conftest import N_CLASSES, REPO, build_tiny_model, make_images, train_head
from src.models.arcface_inference import load_checkpoint, predict_logits

spec = importlib.util.spec_from_file_location("s25", os.path.join(REPO, "scripts", "25_adversarial_finetune.py"))
s25 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s25)

EPS = 2 / 255


@pytest.fixture(scope="module")
def net():
    tf.keras.utils.set_random_seed(0)
    return train_head(build_tiny_model(), make_images(), np.arange(N_CLASSES))


def _y(n=N_CLASSES):
    return tf.one_hot(np.arange(n), N_CLASSES)


def test_margin_loss_is_best_other_minus_true():
    logits = tf.constant([[3.0, 1.0, 2.0], [0.0, 5.0, 4.0]])
    y = tf.one_hot([0, 2], 3)
    assert float(s25.margin_loss(logits, y)) == pytest.approx((2.0 - 3.0) + (5.0 - 4.0))


def test_logits_are_the_margin_free_logits(net):
    trainer = s25.AdvTrainer(net, EPS, 1.25 * EPS)
    x = make_images()
    np.testing.assert_allclose(trainer.logits(x).numpy(), predict_logits(net, x), rtol=1e-4, atol=1e-3)


def test_attack_stays_in_the_budget_and_the_image_range(net):
    trainer = s25.AdvTrainer(net, EPS, 1.25 * EPS)
    x = make_images()
    before = x.copy()
    tf.keras.utils.set_random_seed(1)
    adv = trainer.attack(tf.constant(x), _y()).numpy()
    np.testing.assert_array_equal(x, before)                          # input not modified
    assert np.abs(adv - x).max() <= EPS + 1e-6
    assert adv.min() >= 0.0 and adv.max() <= 1.0
    assert np.abs(adv - x).max() > 0.5 * EPS                          # it moved


def test_one_epoch_trains_the_inference_model_and_it_loads_back(net, tmp_path):
    model = tf.keras.models.clone_model(net)
    model.set_weights(net.get_weights())
    trainer = s25.AdvTrainer(model, EPS, 1.25 * EPS, clean_weight=0.5)
    trainer.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
    x, y = make_images(), _y().numpy()
    before = [w.copy() for w in model.get_weights()]
    hist = trainer.fit((x, y), y, validation_data=((x, y), y), epochs=1, batch_size=N_CLASSES, verbose=0)
    assert {"loss", "ce_adv", "ce_clean", "acc_adv", "val_accuracy"} <= set(hist.history)
    assert all(np.isfinite(v[0]) for v in hist.history.values())
    assert any(not np.array_equal(a, b) for a, b in zip(before, model.get_weights()))
    path = str(tmp_path / "Xception_ArcFace_t.keras")
    s25.save_inference_model(model, path)
    assert os.path.exists(path) and not os.path.exists(str(tmp_path / "Xception_ArcFace_t.partial.keras"))
    again = load_checkpoint(path)
    np.testing.assert_allclose(predict_logits(again, x), predict_logits(model, x), rtol=1e-4, atol=1e-3)
    s25.save_inference_model(again, path)                              # a loaded model saves and loads again
    load_checkpoint(path)


def test_attn_mask_trains_with_the_mask_loss_on_the_adversarial_image():
    from src.models import anatomy_model as am
    with open(os.path.join(REPO, "configs", "anatomy.yml")) as f:
        cfg = yaml.safe_load(f)
    cfg["model"].update({"backbone": "tiny", "fine_tune_at": 0, "dense_units": 8, "n_classes": 2})
    cfg["anatomy"]["hidden"] = 4
    tf.keras.utils.set_random_seed(0)
    model = am.build_anatomy_model(cfg, "attn_mask")
    assert am.model_arch(model) == "attn_mask" and "attn_mask" in s25.MASK_LOSS_ARCHS
    trainer = s25.AdvTrainer(model, EPS, 1.25 * EPS, mask_loss_weight=1.0)
    trainer.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
    x = make_images(4)
    y = np.eye(2, dtype="float32")[[0, 1, 0, 1]]
    targets = np.full((4, 8, 8, 1), 1 / 64, np.float32)
    targets[:, 2:4, 2:4, 0] = 1.0
    targets /= targets.sum(axis=(1, 2), keepdims=True)
    weights = np.ones((4, 1), np.float32)
    data = ((x, y, targets, weights), y)
    hist = trainer.fit(*data, validation_data=data, epochs=1, batch_size=2, verbose=0)
    assert hist.history["mask_loss"][0] > 0 and np.isfinite(hist.history["loss"][0])
    assert hist.history["val_mask_loss"][0] > 0


def test_best_epoch_is_chosen_by_pgd_accuracy_and_survives_a_resume(net, tmp_path, monkeypatch):
    ckpt, state = str(tmp_path / "best.keras"), str(tmp_path / "backup" / "state.json")
    x, labels = make_images(), np.arange(N_CLASSES)
    pgd_acc = iter([0.4, 0.8, 0.6, 0.7])
    saved = []

    def fake_accuracy(self, attack=None):
        return {None: 1.0, "fgsm": 0.9}.get(attack) if attack != "pgd" else next(pgd_acc)

    monkeypatch.setattr(s25.RobustValidation, "accuracy", fake_accuracy)
    monkeypatch.setattr(s25, "save_inference_model", lambda m, p: saved.append(p) or open(p, "w").close())
    cb = s25.RobustValidation(net, x, labels, EPS, 2, ckpt, state)
    logs = [{} for _ in range(3)]
    for epoch in range(3):
        cb.on_epoch_end(epoch, logs[epoch])
    assert len(saved) == 2 and cb.state["best"] == 0.8 and cb.state["best_epoch"] == 2
    assert logs[2]["co_gap"] == pytest.approx(0.9 - 0.6) and logs[2]["val_pgd_acc"] == 0.6
    with open(state) as f:
        assert json.load(f)["best_epoch"] == 2
    resumed = s25.RobustValidation(net, x, labels, EPS, 2, ckpt, state)      # next session: the best is kept
    assert resumed.state["best"] == 0.8
    resumed.on_epoch_end(3, {})                                               # 0.7 < 0.8: no new checkpoint
    assert len(saved) == 2 and resumed.state["best_epoch"] == 2
    os.remove(ckpt)                                                           # checkpoint lost: next epoch saves
    lost = s25.RobustValidation(net, x, labels, EPS, 2, ckpt, state)
    assert lost.state["best"] == -1.0


def test_real_accuracy_runs_fgsm_and_pgd(net):
    x, labels = make_images(), np.arange(N_CLASSES)
    cb = s25.RobustValidation(net, x, labels, EPS, 2, "unused.keras", "unused/state.json", batch_size=2)
    clean, f, p = cb.accuracy(), cb.accuracy("fgsm"), cb.accuracy("pgd")
    assert clean == 1.0 and 0.0 <= p <= 1.0 and 0.0 <= f <= 1.0
