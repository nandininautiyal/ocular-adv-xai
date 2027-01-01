"""src/attacks/autoattack.py: APGD (CE, DLR, targeted DLR), APGD-T and Square on the tiny ArcFace model."""
import numpy as np
import pytest
import tensorflow as tf

from src.attacks import autoattack as aa
from src.attacks.whitebox import pgd
from src.models.arcface_inference import predict_logits


def test_checkpoints_match_the_paper():
    # Croce & Hein 2020: p = 0, 0.22, 0.41, 0.57, 0.70, 0.80, 0.87, 0.93, 0.99 (then > 1): w_j = ceil(p_j * N)
    assert aa.checkpoints(100) == [22, 41, 57, 70, 80, 87, 93, 99]
    w = aa.checkpoints(10)
    assert w == sorted(w) and w[-1] <= 10 and w[0] >= 1


def test_dlr_losses():
    z = tf.constant([[5.0, 3.0, 1.0, 0.0], [1.0, 4.0, 2.0, 0.0]])
    y = tf.constant([0, 0])
    d = aa.dlr_loss(z, y).numpy()
    assert d[0] == pytest.approx(-(5 - 3) / (5 - 1))          # correct, margin 2
    assert d[1] == pytest.approx(-(1 - 4) / (4 - 1))          # misclassified: positive
    t = tf.constant([3, 2])
    dt = aa.dlr_t_loss(z, y, t).numpy()
    assert dt[0] == pytest.approx(-(5 - 0) / (5 - 0.5 * (1 + 0)))
    # invariant to shifting and scaling all logits (the point of DLR)
    assert aa.dlr_loss(3 * z + 7, y).numpy() == pytest.approx(d, rel=1e-5)


def _clean_correct(model, images, labels):
    pred = predict_logits(model, images).argmax(1)
    keep = pred == labels
    assert keep.sum() >= 3
    return images[keep], labels[keep]


@pytest.mark.parametrize("loss", ["ce", "dlr"])
def test_apgd_stays_in_the_budget_and_breaks_at_large_budget(model, images, labels, loss):
    x, y = _clean_correct(model, images, labels)
    eps = 16 / 255
    adv, success, info = aa.apgd(model, x, y, eps, n_iter=20, loss=loss, seed=1)
    assert adv.shape == x.shape and adv.dtype == np.float32
    assert np.abs(adv - x).max() <= eps + 1e-6 and adv.min() >= 0 and adv.max() <= 1
    pred = predict_logits(model, adv).argmax(1)
    assert np.array_equal(pred != y, success)                  # 'success' is what the model says
    assert success.mean() >= 0.5
    assert np.all(info["final_step"] <= 2 * eps + 1e-9)


def test_apgd_at_least_as_strong_as_pgd(model, images, labels):
    x, y = _clean_correct(model, images, labels)
    for eps in (2 / 255, 4 / 255):
        p = pgd(x, model, eps, label=y, steps=20, seed=0)
        p_succ = predict_logits(model, p).argmax(1) != y
        _, a_succ, _ = aa.apgd(model, x, y, eps, n_iter=50, loss="dlr", seed=0)
        assert a_succ.sum() >= p_succ.sum() - 1                # equal or better up to one image


def test_apgd_t_targets_and_success(model, images, labels):
    x, y = _clean_correct(model, images, labels)
    targets = aa.top_other_classes(model, x, y, 3)
    assert targets.shape == (len(x), 3) and not (targets == y[:, None]).any()
    adv, success, first = aa.apgd_t(model, x, y, 16 / 255, n_iter=20, n_target=3, seed=0)
    assert np.abs(adv - x).max() <= 16 / 255 + 1e-6
    assert np.array_equal(first >= 0, success)
    pred = predict_logits(model, adv).argmax(1)
    assert np.array_equal(pred != y, success)
    with pytest.raises(ValueError):
        aa.apgd(model, x, y, 0.01, loss="dlr_t")


def test_square_is_black_box_and_in_budget(model, images, labels):
    x, y = _clean_correct(model, images, labels)
    eps = 32 / 255
    adv, success, queries = aa.square(model, x, y, eps, n_queries=600, seed=0)
    assert np.abs(adv - x).max() <= eps + 1e-6 and adv.min() >= 0 and adv.max() <= 1
    # every pixel moved by exactly 0 or +-eps (or was clipped at 0 / 1): Square's perturbations sit on the budget
    d = np.abs(adv - x)
    on_budget = np.isclose(d, eps, atol=1e-6) | (d < 1e-7) | (adv <= 1e-6) | (adv >= 1 - 1e-6)
    assert on_budget.mean() > 0.999
    pred = predict_logits(model, adv).argmax(1)
    assert np.array_equal(pred != y, success)
    assert queries.min() >= 1 and queries.max() <= 600
    assert success.mean() >= 0.6


def _margin(model, x, y):
    z = predict_logits(model, x)
    zy = z[np.arange(len(y)), y].copy()
    z[np.arange(len(y)), y] = -np.inf
    return zy - z.max(1)


def test_square_lowers_the_margin_at_a_small_budget(model, images, labels):
    x, y = _clean_correct(model, images, labels)
    adv, _, _ = aa.square(model, x, y, 8 / 255, n_queries=300, seed=0)
    assert (_margin(model, adv, y) < _margin(model, x, y) - 1.0).all()   # accepted steps only lower the margin


def test_square_stops_querying_broken_images(model, images, labels):
    x, y = _clean_correct(model, images, labels)
    _, success, queries = aa.square(model, x, y, 64 / 255, n_queries=200, seed=0)
    assert success.all() and queries.max() < 200


# --- scripts/37_autoattack.py ---------------------------------------------------------------------------------
import importlib.util  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

import pandas as pd  # noqa: E402

from conftest import REPO  # noqa: E402
from test_anatomical_shapley import inputs  # noqa: E402,F401  (fixture: checkpoint, images on disk, correct list)

_spec = importlib.util.spec_from_file_location("aa37", os.path.join(REPO, "scripts", "37_autoattack.py"))
s37 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s37)


def test_script_rows_and_summary(inputs, tmp_path):  # noqa: F811
    s = s37.main(["--ckpt", str(inputs["ckpt"]), "--correct-csv", str(inputs["csv"]), "--max-images", "4",
                  "--levels", "1,32", "--n-iter", "10", "--n-target", "3", "--square-queries", "50",
                  "--pgd-steps", "3", "--batch-size", "3", "--out-dir", str(tmp_path), "--tag", "t"])
    rows = pd.read_csv(tmp_path / "rows_aa_t.csv")
    n = s["n_images"]
    assert len(rows) == 2 * n and set(rows.levels) == {1, 32}
    for lv, g in rows.groupby("levels"):
        # a stage runs only on the images still standing; the first stage that broke an image is recorded
        broke = g.aa_success.to_numpy()
        assert g.apgd_ce_success.notna().all()
        assert (g.apgd_t_success.notna() == ~g.apgd_ce_success.astype(bool)).all()
        for r in g.itertuples():
            if r.aa_success:
                assert r.first_stage in ("apgd-ce", "apgd-t", "square") and r.margin_after_aa < 0
            else:
                assert pd.isna(r.first_stage) and r.margin_after_aa > 0
        per = s["per_level"][str(lv)]
        assert per["aa"]["k"] == int(broke.sum()) and per["pgd"]["k"] == int(g.pgd_success.sum())
        assert per["broken_by_aa_not_pgd"] == int((broke & ~g.pgd_success.to_numpy()).sum())
        cum = [per["cumulative_after_stage"][st]["k"] for st in ("apgd-ce", "apgd-t", "square")]
        assert cum == sorted(cum) and cum[-1] == per["aa"]["k"]
    assert s["per_level"]["32"]["aa"]["rate"] >= s["per_level"]["1"]["aa"]["rate"]
    assert json.loads((tmp_path / "summary_aa_t.json").read_text())["not_run"].startswith("FAB-T")


def test_script_resumes_after_a_stop(inputs, tmp_path, monkeypatch):  # noqa: F811
    # a run stopped after APGD-CE starts again at APGD-T and gives the same result as a run never stopped
    argv = ["--ckpt", str(inputs["ckpt"]), "--correct-csv", str(inputs["csv"]), "--max-images", "4",
            "--levels", "2", "--n-iter", "5", "--n-target", "2", "--square-queries", "30", "--pgd-steps", "3",
            "--batch-size", "3", "--tag", "r"]
    whole = s37.main(argv + ["--out-dir", str(tmp_path / "whole")])
    real_save, real_apgd = s37._save_state, s37.aa.apgd

    def save_then_stop(path, key, done, *a, **k):
        real_save(path, key, done, *a, **k)
        if "apgd-ce" in done:
            raise KeyboardInterrupt("session time limit")

    monkeypatch.setattr(s37, "_save_state", save_then_stop)
    try:
        s37.main(argv + ["--out-dir", str(tmp_path / "cut")])
    except KeyboardInterrupt:
        pass
    assert (tmp_path / "cut" / "partial_aa_r_l2.npz").exists()
    assert not (tmp_path / "cut" / "summary_aa_r.json").exists()

    ce_calls = []

    def counted(*a, **k):
        ce_calls.append(k.get("loss"))
        return real_apgd(*a, **k)

    monkeypatch.setattr(s37, "_save_state", real_save)
    monkeypatch.setattr(s37.aa, "apgd", counted)
    again = s37.main(argv + ["--out-dir", str(tmp_path / "cut"), "--square-batch-size", "4"])
    assert "ce" not in ce_calls                                  # APGD-CE was not run again
    assert not (tmp_path / "cut" / "partial_aa_r_l2.npz").exists()
    a = pd.read_csv(tmp_path / "whole" / "rows_aa_r.csv")
    b = pd.read_csv(tmp_path / "cut" / "rows_aa_r.csv")
    cols = ["pgd_success", "apgd_ce_success", "apgd_t_success", "square_success", "aa_success", "first_stage"]
    pd.testing.assert_frame_equal(a[cols], b[cols])
    assert again["per_level"]["2"]["aa"] == whole["per_level"]["2"]["aa"]
    assert again["square_batch_size"] == 4

    # other settings: the saved progress is not used
    monkeypatch.setattr(s37, "_save_state", save_then_stop)
    try:
        s37.main(argv + ["--out-dir", str(tmp_path / "other")])
    except KeyboardInterrupt:
        pass
    monkeypatch.setattr(s37, "_save_state", real_save)
    ce_calls.clear()
    s37.main([a if a != "5" else "6" for a in argv] + ["--out-dir", str(tmp_path / "other")])
    assert "ce" in ce_calls


def test_script_compiled_matches_eager(inputs, tmp_path):  # noqa: F811
    argv = ["--ckpt", str(inputs["ckpt"]), "--correct-csv", str(inputs["csv"]), "--max-images", "4",
            "--levels", "2", "--n-iter", "5", "--n-target", "2", "--square-queries", "30", "--pgd-steps", "3",
            "--batch-size", "3", "--tag", "c"]
    fast = s37.main(argv + ["--out-dir", str(tmp_path / "fast")])
    slow = s37.main(argv + ["--out-dir", str(tmp_path / "slow"), "--no-compile"])
    assert fast["compiled"] and not slow["compiled"]
    a = pd.read_csv(tmp_path / "fast" / "rows_aa_c.csv")
    b = pd.read_csv(tmp_path / "slow" / "rows_aa_c.csv")
    assert (a.aa_success == b.aa_success).all()
    assert abs(a.margin_after_aa - b.margin_after_aa).max() < 1e-3
