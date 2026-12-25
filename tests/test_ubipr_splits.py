"""scripts/32_ubipr_splits.py: UBIPr as a training dataset. Synthetic UBIPr files (tests/test_ubipr.py) through
20_prepare_ubipr.py, then the split: protocol invariants, the class-folder tree, determinism, and the tree read by
04_eval_clean.py and the seen / unseen lists read by 15_eval_verification.py --modes x1."""
import importlib.util
import json
import os
import subprocess
import sys

import pandas as pd
import pytest

from conftest import REPO, build_tiny_model
from test_ubipr import make_tar, run_prepare

SCRIPT = os.path.join(REPO, "scripts", "32_ubipr_splits.py")


def _splits():
    spec = importlib.util.spec_from_file_location("splits32", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


splits = _splits()


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ub")
    make_tar(tmp / "ubipr.tar")
    manifest, _ = run_prepare(tmp / "ubipr.tar", tmp / "ubipr")
    return tmp, manifest


def _run(tmp, name, *extra):
    out = tmp / name
    summary = splits.main(["--manifest", str(tmp / "ubipr" / "ubipr_manifest.csv"), "--out-dir", str(out / "tree"),
                           "--manifest-dir", str(out), "--open-set-persons", "1", "--write-split-csvs",
                           str(out / "splits"), *extra])
    return out, summary, pd.read_csv(out / "ubipr_split_manifest.csv")


def test_split_follows_the_protocol(prepared):
    tmp, manifest = prepared
    out, summary, split = _run(tmp, "a")
    usable = manifest[manifest.usable == 1]
    held = set(summary["open_set_persons"])
    assert len(held) == 1 and held <= set(usable.person_id)
    assert not set(split.subject) & held                                   # the open set is never in the tree
    assert set(split.subject) == set(usable.person_id) - held and summary["classes"] == len(set(split.subject))
    assert (split[split.split.isin(["train", "validation"])].session == 1).all()
    assert (split[split.split == "test"].session == 2).all()
    assert (split.phase == split.session.map({1: "enrollment", 2: "verification"})).all()
    assert set(split.eye) <= {"left", "right"} and split.link_path.is_unique
    # whole (person, eye, distance) buckets: none is split between train and validation
    s1 = split[split.session == 1]
    assert (s1.groupby(["subject", "eye", "cam_distance"]).split.nunique() == 1).all()
    assert summary["images"]["train"] + summary["images"]["validation"] + summary["images"]["test"] == len(split)
    assert summary["images"]["open_set"] == int(usable.person_id.isin(held).sum())
    # every tree file is a link to its crop
    for link, rel, part, subject in zip(split.link_path, split.relpath, split.split, split.subject):
        assert os.path.islink(link) and os.path.realpath(link) == os.path.realpath(tmp / "ubipr" / rel)
        assert link.split(os.sep)[-3:-1] == [part, str(subject)]
    # the x1 lists: 20's rows of the class persons and of the held-out persons, all columns kept
    seen, unseen = pd.read_csv(out / "ubipr_manifest_seen.csv"), pd.read_csv(out / "ubipr_manifest_unseen.csv")
    assert set(seen.person_id) == set(split.subject) and set(unseen.person_id) == held
    assert list(seen.columns) == list(manifest.columns) and not set(seen.relpath) & set(unseen.relpath)
    for part in ("train", "validation", "test", "open_set"):
        assert (out / "splits" / f"ubipr_{part}.csv").exists()


def test_split_is_deterministic_and_seeded(prepared):
    tmp, _ = prepared
    _, s1, a = _run(tmp, "b")
    _, s2, b = _run(tmp, "c")
    pd.testing.assert_frame_equal(a.drop(columns="link_path"), b.drop(columns="link_path"))
    assert s1["open_set_persons"] == s2["open_set_persons"]
    _, _, none = _run(tmp, "d", "--open-set-persons", "0")
    assert none.subject.nunique() == 3                                     # every person is a class


def test_split_refuses_missing_crops(prepared, tmp_path):
    tmp, manifest = prepared
    bad = manifest.copy()
    bad.loc[bad.index[0], "relpath"] = "crops/none.png"
    bad.to_csv(tmp_path / "m.csv", index=False)
    with pytest.raises(SystemExit, match="crops not found"):
        splits.main(["--manifest", str(tmp_path / "m.csv"), "--crops-root", str(tmp / "ubipr"),
                     "--out-dir", str(tmp_path / "tree")])


def test_04_and_15_read_the_split(prepared, tmp_path):
    tmp, _ = prepared
    out, summary, split = _run(tmp, "e", "--open-set-persons", "1")
    classes = sorted(split.subject.unique().astype(str))
    ckpt = tmp_path / "Xception_ArcFace_ub.keras"
    build_tiny_model(n_classes=len(classes)).save(ckpt)
    index = {c: i for i, c in enumerate(classes)}
    (tmp_path / "class_index_ub.json").write_text(json.dumps(index))
    r = subprocess.run([sys.executable, os.path.join(REPO, "scripts", "04_eval_clean.py"), "--split-dir",
                        str(out / "tree"), "--n-classes", str(len(classes)), "--ckpt", str(ckpt), "--class-index",
                        str(tmp_path / "class_index_ub.json"), "--manifest", str(out / "ubipr_split_manifest.csv"),
                        "--out-dir", str(tmp_path / "eval"), "--tag", "ub"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    correct = pd.read_csv(tmp_path / "eval" / "correct_test_ub.csv")
    assert {"link_path", "relpath", "eye", "true_subject"} <= set(correct.columns)
    assert set(correct.relpath) <= set(split[split.split == "test"].relpath)
    for name in ("seen", "unseen"):
        r = subprocess.run([sys.executable, os.path.join(REPO, "scripts", "15_eval_verification.py"), "--ckpt",
                            str(ckpt), "--modes", "x1", "--external-manifest", str(out / f"ubipr_manifest_{name}.csv"),
                            "--external-root", str(tmp / "ubipr"), "--n-boot", "20", "--batch-size", "8", "--workers",
                            "1", "--out-dir", str(tmp_path / "v"), "--tag", f"ub_{name}"],
                           capture_output=True, text=True, timeout=600, cwd=str(tmp_path))
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        metrics = pd.read_csv(tmp_path / "v" / f"verification_metrics_ub_{name}.csv")
        assert metrics.iloc[0].n_probes > 0
