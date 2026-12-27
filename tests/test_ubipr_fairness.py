"""scripts/39_ubipr_fairness.py: gender breakdown of accuracy, PGD success and EER on UBIPr, with person-cluster
bootstrap differences. Synthetic UBIPr archive (tests/test_ubipr.py) and hand-made result files."""
import importlib.util
import json
import os

import numpy as np
import pandas as pd
import pytest

from conftest import REPO
from test_ubipr import make_tar, run_prepare

spec = importlib.util.spec_from_file_location("fair39", os.path.join(REPO, "scripts", "39_ubipr_fairness.py"))
f39 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f39)


@pytest.fixture(scope="module")
def manifest(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fair")
    make_tar(tmp / "ubipr.tar")
    man, _ = run_prepare(tmp / "ubipr.tar", tmp / "ubipr")
    return tmp, man


def test_breakdown_and_gaps(manifest, tmp_path):
    tmp, man = manifest
    use = man[man.usable == 1].copy()
    genders = sorted(use.gender.dropna().unique())
    if len(genders) < 2:                               # give the synthetic persons two genders
        first = sorted(use.person_id.unique())[0]
        use["gender"] = np.where(use.person_id == first, "F", "M")
        mpath = tmp_path / "man.csv"
        man2 = man.copy()
        man2["gender"] = np.where(man2.person_id == first, "F", "M")
        man2.to_csv(mpath, index=False)
        genders = ["F", "M"]
    else:
        mpath = tmp / "ubipr" / "ubipr_manifest.csv"
    a, b = genders
    # accuracy: every image of gender a correct, none of gender b
    pred = pd.DataFrame({"relpath": use.relpath, "correct": use.gender == a})
    pred.to_csv(tmp_path / "pred.csv", index=False)
    # masking rows: PGD success at 1 and 2 levels; at 2 levels everything succeeds
    rows = []
    for r in use.itertuples():
        for lv in (1, 2):
            rows.append({"relpath": r.relpath, "test": "budget", "attack": "pgd", "budget_levels": lv,
                         "success": bool(lv == 2 or r.gender == b)})
        rows.append({"relpath": r.relpath, "test": "steps", "attack": "pgd", "budget_levels": 1, "success": True})
    pd.DataFrame(rows).to_csv(tmp_path / "mask.csv", index=False)
    pd.DataFrame([{"mode": "x1", "subset": "all", "eer": 0.1, "eer_ci_low": 0.05, "eer_ci_high": 0.2,
                   "n_probes": 10, "n_subjects": 2}] +
                 [{"mode": "x1", "subset": f"gender={g}", "eer": e, "eer_ci_low": e / 2, "eer_ci_high": e * 2,
                   "n_probes": 5, "n_subjects": 1} for g, e in ((a, 0.08), (b, 0.12))]).to_csv(tmp_path / "v.csv",
                                                                                                  index=False)
    s = f39.main(["--manifest", str(mpath), "--predictions", f"m={tmp_path / 'pred.csv'}",
                  "--masking-rows", f"m={tmp_path / 'mask.csv'}", "--verification", f"m={tmp_path / 'v.csv'}",
                  "--n-boot", "200", "--out-dir", str(tmp_path / "out")])
    out = pd.read_csv(tmp_path / "out" / "fairness_ubipr.csv")
    acc = out[out.measure == "test_accuracy"].set_index("gender").value
    assert acc[a] == 1.0 and acc[b] == 0.0
    pgd = out[out.measure == "pgd_success"]
    assert set(pgd.levels) == {1, 2}                       # only the 'budget' test's PGD rows
    assert (pgd[pgd.levels == 2].value == 1.0).all()
    eer = out[out.measure == "eer"].set_index("gender").value
    assert eer[a] == 0.08 and eer[b] == 0.12 and "all" not in eer.index
    g = pd.read_csv(tmp_path / "out" / "fairness_ubipr_gaps.csv")
    acc_gap = g[g.measure == "test_accuracy"].iloc[0]
    assert acc_gap["diff"] == pytest.approx(1.0) and acc_gap.lo == pytest.approx(1.0)
    lv1 = g[(g.measure == "pgd_success") & (g.levels == 1)].iloc[0]
    assert lv1["diff"] == pytest.approx(-1.0)
    assert s["genders"] == genders and json.loads((tmp_path / "out" / "fairness_ubipr.json").read_text())
