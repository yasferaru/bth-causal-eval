"""Simulated data round-trips through the trial export schema; the WCLS analysis gives identical numbers."""

import numpy as np
import pandas as pd
import pytest

from causal_eval.analysis import P_TILDE, controls, exported, flat, moderators
from causal_eval.analyze_export import analyse
from causal_eval.estimators import wcls
from causal_eval.export_format import (
    SIM_ACTIONS,
    read_export,
    sim_to_export,
    table_columns,
    to_analysis,
    write_export,
)
from causal_eval.model import ModelParams, simulate


def _est(d, mod="marginal"):
    return wcls(d["y"], d["A"], d["p"], d["cluster"], controls(d), moderators(d, mod, 0.5), P_TILDE)


def test_sim_export_conforms_to_schema():
    t = sim_to_export(simulate("mrt", 5, 1, ModelParams()))
    dp = t["decision_points"]
    assert list(dp.columns) == [c["name"] for c in table_columns("decision_points")]
    assert len(dp) == 5 * 180 and dp["prev_outcome"].isna().sum() == 5      # first block of each participant
    assert dp["participant_pseudonym"].str.match(r"^P_[0-9a-f]{16}$").all()


def test_roundtrip_through_parquet_gives_identical_wcls(tmp_path):
    sim = simulate("mrt", 20, 123, ModelParams())
    write_export(sim_to_export(sim), tmp_path / "exp", {"generator": "test"})
    df, manifest = read_export(tmp_path / "exp")
    assert manifest["files"]["decision_points.parquet"]["rows"] == 20 * 180
    from_disk = to_analysis(df, SIM_ACTIONS[0])
    in_memory = exported(sim)
    direct = flat(sim, drop_first=True)                     # simulation arrays, no export involved
    for k in ("y", "A", "p", "poi", "e_prev", "session", "severe", "cluster"):
        assert np.array_equal(from_disk[k], in_memory[k]), k
    # e_prev of the first remaining block is the observed previous outcome in both paths
    for k in ("y", "A", "p", "poi", "e_prev", "session", "severe"):
        assert np.allclose(from_disk[k], direct[k], rtol=0, atol=0), k
    for mod in ("marginal", "poi", "stratum"):
        a, b = _est(from_disk, mod), _est(direct, mod)
        assert np.allclose(a.est, b.est, atol=1e-12) and np.allclose(a.se, b.se, atol=1e-12), mod


def test_analyze_export_cli_on_simulated_export(tmp_path):
    sim = simulate("mrt", 20, 7, ModelParams())
    write_export(sim_to_export(sim), tmp_path / "exp", {"generator": "test"})
    with pytest.raises(ValueError, match="SIMULATED"):
        analyse(tmp_path / "exp", SIM_ACTIONS[0])                          # refused without the flag
    res = analyse(tmp_path / "exp", SIM_ACTIONS[0], allow_simulated=True)
    got = {e["estimand"]: e["estimate"] for e in res["estimates"]}
    ref = _est(exported(sim))
    assert got["marginal/effect"] == pytest.approx(ref.est[0], abs=1e-12)
    assert set(got) >= {"marginal/effect", "poi/slope_per_poi", "stratum/effect_FMA<30"}


def test_adaptive_logs_are_not_randomized_in_the_export():
    t = sim_to_export(simulate("adaptive", 4, 3, ModelParams()))["decision_points"]
    assert not t["randomized"].any() and (t["p_chosen"] == 1.0).all()
    d = to_analysis(t, SIM_ACTIONS[0], require_randomized=True)
    assert len(d["y"]) == 0                                                  # WCLS cannot use deterministic logs


def test_schema_refuses_unknown_columns():
    from causal_eval.export_format import conform
    with pytest.raises(ValueError, match="not in the export schema"):
        conform(pd.DataFrame({"participant_name": ["x"]}), "decision_points")
