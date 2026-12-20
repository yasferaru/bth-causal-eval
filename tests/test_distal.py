"""Mixed model, distal analysis, HTE multiplicity, POI-validity sensitivity."""
import dataclasses
import inspect
import shutil

import numpy as np
import pandas as pd
import pytest

import causal_eval.distal as distal
from causal_eval.distal import analyze_distal, analyze_export_dir, assemble, distal_truth, holm, simulate_distal
from causal_eval.export_format import SIM_ACTIONS, sim_to_export, write_export
from causal_eval.lmm import fit_lmm
from causal_eval.model import ModelParams, simulate
from causal_eval.sensitivity import autonomic_sensitivity


def test_lmm_recovers_fixed_effects_and_variance_components():
    rng = np.random.default_rng(0)
    n, m = 400, 3
    cl = np.repeat(np.arange(n), m)
    arm = np.repeat(rng.random(n) < 0.5, m).astype(float)
    t = np.tile(np.arange(m), n).astype(float)
    b = np.repeat(rng.normal(0, 2.0, n), m)
    y = 1.0 + 0.5 * t + 1.5 * arm + b + rng.normal(0, 1.0, n * m)
    f = fit_lmm(y, np.column_stack([np.ones(n * m), t, arm]), cl, ["i", "t", "arm"], n_between=2)
    assert f.beta == pytest.approx([1.0, 0.5, 1.5], abs=0.25)
    assert f.tau2 == pytest.approx(4.0, rel=0.25) and f.sigma2 == pytest.approx(1.0, rel=0.15)
    _, _, lo, hi, p = f.contrast(np.array([0, 0, 1.0]))
    assert lo < 1.5 < hi and p < 1e-6


def test_lmm_null_coverage():
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(200):
        n, m = 30, 3
        cl = np.repeat(np.arange(n), m)
        arm = np.repeat(np.arange(n) % 2, m).astype(float)
        y = np.repeat(rng.normal(0, 1.5, n), m) + rng.normal(0, 1, n * m)
        f = fit_lmm(y, np.column_stack([np.ones(n * m), arm]), cl, ["i", "arm"], n_between=2)
        _, _, lo, hi, _ = f.contrast(np.array([0, 1.0]))
        hits += lo <= 0 <= hi
    assert 0.90 <= hits / 200 <= 0.99


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5]) == [0.5]


def test_distal_analysis_is_consistent_at_large_n():
    p = ModelParams()
    truth = distal_truth(p, 4000, 9)
    r = analyze_distal(simulate_distal(400, 11, p))
    eoi = next(x for x in r["outcomes"]["arat"]["lmm"] if x["time_point"] == "end_of_intervention")
    assert abs(eoi["arm_effect"] - truth["arat/end_of_intervention"]) < 3 * eoi["se"]
    assert [h["moderator"] for h in r["hte"]["tests"]] == distal.load_prereg()[0]["hte"]["moderators"]
    assert all("p_holm" in h for h in r["hte"]["tests"] if h["p_raw"] is not None)


def test_no_change_scores_in_the_analysis():
    t = simulate_distal(30, 3, ModelParams())
    d = assemble(t, "arat")
    ca = t["clinical_assessments"]
    raw = ca[(ca.instrument == "arat") & (ca.time_point != "baseline")].set_index(["participant_pseudonym", "time_point"]).total_score
    got = d.set_index(["participant_pseudonym", "time_point"]).total_score
    assert np.array_equal(got.to_numpy(), raw.loc[got.index].to_numpy())     # outcome = follow-up value itself
    src = inspect.getsource(distal)
    assert "Hawe" in src and "change score" in src.lower()


def test_prereg_is_frozen(tmp_path, monkeypatch):
    f = tmp_path / "distal_analysis.yaml"
    shutil.copy(distal.PREREG, f)
    shutil.copy(distal.PREREG.parent / "distal_analysis.yaml.sha256", tmp_path / "distal_analysis.yaml.sha256")
    f.write_text(f.read_text().replace("alpha: 0.05", "alpha: 0.10"))
    monkeypatch.setattr(distal, "PREREG", f)
    with pytest.raises(ValueError, match="modified after freezing"):
        distal.load_prereg()


def test_distal_export_roundtrip(tmp_path):
    t = simulate_distal(25, 5, ModelParams())
    write_export(t, tmp_path / "e", {"generator": "test"})
    a = analyze_distal(t)
    b = analyze_export_dir(tmp_path / "e")
    ea = [x["arm_effect"] for x in a["outcomes"]["arat"]["lmm"]]
    eb = [x["arm_effect"] for x in b["outcomes"]["arat"]["lmm"]]
    assert np.allclose(ea, eb, atol=1e-10)
    assert (pd.read_parquet(tmp_path / "e" / "clinical_assessments.parquet").assisted == False).all()  # noqa: E712


def test_sensitivity_is_a_no_op_without_flagged_participants():
    sim = simulate("mrt", 20, 3, ModelParams())
    t = sim_to_export(sim)
    r = autonomic_sensitivity(t["decision_points"], t["baseline_moderators"], SIM_ACTIONS[0])
    assert r["n_flagged"] == 0 and not r["any_conclusion_changed"]
    for e in r["estimands"]:
        assert e["all"] == pytest.approx(e["excluding_flagged"])


def test_sensitivity_restores_the_poi_slope_when_poi_is_invalid_for_some():
    p = dataclasses.replace(ModelParams(), autonomic_prevalence=0.4)
    sim = simulate("mrt", 400, 21, p)
    assert np.any(sim.traits.autonomic) and not np.allclose(sim.poi, sim.load)
    t = sim_to_export(sim)
    r = autonomic_sensitivity(t["decision_points"], t["baseline_moderators"], SIM_ACTIONS[0])
    s = {e["estimand"]: e for e in r["estimands"]}["poi/slope_per_poi"]
    valid = ~sim.traits.autonomic
    truth = np.polyfit(sim.poi[valid, 1:].ravel() - 0.5, sim.tau[valid, 1:].ravel(), 1)[0]   # projection target
    assert s["excluding_flagged"][0] == pytest.approx(truth, abs=0.03)
    assert s["all"][0] < s["excluding_flagged"][0] - 0.02                      # attenuated with invalid POI
    assert r["n_flagged"] == int(sim.traits.autonomic.sum())


def test_autonomic_scenario_off_by_default_changes_nothing():
    a = simulate("mrt", 10, 4, ModelParams())
    assert not a.traits.autonomic.any() and np.array_equal(a.poi, a.load)


# ---- distal arm regimes are configurable (three-arm paper design vs legacy submitted-paper design) ----

from causal_eval.distal import (  # noqa: E402
    ARM_A_VS_ARM_B,
    DEFAULT_DISTAL_CONFIG,
    ENVELOPE3_IN_SIMULATION,
    LEGACY_MRT_VS_FIXED,
    DistalConfig,
)

FULL_TRUTH_N, FULL_TRUTH_SEED = 20000, 20270101 + 60     # the full-mode run (causal_eval.run.MODES / BASE_SEED + 60)


def test_default_config_is_arm_a_vs_arm_b_and_legacy_is_named():
    assert DEFAULT_DISTAL_CONFIG is ARM_A_VS_ARM_B
    assert (ARM_A_VS_ARM_B.treated_regime, ARM_A_VS_ARM_B.control_regime) == ("adaptive", "fixed_dose_matched")
    assert (LEGACY_MRT_VS_FIXED.treated_regime, LEGACY_MRT_VS_FIXED.control_regime) == ("mrt", "fixed")
    with pytest.raises(ValueError):
        DistalConfig("bad", "adaptive", "nonsense")


def test_safety_envelope_is_off_and_stated():
    assert ENVELOPE3_IN_SIMULATION is False and ModelParams().envelope3 is False
    assert "SAFETY ENVELOPE" in distal.__doc__ and "OFF" in distal.__doc__


def test_config_selects_the_simulated_regimes():
    # the adaptive regime is deterministic (A in {0,1}), the legacy MRT regime is randomised with p in [0.1, 0.9]
    new = simulate_distal(12, 4, ModelParams())["decision_points"]
    new_explicit = simulate_distal(12, 4, ModelParams(), ARM_A_VS_ARM_B)["decision_points"]
    leg = simulate_distal(12, 4, ModelParams(), LEGACY_MRT_VS_FIXED)["decision_points"]
    assert new.equals(new_explicit)
    assert not new.equals(leg)
    assert set(new.outer_arm) == set(leg.outer_arm) == {"adaptive_mrt", "fixed_control"}   # prereg labels unchanged
    assert set(new.groupby("outer_arm").size().index) == {"adaptive_mrt", "fixed_control"}


@pytest.mark.parametrize("config", [ARM_A_VS_ARM_B, LEGACY_MRT_VS_FIXED])
def test_both_configs_run_through_the_analysis(config):
    r = analyze_distal(simulate_distal(30, 6, ModelParams(), config))
    assert len(r["outcomes"]["arat"]["lmm"]) == 3
    assert all("p_holm" in h for h in r["hte"]["tests"] if h["p_raw"] is not None)


def test_distal_truth_default_arm_a_vs_b():
    t = distal_truth(ModelParams(), FULL_TRUTH_N, FULL_TRUTH_SEED)
    assert t == distal_truth(ModelParams(), FULL_TRUTH_N, FULL_TRUTH_SEED, ARM_A_VS_ARM_B)
    assert t["arat/end_of_intervention"] == pytest.approx(-0.0616, abs=1e-4)
    assert t["arat/month_3"] == pytest.approx(-0.0486, abs=1e-4)
    assert t["arat/month_6"] == pytest.approx(-0.0427, abs=1e-4)


def test_distal_truth_legacy_reproduces_submitted_paper():
    t = distal_truth(ModelParams(), FULL_TRUTH_N, FULL_TRUTH_SEED, LEGACY_MRT_VS_FIXED)
    assert t["arat/end_of_intervention"] == pytest.approx(-0.0554, abs=1e-4)
