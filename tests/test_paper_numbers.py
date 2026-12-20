"""The numbers quoted in the paper's simulation section match the committed reference run (reference_outputs/full)."""
import csv
import json
from pathlib import Path

import pytest

REF = Path(__file__).resolve().parents[1] / "reference_outputs" / "full"
pytestmark = pytest.mark.skipif(not REF.exists(), reason="reference outputs not present")


def _rows(name):
    with open(REF / name, newline="") as f:
        return list(csv.DictReader(f))


def _cell(rows, estimator, estimand, n, col):
    hit = [r for r in rows if r["estimator"] == estimator and r["estimand"] == estimand and int(r["N"]) == n]
    return float(hit[0][col])


def test_three_policy_headline():
    t = _rows("results_three.csv")
    adaptive = "adaptive_vs_fixed/marginal/effect"
    assert _cell(t, "WCLS (MRT logs)", adaptive, 80, "truth") == pytest.approx(0.0044, abs=5e-5)
    naive = "naive OLS (observational logs)"
    assert _cell(t, naive, adaptive, 40, "mean_est") == pytest.approx(-0.054, abs=5e-4)
    assert _cell(t, naive, adaptive, 20, "coverage") == pytest.approx(0.03, abs=0.01)
    assert _cell(t, naive, adaptive, 40, "coverage") == 0.0
    state = "naive OLS + observed state (observational logs)"
    assert _cell(t, state, adaptive, 80, "coverage") == pytest.approx(0.72, abs=0.01)
    for r in t:
        if r["estimator"] == "WCLS (MRT logs)" and r["estimand"].endswith("marginal/effect"):
            assert abs(float(r["bias"])) <= 3e-4 and 0.945 <= float(r["coverage"]) <= 0.99
    rev = "reversed_vs_fixed/stratum/effect_FMA<30"
    assert _cell(t, "WCLS (MRT logs)", rev, 80, "truth") == pytest.approx(-0.012, abs=5e-4)
    assert _cell(t, "WCLS (MRT logs)", rev, 80, "power") == pytest.approx(0.76, abs=0.01)
    assert _cell(t, "WCLS (MRT logs)", adaptive, 80, "power") == pytest.approx(0.72, abs=0.01)


def test_binary_severity_moderation_and_off_policy():
    b = _rows("results.csv")
    w = "WCLS (MRT logs)"
    assert _cell(b, w, "marginal/effect", 40, "truth") == pytest.approx(-0.011, abs=5e-4)
    assert _cell(b, w, "stratum/effect_FMA>=30", 40, "truth") == pytest.approx(-0.035, abs=5e-4)
    assert _cell(b, w, "stratum/effect_FMA<30", 40, "truth") == pytest.approx(0.048, abs=5e-4)
    assert _cell(b, w, "marginal/effect", 80, "power") == pytest.approx(0.49, abs=0.01)
    assert _cell(b, w, "stratum/effect_FMA>=30", 20, "power") == pytest.approx(0.92, abs=0.01)
    assert _cell(b, w, "stratum/effect_FMA<30", 20, "power") == pytest.approx(0.70, abs=0.01)
    naive = "naive OLS (adaptive logs)"
    ratio = _cell(b, naive, "marginal/effect", 40, "bias") / _cell(b, naive, "marginal/effect", 40, "truth")
    assert ratio == pytest.approx(10, abs=0.5)                      # "about ten times the true effect"
    assert _cell(b, naive, "marginal/effect", 40, "coverage") <= 0.005
    dr = "DR off-policy (MRT logs)"
    assert _cell(b, dr, "fixed_value/long_run", 40, "bias") == pytest.approx(-0.061, abs=5e-4)
    assert _cell(b, dr, "fixed_value/long_run", 40, "coverage") == pytest.approx(0.16, abs=0.01)


def test_dependence_trajectories():
    text = (REF / "results.md").read_text()
    for token in ("| adaptive | 0.487 | 0.478 | 0.509 |", "| fixed_dose_matched | 0.488 | 0.477 | 0.524 |",
                  "| fixed | 0.000 | 0.490 | 0.560 |"):
        assert token in text


def test_distal_and_sensitivity():
    d = json.loads((REF / "results_sensitivity_distal.json").read_text())
    eoi = next(s for s in d["distal"]["summary"] if s["key"] == "arat/end_of_intervention")
    assert eoi["truth"] == pytest.approx(-0.06, abs=0.005) and eoi["emp_sd"] == pytest.approx(1.3, abs=0.05)
    assert d["distal"]["hte_familywise_false_positive_raw"] == pytest.approx(0.28, abs=0.01)
    assert d["distal"]["hte_familywise_false_positive_holm"] == pytest.approx(0.03, abs=0.01)
    s = d["sensitivity"]
    slope = next(x for x in s["summary"] if x["estimand"] == "poi/slope_per_poi")
    assert 1 - slope["mean_all"] / s["truth_poi_slope_valid_poi"] == pytest.approx(0.30, abs=0.03)
