"""Tests for the illustrative causal-evaluation simulation.

Run from the folder that contains `causal_eval/`:  python -m pytest causal_eval/tests
"""
import numpy as np
import pytest

from causal_eval.analysis import P_TILDE, compute_truth, controls, flat, moderators
from causal_eval.estimators import dr_value, naive, wcls
from causal_eval.model import ModelParams, simulate
from causal_eval.run import rep_seed


def _wcls_marginal(d):
    return wcls(d["y"], d["A"], d["p"], d["cluster"], controls(d), moderators(d, "marginal", 0.5), P_TILDE)


# ---------------------------------------------------------------- required properties

def test_without_confounding_naive_and_wcls_agree():
    p = ModelParams().no_confounding()
    truth = compute_truth(p, 20000, 11).wcls["marginal/effect"]
    nv, wc = [], []
    for rep in range(80):
        s = 900 + rep
        a = flat(simulate("adaptive", 20, s, p))
        nv.append(naive(a["y"], a["A"], a["cluster"]).est[0])
        wc.append(_wcls_marginal(flat(simulate("mrt", 20, s, p))).est[0])
    nv, wc = np.array(nv), np.array(wc)
    se = np.sqrt(nv.var(ddof=1) / len(nv) + wc.var(ddof=1) / len(wc))
    assert abs(nv.mean() - wc.mean()) < 3 * se + 0.002
    assert abs(nv.mean() - truth) < 3 * nv.std(ddof=1) / np.sqrt(len(nv)) + 0.002
    assert abs(wc.mean() - truth) < 3 * wc.std(ddof=1) / np.sqrt(len(wc)) + 0.002


def test_with_confounding_naive_is_biased_and_wcls_is_not():
    p = ModelParams()
    truth = compute_truth(p, 20000, 12).wcls["marginal/effect"]
    nv, wc = [], []
    for rep in range(40):
        a = flat(simulate("adaptive", 20, 700 + rep, p))
        nv.append(naive(a["y"], a["A"], a["cluster"]).est[0])
        wc.append(_wcls_marginal(flat(simulate("mrt", 20, 700 + rep, p))).est[0])
    assert np.mean(nv) - truth < -0.05                                   # large negative naive bias
    assert abs(np.mean(wc) - truth) < 3 * np.std(wc, ddof=1) / np.sqrt(40) + 0.002


def test_wcls_coverage_is_about_95_percent_under_a_null_effect():
    p = ModelParams().null_effect()
    hits, n_reps = 0, 400
    for rep in range(n_reps):
        d = flat(simulate("mrt", 20, rep_seed(20, 10_000 + rep), p))
        assert np.all(d["tau"] == 0.0)                                   # the true effect really is 0
        e = _wcls_marginal(d)
        hits += e.lo[0] <= 0.0 <= e.hi[0]
    cov = hits / n_reps
    assert 0.925 <= cov <= 0.975, cov                                    # ~ +-2.3 binomial SE around 0.95


# ---------------------------------------------------------------- model and estimator invariants

def test_potential_outcomes_and_positivity():
    s = simulate("mrt", 30, 5, ModelParams())
    assert np.array_equal(s.y, np.where(s.A == 1, s.y1, s.y0))
    assert np.allclose(s.y1 - s.y0, s.tau)
    assert s.p.min() >= 0.1 and s.p.max() <= 0.9
    a = simulate("adaptive", 30, 5, ModelParams())
    assert set(np.unique(a.p)) <= {0.0, 1.0}                             # deterministic: no positivity
    f = simulate("fixed", 30, 5, ModelParams())
    assert f.A.sum() == 0


def test_same_seed_same_results_and_traits_shared_across_regimes():
    a1, a2 = simulate("mrt", 15, 42, ModelParams()), simulate("mrt", 15, 42, ModelParams())
    assert np.array_equal(a1.y, a2.y) and np.array_equal(a1.A, a2.A)
    b = simulate("adaptive", 15, 42, ModelParams())
    assert np.array_equal(a1.severe, b.severe) and np.array_equal(a1.traits.slack, b.traits.slack)
    assert rep_seed(20, 3) == rep_seed(20, 3) != rep_seed(20, 4)


def test_stratum_moderation_recovered_at_large_n():
    p = ModelParams()
    tr = compute_truth(p, 20000, 13).wcls
    d = flat(simulate("mrt", 400, 77, p))
    e = wcls(d["y"], d["A"], d["p"], d["cluster"], controls(d), moderators(d, "stratum", 0.5), P_TILDE)
    for k, key in enumerate(("stratum/effect_FMA>=30", "stratum/effect_FMA<30")):
        assert e.lo[k] <= tr[key] <= e.hi[k]
    assert tr["stratum/effect_FMA>=30"] < 0 < tr["stratum/effect_FMA<30"]  # the strata really differ


def test_dr_value_targets_the_one_step_value_not_the_long_run_value():
    p = ModelParams()
    t = compute_truth(p, 20000, 14)
    est = []
    for rep in range(40):
        d = flat(simulate("mrt", 30, 300 + rep, p))
        est.append(dr_value(d["y"], d["A"], d["p"], d["cluster"], controls(d), 0).est[0])
    m, se = np.mean(est), np.std(est, ddof=1) / np.sqrt(len(est))
    assert abs(m - t.ope_one_step) < 3 * se + 0.002
    assert t.ope_long_run - m > 10 * se                                  # carry-over: long-run value is higher


def test_wcls_refuses_deterministic_assignment():
    d = flat(simulate("adaptive", 10, 1, ModelParams()))
    with pytest.raises(ValueError, match="positivity"):
        _wcls_marginal(d)


def test_every_parameter_is_documented_as_illustrative():
    import inspect

    import causal_eval.model as m
    src = inspect.getsource(m)
    assert "ILLUSTRATIVE" in m.ModelParams.__doc__ and "EVERY PARAMETER" in src
