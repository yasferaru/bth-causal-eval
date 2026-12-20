"""Three-policy MRT: clipping, policy mapping, multinomial WCLS, binary mode unchanged."""
import dataclasses
import hashlib

import numpy as np
import pytest

from causal_eval.analysis import controls, moderators
from causal_eval.estimators import wcls_multi
from causal_eval.export_format import sim_to_export, to_analysis3
from causal_eval.model import POLICIES3, ModelParams, calibrate_fixed_assist, clip_probabilities, simulate
from causal_eval.run import rep_seed3
from causal_eval.three import ACTIONS, one_rep3, p_tilde, truth3

P = calibrate_fixed_assist(ModelParams(), n=1500)

# Fingerprints of the binary simulation (arrays rounded to 6 decimals, so they do not depend on the
# platform's floating-point rounding). Identical on Python 3.10 and 3.12; regenerate only if the model changes on purpose.
BINARY_FINGERPRINTS = {
    "mrt": "2192208f07c2d4993e5daaf31cacbe9c537082cc68394dd08b841b7ab2a97845",
    "adaptive": "0b70661188a48e5e0da2226f9a685c2df750bb33636a67d3ba1a50487adb0aed",
    "fixed": "2ef8ac5b68d184015c6ce72bfd3d6f815c45883ef6c33fd84c21fde7b342c125",
    "fixed_dose_matched": "50e54cbf1b5c3cdc4148eddd9f6a2b06df116e5ee7455b11b6a14add9b8f465d",
}


def _wcls3(d, mod="marginal", p=P):
    pt, ref = p_tilde(p)
    return wcls_multi(d["y"], d["D"], d["P"], d["p_ref"], d["cluster"], controls(d),
                      moderators(d, mod, p.poi_center), pt, ref)


# ---------------------------------------------------------------- required tests

def test_clipped_probabilities_sum_to_one():
    q, ok = clip_probabilities(dict(zip(POLICIES3, (0.4, 0.4, 0.2), strict=False)), 0.1, 0.9)
    assert ok and q == pytest.approx({"adaptive": 0.4, "fixed": 0.4, "reversed": 0.2})
    rng = np.random.default_rng(0)
    for _ in range(500):
        w = rng.dirichlet([0.3, 0.3, 0.3])
        q, ok = clip_probabilities(dict(zip(POLICIES3, w, strict=False)), 0.1, 0.9)
        assert ok and sum(q.values()) == pytest.approx(1.0)
        assert min(q.values()) >= 0.1 - 1e-9 and max(q.values()) <= 0.9 + 1e-9
    s = simulate("mrt3", 30, 1, P)
    assert np.allclose(s.p3.sum(axis=2), 1.0)
    shares = np.bincount(simulate("mrt3", 300, 2, P).pi.ravel(), minlength=3) / (300 * 180)
    assert shares == pytest.approx([0.4, 0.4, 0.2], abs=0.01)


def test_null_effects_give_about_95_percent_coverage_for_both_contrasts():
    p0 = calibrate_fixed_assist(ModelParams().null_effect(), n=1500)
    hits = np.zeros(2)
    n_reps = 400
    for rep in range(n_reps):
        sim = simulate("mrt3", 20, rep_seed3(20, 50_000 + rep), p0)
        assert np.allclose(sim.y_pol[..., 0], sim.y_pol[..., 1]) and np.allclose(sim.y_pol[..., 2], sim.y_pol[..., 1])
        e = _wcls3(to_analysis3(sim_to_export(sim)["decision_points"]), p=p0)
        hits += (e.lo <= 0) & (e.hi >= 0)
    cov = hits / n_reps
    assert np.all((cov >= 0.925) & (cov <= 0.975)), cov


def test_binary_mode_reproduces_previous_results_exactly():
    for reg, fp in BINARY_FINGERPRINTS.items():
        s = simulate(reg, 20, 5, ModelParams())
        h = hashlib.sha256()
        for k in ("A", "p", "poi", "y", "y0", "y1", "tau", "e_prev", "rel", "cont", "cap", "probe_p0", "probe_p1"):
            h.update(np.round(np.asarray(getattr(s, k), dtype=float), 6).tobytes())
        assert h.hexdigest() == fp, reg
        assert s.pi is None and s.y_pol is None


# ---------------------------------------------------------------- policy mapping and estimator

def test_policy_mapping_and_dose_matching():
    s = simulate("mrt3", 40, 3, P)
    a = s.assist
    for k, pol in enumerate(POLICIES3):
        m = s.pi == k
        if pol == "adaptive":
            assert np.allclose(a[m], s.poi[m])                 # "gt": POI up -> lower K -> more help
        elif pol == "reversed":
            assert np.allclose(a[m], 1 - s.poi[m])
        else:
            assert np.allclose(a[m], P.fixed_assist)
    big = simulate("adaptive3", 1500, 77, P)
    assert big.assist[:, 1:].mean() == pytest.approx(P.fixed_assist, abs=0.01)   # same mean dose
    phys = dataclasses.replace(P, k_direction="physical")
    sp = simulate("mrt3", 40, 3, phys)
    m = sp.pi == 0
    assert np.allclose(sp.assist[m], 1 - sp.poi[m])            # direction is a parameter (k_direction)
    with pytest.raises(ValueError, match="k_direction"):
        simulate("mrt3", 5, 1, dataclasses.replace(P, k_direction="up"))
    with pytest.raises(ValueError, match="fixed_assist"):
        simulate("mrt3", 5, 1, ModelParams())


def test_wcls_multi_is_unbiased_for_both_contrasts():
    """Mean of 20 independent N = 150 trials within 3 Monte Carlo SE of the truth, for every estimand
    (a single dataset's six CIs would all cover only ~74 % of the time, so that is not tested)."""
    tr = truth3(P, 20000, 8)
    ests = {}
    for rep in range(20):
        d = to_analysis3(sim_to_export(simulate("mrt3", 150, 900 + rep, P))["decision_points"])
        for mod, keys in (("marginal", ["effect"]), ("stratum", ["effect_FMA>=30", "effect_FMA<30"])):
            e = _wcls3(d, mod)
            for ci, c in enumerate(("adaptive_vs_fixed", "reversed_vs_fixed")):
                for li, lab in enumerate(keys):
                    ests.setdefault(f"{c}/{mod}/{lab}", []).append(e.est[ci * len(keys) + li])
    for key, v in ests.items():
        v = np.asarray(v)
        assert abs(v.mean() - tr[key]) < 3 * v.std(ddof=1) / np.sqrt(len(v)) + 1e-4, (key, v.mean(), tr[key])


def test_envelope_restricts_to_states_with_all_policies():
    pe = dataclasses.replace(P, envelope3=True)
    s = simulate("mrt3", 30, 4, pe)
    over = s.poi >= pe.poi_threshold
    assert np.all(s.p3[over][:, 2] == 0) and np.allclose(s.p3[over][:, :2], 0.5)
    assert not np.any(s.pi[over] == 2)
    d = to_analysis3(sim_to_export(s)["decision_points"])
    assert np.all(d["poi"] < pe.poi_threshold) and np.all(d["P"] > 0)


def test_one_replicate_has_all_estimands_and_naive():
    rows = one_rep3(P, 20, 1, truth3(P, 4000, 2))
    names = {(r["estimator"], r["estimand"]) for r in rows}
    assert ("naive OLS (observational logs)", "adaptive_vs_fixed/marginal/effect") in names
    for c in ("adaptive_vs_fixed", "reversed_vs_fixed"):
        assert ("WCLS (MRT logs)", f"{c}/marginal/effect") in names
        assert ("WCLS (MRT logs)", f"{c}/poi/slope_per_poi") in names
    assert ACTIONS == ("adaptive", "reversed")
