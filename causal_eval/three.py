"""Role: the three-policy MRT study (adaptive / fixed / reversed): true contrasts, one Monte Carlo replicate with
the multinomial WCLS (Eq. 1 for three policies), and the N needed for 80 % power.

Policies (model.POLICIES3) are randomised per block at the configured probabilities 0.4 / 0.4 / 0.2
(adaptive / fixed / reversed), clipped to [0.1, 0.9]. Two pre-specified contrasts,
both against `fixed`:
    adaptive_vs_fixed   E[Y(adaptive) - Y(fixed) | S]
    reversed_vs_fixed   E[Y(reversed) - Y(fixed) | S]
estimated with the multinomial WCLS (estimators.wcls_multi), marginally and moderated by POI and by FMA-UE stratum.
The naive comparison (OLS of next-block effort on 1{adaptive} in deterministic, state-contingent observational logs:
regime obs3) is kept for adaptive vs fixed.

`fixed` is DOSE-MATCHED: its constant assistance equals the adaptive policy's mean assistance
(model.calibrate_fixed_assist), so adaptive vs fixed is about adaptation (when help is given), not about how much.
reversed has mean assistance 1 - (adaptive's mean), so reversed vs fixed mixes direction and a small dose
difference. Simulated data are analysed through the export format, like the binary study.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from causal_eval.analysis import P_TILDE, controls, moderators  # noqa: F401  (P_TILDE kept for symmetry)
from causal_eval.estimators import naive, wcls_multi
from causal_eval.export_format import sim_to_export, to_analysis, to_analysis3
from causal_eval.model import POLICIES3, ModelParams, clip_probabilities, simulate

CONTRASTS = ("adaptive_vs_fixed", "reversed_vs_fixed")
ACTIONS = ("adaptive", "reversed")          # non-reference levels, in this order
MODS = {"marginal": ["effect"], "poi": ["effect_at_poi_center", "slope_per_poi"],
        "stratum": ["effect_FMA>=30", "effect_FMA<30"]}


def p_tilde(p: ModelParams) -> tuple[np.ndarray, float]:
    """Clipped randomisation probabilities: ([adaptive, reversed], fixed) = WCLS centring probabilities."""
    q, _ = clip_probabilities(dict(zip(POLICIES3, p.three_probs, strict=False)), *p.p_clip)
    return np.array([q["adaptive"], q["reversed"]]), float(q["fixed"])


def _flat3(sim) -> dict:
    """Simulation-internal arrays for truths (first block of each participant dropped, as in the analysis)."""
    n, T = sim.y.shape
    keep = np.tile(np.arange(T) > 0, n)
    yp = sim.y_pol.reshape(-1, 3)[keep]
    P = sim.p3.reshape(-1, 3)[keep]
    return {"tau_a": yp[:, 0] - yp[:, 1], "tau_r": yp[:, 2] - yp[:, 1], "poi": sim.poi.ravel()[keep],
            "severe": np.repeat(sim.severe.astype(float), T)[keep], "avail": (P > 0).all(axis=1),
            "y": np.zeros(int(keep.sum()))}


def truth3(p: ModelParams, n_big: int, seed: int) -> dict[str, float]:
    """Projection of each true per-decision contrast on f(S) under the MRT3 distribution (constant pt)."""
    d = _flat3(simulate("mrt3", n_big, seed, p))
    d = {k: (v[d["avail"]] if isinstance(v, np.ndarray) and v.shape[:1] == d["avail"].shape else v) for k, v in d.items()}
    out = {}
    for c, tau in (("adaptive_vs_fixed", d["tau_a"]), ("reversed_vs_fixed", d["tau_r"])):
        for mod, labs in MODS.items():
            F = moderators(d, mod, p.poi_center)
            beta = np.linalg.lstsq(F, tau, rcond=None)[0]
            for lab, b in zip(labs, beta, strict=False):
                out[f"{c}/{mod}/{lab}"] = float(b)
    obs = simulate("obs3", n_big // 4, seed + 1, p)
    tau_obs = (obs.y_pol[..., 0] - obs.y_pol[..., 1])[:, 1:]
    out["obs3_visited/adaptive_vs_fixed"] = float(tau_obs.mean())
    return out


def one_rep3(p: ModelParams, n: int, seed: int, truth: dict) -> list[dict]:
    """One Monte Carlo replicate of the three-policy study: multinomial WCLS (Eq. 1) and naive comparators."""
    rows = []
    pt, pt_ref = p_tilde(p)
    d = to_analysis3(sim_to_export(simulate("mrt3", n, seed, p))["decision_points"], ACTIONS, "fixed")
    G = controls(d)
    for mod, labs in MODS.items():
        F = moderators(d, mod, p.poi_center)
        if mod == "stratum" and (F.sum(axis=0) == 0).any():
            continue
        e = wcls_multi(d["y"], d["D"], d["P"], d["p_ref"], d["cluster"], G, F, pt, pt_ref)
        for ci, c in enumerate(CONTRASTS):
            for li, lab in enumerate(labs):
                k = ci * len(labs) + li
                key = f"{c}/{mod}/{lab}"
                rows.append(dict(N=n, seed=seed, estimator="WCLS (MRT logs)", estimand=key, truth=truth[key],
                                 est=e.est[k], se=e.se[k], lo=e.lo[k], hi=e.hi[k]))
    o = to_analysis(sim_to_export(simulate("obs3", n, seed, p))["decision_points"], "adaptive",
                    require_randomized=False)
    key = "adaptive_vs_fixed/marginal/effect"
    for name, ctl in (("naive OLS (observational logs)", None),
                      ("naive OLS + observed state (observational logs)", controls(o)[:, 1:])):
        if len(np.unique(o["A"])) < 2:
            continue
        e = naive(o["y"], o["A"], o["cluster"], controls=ctl)
        rows.append(dict(N=n, seed=seed, estimator=name, estimand=key, truth=truth[key],
                         est=e.est[0], se=e.se[0], lo=e.lo[0], hi=e.hi[0]))
    return rows


def n_for_power(summary: list[dict], estimand: str, target: float = 0.8) -> dict:
    """Smallest simulated N reaching `target` power; otherwise an extrapolation from the largest N with
    SE ~ 1/sqrt(N): N* = N_max * ((z_0.975 + z_target) * SE(N_max) / |truth|)^2 (normal approximation)."""
    rows = sorted((r for r in summary if r["estimator"].startswith("WCLS") and r["estimand"] == estimand),
                  key=lambda r: r["N"])
    if not rows:
        return {"estimand": estimand, "n": None, "method": "no data"}
    hit = [r for r in rows if r["power"] >= target]
    if hit:
        return {"estimand": estimand, "n": hit[0]["N"], "method": "simulated", "power_at_n": hit[0]["power"],
                "truth": rows[0]["truth"]}
    last = rows[-1]
    truth = abs(last["truth"])
    if truth == 0:
        return {"estimand": estimand, "n": float("inf"), "method": "true effect is 0"}
    z = stats.norm.ppf(0.975) + stats.norm.ppf(target)
    n_star = last["N"] * (z * last["mean_se"] / truth) ** 2
    return {"estimand": estimand, "n": float(n_star), "method": f"extrapolated from N = {last['N']}",
            "power_at_max_n": last["power"], "truth": last["truth"]}
