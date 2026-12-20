"""Role: the binary-treatment Monte Carlo study. `compute_truth` finds the true proximal effects from big simulations
(potential outcomes are known), `one_rep` simulates one small trial and estimates the effect with WCLS (Eq. 1) and
with naive / off-policy comparators, and `summarise` turns replicate rows into bias, RMSE, coverage and power."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from causal_eval.estimators import dr_value, ipw_value, naive, wcls
from causal_eval.export_format import SIM_ACTIONS, sim_to_export, to_analysis
from causal_eval.model import ModelParams, SimResult, simulate

P_TILDE = 0.5   # reference probability for WCLS centring (constant -> marginal-over-states estimand)


def exported(sim: SimResult, require_randomized: bool = True) -> dict[str, np.ndarray]:
    """Simulated trial -> export format -> analysis arrays: the SAME path a real export takes
    (export_format.to_analysis). Drops each participant's first block (no previous outcome), as for real data."""
    return to_analysis(sim_to_export(sim)["decision_points"], treatment=SIM_ACTIONS[0],
                       require_randomized=require_randomized)


def flat(sim: SimResult, drop_first: bool = False) -> dict[str, np.ndarray]:
    """Simulation-internal arrays, including the true effect tau and Y(0) (used for truths and tests).
    drop_first=True keeps the same rows as `exported` (first block of each participant removed)."""
    n, T = sim.y.shape
    S = sim.session.max() + 1
    d = {
        "y": sim.y.ravel(), "A": sim.A.ravel(), "p": sim.p.ravel(), "poi": sim.poi.ravel(),
        "tau": sim.tau.ravel(), "y0": sim.y0.ravel(), "e_prev": sim.e_prev.ravel(),
        "session": np.tile(sim.session, n) / S, "severe": np.repeat(sim.severe.astype(float), T),
        "cluster": np.repeat(np.arange(n), T),
    }
    if drop_first:
        keep = np.tile(np.arange(T) > 0, n)
        return {k: v[keep] for k, v in d.items()}
    return d


def controls(d: dict) -> np.ndarray:
    """g(H): intercept, POI, previous effort, session (scaled), severe. Constant columns (e.g. every participant
    of a small trial in one stratum) are dropped so the design stays full rank."""
    cols = [d["poi"], d["e_prev"], d["session"], d["severe"]]
    return np.column_stack([np.ones_like(d["y"])] + [c for c in cols if np.ptp(c) > 0])


def moderators(d: dict, which: str, poi_center: float) -> np.ndarray:
    """f(S): moderator design matrix for the excursion effect: 'marginal', 'poi' or 'stratum'."""
    one = np.ones_like(d["y"])
    if which == "marginal":
        return one[:, None]
    if which == "poi":
        return np.column_stack([one, d["poi"] - poi_center])
    if which == "stratum":   # two indicators -> one coefficient per stratum
        return np.column_stack([1 - d["severe"], d["severe"]])
    raise ValueError(which)


# Estimand names: (moderation, coefficient label)
ESTIMANDS = [("marginal", "effect"), ("poi", "effect_at_poi_center"), ("poi", "slope_per_poi"),
             ("stratum", "effect_FMA>=30"), ("stratum", "effect_FMA<30")]


@dataclass(frozen=True)
class Truth:
    wcls: dict[str, float]          # "marginal/effect" -> value
    naive_regime_avg_tau: float     # mean true effect over the states the adaptive policy visited
    ope_one_step: float             # E[Y_t(fixed)] at MRT histories (the DR estimand)
    ope_long_run: float             # mean proximal outcome when "fixed" runs for the whole trial (regime c)
    adaptive_dose: float
    mc_note: str


def compute_truth(p: ModelParams, n_big: int, seed: int) -> Truth:
    """True proximal excursion effects (Eq. 1 targets) and off-policy truths from large simulations."""
    mrt = flat(simulate("mrt", n_big, seed, p), drop_first=True)    # same rows the estimators use
    tw = {}
    for mod in ("marginal", "poi", "stratum"):
        F = moderators(mrt, mod, p.poi_center)
        beta = np.linalg.lstsq(F, mrt["tau"], rcond=None)[0]       # projection of tau on f(S) (constant pt)
        labels = [lab for m, lab in ESTIMANDS if m == mod]
        for lab, b in zip(labels, beta, strict=False):
            tw[f"{mod}/{lab}"] = float(b)
    ad = simulate("adaptive", n_big, seed + 1, p)
    fx = simulate("fixed", n_big, seed + 2, p)
    return Truth(wcls=tw, naive_regime_avg_tau=float(ad.tau[:, 1:].mean()), ope_one_step=float(mrt["y0"].mean()),
                 ope_long_run=float(fx.y[:, 1:].mean()), adaptive_dose=float(ad.A.mean()),
                 mc_note=f"truths from one simulation of {n_big} participants per regime (seed {seed})")


def one_rep(p: ModelParams, n: int, seed: int, truth: Truth, wcls_only: bool = False) -> list[dict]:
    """One Monte Carlo replicate: Eq. 1 estimates (WCLS) plus naive and off-policy comparators, as result rows."""
    rows = []
    mrt = exported(simulate("mrt", n, seed, p))        # simulated trial, analysed through the export format
    G = controls(mrt)
    for mod in ("marginal", "poi", "stratum"):
        if wcls_only and mod == "poi":
            continue                                            # power-only runs: marginal + strata
        F = moderators(mrt, mod, p.poi_center)
        if mod == "stratum" and (F[:, 0].sum() == 0 or F[:, 1].sum() == 0):
            continue                                            # a stratum is empty in this small trial
        e = wcls(mrt["y"], mrt["A"], mrt["p"], mrt["cluster"], G, F, P_TILDE)
        labels = [lab for m, lab in ESTIMANDS if m == mod]
        for k, lab in enumerate(labels):
            key = f"{mod}/{lab}"
            rows.append(dict(N=n, seed=seed, estimator="WCLS (MRT logs)", estimand=key, truth=truth.wcls[key],
                             est=e.est[k], se=e.se[k], lo=e.lo[k], hi=e.hi[k]))
    if wcls_only:
        return rows
    ad = exported(simulate("adaptive", n, seed, p), require_randomized=False)
    e = naive(ad["y"], ad["A"], ad["cluster"])
    rows.append(dict(N=n, seed=seed, estimator="naive OLS (adaptive logs)", estimand="marginal/effect",
                     truth=truth.wcls["marginal/effect"], est=e.est[0], se=e.se[0], lo=e.lo[0], hi=e.hi[0]))
    e = naive(ad["y"], ad["A"], ad["cluster"], controls=controls(ad)[:, 1:])
    rows.append(dict(N=n, seed=seed, estimator="naive OLS + observed state (adaptive logs)",
                     estimand="marginal/effect", truth=truth.wcls["marginal/effect"],
                     est=e.est[0], se=e.se[0], lo=e.lo[0], hi=e.hi[0]))
    e = dr_value(mrt["y"], mrt["A"], mrt["p"], mrt["cluster"], G, target_a=0)
    for key, tv in (("fixed_value/one_step", truth.ope_one_step), ("fixed_value/long_run", truth.ope_long_run)):
        rows.append(dict(N=n, seed=seed, estimator="DR off-policy (MRT logs)", estimand=key, truth=tv,
                         est=e.est[0], se=e.se[0], lo=e.lo[0], hi=e.hi[0]))
    ipw = ipw_value(mrt["y"], mrt["A"], mrt["p"], mrt["cluster"], 0)
    rows.append(dict(N=n, seed=seed, estimator="IPW off-policy (MRT logs)", estimand="fixed_value/one_step",
                     truth=truth.ope_one_step, est=ipw, se=np.nan, lo=np.nan, hi=np.nan))
    return rows


def summarise(rows: list[dict]) -> list[dict]:
    """Aggregate replicate rows per (estimator, estimand, N): bias, RMSE, SD, coverage, power."""
    import itertools
    key = lambda r: (r["estimator"], r["estimand"], r["N"])  # noqa: E731
    out = []
    for (est_name, estimand, n), grp in itertools.groupby(sorted(rows, key=key), key=key):
        g = list(grp)
        est = np.array([r["est"] for r in g])
        truth = g[0]["truth"]
        lo = np.array([r["lo"] for r in g])
        hi = np.array([r["hi"] for r in g])
        se = np.array([r["se"] for r in g])
        has_ci = not np.all(np.isnan(lo))
        out.append(dict(
            estimator=est_name, estimand=estimand, N=n, reps=len(g), truth=truth,
            mean_est=float(est.mean()), bias=float(est.mean() - truth),
            rmse=float(np.sqrt(np.mean((est - truth) ** 2))), emp_sd=float(est.std(ddof=1)),
            mean_se=float(np.nanmean(se)) if has_ci else np.nan,
            coverage=float(np.mean((lo <= truth) & (truth <= hi))) if has_ci else np.nan,
            power=float(np.mean((lo > 0) | (hi < 0))) if has_ci else np.nan,
            q025=float(np.quantile(est, 0.025)), q975=float(np.quantile(est, 0.975)),
            mc_se_bias=float(est.std(ddof=1) / np.sqrt(len(g)))))
    return out
