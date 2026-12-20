"""Role: the statistical estimators, written directly in numpy/scipy. `naive` is the biased comparison on adaptive
logs; `wcls` / `wcls_multi` are the MRT estimators of the proximal excursion effect (Eq. 1); `dr_value` / `ipw_value`
are one-step off-policy values. All return participant-clustered standard errors and t intervals.

All variances are cluster-robust by participant (independent units). Confidence intervals use t critical values,
as recommended for small-N MRTs (Boruvka et al. 2018; Liao et al. 2016).

Paper mapping: `wcls` / `wcls_multi` estimate the proximal excursion effect (Eq. 1).

naive        OLS of Y_{t+1} on [1, A_t] (and optionally on observed state) in the adaptive logs.
wcls         Weighted and centred least squares (Boruvka, Almirall, Witkiewitz & Murphy 2018, JASA 113:1112):
               Y = g(H)'alpha + (A - pt(S)) f(S)'beta + e,  weights W = (pt/p)^A ((1-pt)/(1-p))^(1-A)
             with known randomisation probabilities p and a constant reference probability pt. beta is the
             causal excursion effect (marginal if f = 1; moderated by S otherwise). Sandwich variance with the
             Mancl-DeRouen (2001) small-sample correction; t with N - dim(g) - dim(f) degrees of freedom.
dr_value     Doubly robust one-step value of a static target policy pi (here: "fixed", A = 0) from MRT logs:
               psi_t = mu(H_t, pi) + 1{A_t = pi} / P(A_t = pi | H_t) * (Y - mu(H_t, A_t))
             with mu a linear outcome model fitted on the same logs. It estimates the mean proximal outcome if
             pi were used AT ONE decision point, with the history the MRT produced. It does NOT estimate the
             long-run value of running pi for six weeks (carry-over, reliance, co-adaptation); see docs/SIMULATION.md.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class Est:
    est: np.ndarray
    se: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    df: int


def _cluster_sandwich(X: np.ndarray, w: np.ndarray, resid: np.ndarray, cluster: np.ndarray,
                      bread_inv: np.ndarray, small_sample: bool) -> np.ndarray:
    """Participant-clustered sandwich covariance (optionally with the Mancl-DeRouen correction)."""
    meat = np.zeros((X.shape[1], X.shape[1]))
    for c in np.unique(cluster):
        m = cluster == c
        Xi, wi, ei = X[m], w[m], resid[m]
        if small_sample:   # Mancl & DeRouen: e_i <- (I - H_ii)^-1 e_i
            Hii = (Xi * wi[:, None]) @ bread_inv @ Xi.T
            Hii = Hii.T                        # H_ii = X_i B^-1 X_i' W_i
            ei = np.linalg.solve(np.eye(len(ei)) - Hii, ei)
        u = Xi.T @ (wi * ei)
        meat += np.outer(u, u)
    return bread_inv @ meat @ bread_inv


def _fit(X: np.ndarray, y: np.ndarray, w: np.ndarray, cluster: np.ndarray, idx: np.ndarray, n_params_df: int,
         small_sample: bool = True, level: float = 0.95) -> Est:
    """Weighted least squares with clustered sandwich variance and t intervals for the coefficients `idx`."""
    Xw = X * w[:, None]
    bread = X.T @ Xw
    bread_inv = np.linalg.inv(bread)
    theta = bread_inv @ (Xw.T @ y)
    resid = y - X @ theta
    V = _cluster_sandwich(X, w, resid, cluster, bread_inv, small_sample)
    n_cl = len(np.unique(cluster))
    df = max(1, n_cl - n_params_df)
    q = stats.t.ppf(0.5 + level / 2, df)
    est = theta[idx]
    se = np.sqrt(np.diag(V)[idx])
    return Est(est, se, est - q * se, est + q * se, df)


def naive(y: np.ndarray, A: np.ndarray, cluster: np.ndarray, controls: np.ndarray | None = None) -> Est:
    """Naive OLS of the outcome on the treatment indicator (optionally plus observed state); no weighting."""
    cols = [np.ones_like(y), A] + ([] if controls is None else [controls[:, k] for k in range(controls.shape[1])])
    X = np.column_stack(cols)
    return _fit(X, y, np.ones_like(y), cluster, np.array([1]), n_params_df=1, small_sample=False)


def wcls(y: np.ndarray, A: np.ndarray, p: np.ndarray, cluster: np.ndarray, G: np.ndarray, F: np.ndarray,
         p_tilde: float) -> Est:
    """Weighted and centred least squares: proximal excursion effect beta (paper Eq. 1).

    G: control features (incl. intercept); F: moderator features (incl. intercept)."""
    if np.any((p <= 0) | (p >= 1)):
        raise ValueError("WCLS needs 0 < p < 1 (positivity)")
    w = np.where(A == 1, p_tilde / p, (1 - p_tilde) / (1 - p))
    X = np.column_stack([G, (A - p_tilde)[:, None] * F])
    idx = np.arange(G.shape[1], G.shape[1] + F.shape[1])
    return _fit(X, y, w, cluster, idx, n_params_df=G.shape[1] + F.shape[1], small_sample=True)


def dr_value(y: np.ndarray, A: np.ndarray, p: np.ndarray, cluster: np.ndarray, G: np.ndarray, target_a: int = 0,
             level: float = 0.95) -> Est:
    """Doubly robust one-step value of the static policy A = target_a (see module docstring)."""
    X = np.column_stack([G, A[:, None] * G])
    theta = np.linalg.lstsq(X, y, rcond=None)[0]
    Xt = np.column_stack([G, target_a * G])
    mu_t = Xt @ theta
    mu_obs = X @ theta
    p_t = p if target_a == 1 else 1 - p
    psi = mu_t + (target_a == A) / p_t * (y - mu_obs)
    ids = np.unique(cluster)
    per = np.array([psi[cluster == c].mean() for c in ids])
    n = len(ids)
    est = per.mean()
    se = per.std(ddof=1) / np.sqrt(n)
    q = stats.t.ppf(0.5 + level / 2, n - 1)
    return Est(np.array([est]), np.array([se]), np.array([est - q * se]), np.array([est + q * se]), n - 1)


def ipw_value(y: np.ndarray, A: np.ndarray, p: np.ndarray, cluster: np.ndarray, target_a: int = 0) -> float:
    """Self-normalised (Hajek) inverse-probability-weighted one-step value of the static policy A = target_a."""
    p_t = p if target_a == 1 else 1 - p
    w = (target_a == A) / p_t
    return float(np.sum(w * y) / np.sum(w))     # Hajek (self-normalised)


def wcls_multi(y: np.ndarray, D: np.ndarray, P: np.ndarray, p_ref: np.ndarray, cluster: np.ndarray, G: np.ndarray,
               F: np.ndarray, p_tilde: np.ndarray, p_tilde_ref: float) -> Est:
    """Multinomial WCLS (paper Eq. 1, three policies): causal excursion effects of K treatment levels versus a reference level.

        Y = g(H)'alpha + sum_k (D_k - pt_k) f(S)' beta_k + e,   W = pt_{A} / p_t(A | H)

    D: (n, K) indicators of the non-reference levels; P: (n, K) their randomisation probabilities; p_ref: (n,)
    probability of the reference level; p_tilde: (K,) constant reference distribution for the non-reference
    levels, p_tilde_ref for the reference. Weighting makes A independent of H with distribution pt, so beta_k is
    the effect of level k versus the reference, averaged over the MRT's state distribution (Boruvka et al. 2018,
    extended to categorical treatments as in Shi, Wu & Dempsey 2023). Same sandwich (Mancl-DeRouen) and t df rule
    as `wcls`. Returns the stacked coefficients [beta_1; beta_2; ...] (each of length dim(f))."""
    K = D.shape[1]
    if np.any(P <= 0) or np.any(p_ref <= 0):
        raise ValueError("multinomial WCLS needs every level to have probability > 0 (positivity)")
    is_ref = D.sum(axis=1) == 0
    p_obs = np.where(is_ref, p_ref, (D * P).sum(axis=1))
    pt_obs = np.where(is_ref, p_tilde_ref, D @ p_tilde)
    w = pt_obs / p_obs
    blocks = [(D[:, k] - p_tilde[k])[:, None] * F for k in range(K)]
    X = np.column_stack([G, *blocks])
    idx = np.arange(G.shape[1], G.shape[1] + K * F.shape[1])
    return _fit(X, y, w, cluster, idx, n_params_df=G.shape[1] + K * F.shape[1], small_sample=True)
