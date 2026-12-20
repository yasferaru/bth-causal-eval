"""Role: the mixed model behind the distal analysis (the Arm A vs Arm B contrast, Eq. 2). A small random-intercept
REML fit in numpy/scipy so that no statsmodels install is needed; `distal.lmm_by_arm` calls `fit_lmm` and reads
arm contrasts at each follow-up.

    y_ij = x_ij' beta + b_i + e_ij,   b_i ~ N(0, tau^2),   e_ij ~ N(0, sigma^2)

V_i = sigma^2 (I + lambda J), lambda = tau^2 / sigma^2. For fixed lambda the GLS estimate and sigma^2 have closed
forms (V_i^-1 = (I - lambda/(1 + lambda m_i) J) / sigma^2); the REML log-likelihood is profiled over lambda >= 0
by 1-D bounded optimisation. Unbalanced data (missing follow-ups, MAR) are handled.

Inference: Cov(beta) = (X' V^-1 X)^-1; t intervals with "between-within" degrees of freedom
(number of participants - number of between-participant fixed effects), a conservative simple choice.
VALIDATE against R lme4 / lmerTest (Kenward-Roger) before analysing real trial data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats


@dataclass
class LMMFit:
    beta: np.ndarray
    cov: np.ndarray
    sigma2: float
    tau2: float
    df: int
    names: list[str]

    def contrast(self, L: np.ndarray, level: float = 0.95) -> tuple[float, float, float, float, float]:
        """(estimate, se, lo, hi, p) for L' beta."""
        est = float(L @ self.beta)
        se = float(np.sqrt(L @ self.cov @ L))
        q = stats.t.ppf(0.5 + level / 2, self.df)
        p = float(2 * stats.t.sf(abs(est / se), self.df)) if se > 0 else float("nan")
        return est, se, est - q * se, est + q * se, p


def _groups(cluster: np.ndarray) -> list[np.ndarray]:
    return [np.flatnonzero(cluster == c) for c in np.unique(cluster)]


def _gls(X: np.ndarray, y: np.ndarray, groups: list[np.ndarray], lam: float) -> tuple:
    """X' Vt^-1 X, X' Vt^-1 y, y' Vt^-1 y and log|Vt| for Vt = V / sigma^2."""
    p = X.shape[1]
    XtVX, XtVy, yVy, logdet = np.zeros((p, p)), np.zeros(p), 0.0, 0.0
    for g in groups:
        Xi, yi, m = X[g], y[g], len(g)
        c = lam / (1.0 + lam * m)
        sx, sy = Xi.sum(axis=0), yi.sum()
        XtVX += Xi.T @ Xi - c * np.outer(sx, sx)
        XtVy += Xi.T @ yi - c * sx * sy
        yVy += yi @ yi - c * sy * sy
        logdet += np.log1p(lam * m)
    return XtVX, XtVy, yVy, logdet


def fit_lmm(y: np.ndarray, X: np.ndarray, cluster: np.ndarray, names: list[str], n_between: int) -> LMMFit:
    """REML fit of the random-intercept model (used for the distal arm contrasts, paper Eq. 2)."""
    groups = _groups(cluster)
    n, p = X.shape

    def neg_reml(log_lam: float) -> float:
        lam = np.exp(log_lam)
        A, b, yVy, logdet = _gls(X, y, groups, lam)
        beta = np.linalg.solve(A, b)
        rss = yVy - b @ beta
        s2 = rss / (n - p)
        _, logdetA = np.linalg.slogdet(A / s2)
        return 0.5 * ((n - p) * np.log(s2) + logdet + logdetA)

    res = optimize.minimize_scalar(neg_reml, bounds=(-12.0, 8.0), method="bounded")
    lam = float(np.exp(res.x))
    A, b, yVy, _ = _gls(X, y, groups, lam)
    beta = np.linalg.solve(A, b)
    s2 = float((yVy - b @ beta) / (n - p))
    cov = s2 * np.linalg.inv(A)
    df = max(1, len(groups) - n_between)
    return LMMFit(beta, cov, s2, lam * s2, df, names)
