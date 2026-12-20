"""Role: the data-generating model. One simulated participant is a sequence of 180 decision blocks (6 weeks x 3
sessions x 10 blocks); `simulate(regime, n, seed, params)` runs a cohort under one assignment regime (adaptive,
randomised MRT, fixed, fixed dose-matched, or the three-policy regimes) and returns outcomes, true effects and
potential outcomes. `ModelParams` holds every (illustrative) parameter.

EVERY PARAMETER IN `ModelParams` IS ILLUSTRATIVE: chosen by hand to make the mechanisms visible at plausible
orders of magnitude, NOT estimated from patient data. Nothing simulated here is evidence about real patients.

Building blocks (causal_eval._core):
  * severity draw                 draw_severity                                (Beta(2, 2), a guess)
  * recovery subgroups + curve    RECOVERY_SUBGROUPS / subgroup_probs / fm_spontaneous
                                  (van der Vliet et al. 2020 mixture; values to be verified)
  * training increment            fm_increment: dFM = eta * dose / (dose + dose_half)
  * named random streams          stream
POI and effort are block-level reduced forms (documented below), not a physiological session model.

Units: one decision point per block. 6 weeks x 3 sessions x 10 blocks = 180 decision points per participant.

Treatment A_t (binary): 1 = "high assistance" block, 0 = standard block. High assistance = low stiffness K
(2.5 Nm/rad) and standard = nominal K (5.0). Under a physical impedance law the sign could be the other way
round; the causal argument here does not depend on it, because A is defined as "more help", whatever K implements
it (for the three-policy regimes the direction is the `k_direction` parameter).

Model per participant i, session s, block j (t indexes blocks):
  capacity     C_t = min(66, FM_spont(weeks since onset) + G_s) / 66
               G_s += fm_increment(dose_s, eta_i, dose_half), dose_s = reps_per_block * sum_j E_t (voluntary reps)
  bad day      D_s ~ Bernoulli(p_bad), one draw per session                      (THE CONFOUNDER)
  POI          POI_t = sigmoid(a0 + a_ch*challenge_j - a_cap*C_t + a_eff*(E_{t-1} - 0.5) + a_bad*D_s + noise)
               measured BEFORE the decision; challenge ramps up within a session
  effort       E_t(a) = e0_i + b_cap*C_t - delta_bad*D_s - L_i - lam*R_t*(1 - a) + ar*(E_{t-1} - e0_i)
                        + a * tau_t + eps_t
               tau_t = -slack_i + gamma*(POI_t - poi_center)          (true proximal effect of assistance)
               slack_i ~ Normal(slack mean of the stratum, slack_sd)  (severity heterogeneity)
               The lam*R*(1-a) term: unassisted effort falls with reliance R, so tau also contains +lam*R_t
  reliance     R_{t+1} = R_t + rho_rel*(A_t - R_t)                    (dependence: dose-driven)
  contingency  L_{s+1} = (1 - l_decay)*L_s + kappa_i*c_s              (co-adaptation: patient learns that low
               c_s = share of blocks in session s where assistance was   effort is followed by help)
                     triggered by low previous effort (adaptive policy only)
  probe        P0 = C*E(0), P1 = C*E(1) + h_assist*(1 - C)            (expected, noise-free; Fig 4)
Proximal outcome Y_{t+1} := E_t, the voluntary effort in the block that follows decision t.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from causal_eval._core import (
    FM_MAX,
    RECOVERY_SUBGROUPS,
    draw_severity,
    fm_increment,
    fm_spontaneous,
    stream,
    subgroup_probs,
)

REGIMES = ("adaptive", "mrt", "fixed", "fixed_dose_matched")
# Three-policy MRT. Policy index: 0 adaptive, 1 fixed, 2 reversed (order of POLICIES3).
POLICIES3 = ("adaptive", "fixed", "reversed")
REGIMES3 = ("mrt3", "obs3", "adaptive3")


def clip_probabilities(p: dict[str, float], lo: float, hi: float) -> tuple[dict[str, float], bool]:
    """Clip randomisation probabilities: project onto [lo, hi] with sum 1, raising low entries first, then lowering high ones, the rest shared in
    proportion. Infeasible (e.g. one action) -> renormalised input and False."""
    total = sum(p.values())
    base = {a: v / total for a, v in p.items()}
    n = len(base)
    if n * lo > 1 + 1e-12 or n * hi < 1 - 1e-12:
        return base, False
    fixed: dict[str, float] = {}
    while True:
        free = [a for a in base if a not in fixed]
        mass = 1.0 - sum(fixed.values())
        sfree = sum(base[a] for a in free)
        q = {a: (base[a] * mass / sfree if sfree > 0 else mass / len(free)) for a in free}
        low = [a for a in free if q[a] < lo - 1e-12]
        if low:
            fixed.update({a: lo for a in low})
            continue
        high = [a for a in free if q[a] > hi + 1e-12]
        if high:
            fixed.update({a: hi for a in high})
            continue
        out = {**q, **fixed}
        return {a: out[a] for a in base}, True


@dataclass(frozen=True)
class ModelParams:
    """All ILLUSTRATIVE (hand-chosen, not fitted)."""
    # schedule
    n_weeks: int = 6
    sessions_per_week: int = 3
    blocks_per_session: int = 10
    # capacity / recovery
    onset_offset_weeks: tuple[float, float] = (2.0, 8.0)     # weeks from stroke to trial start
    fm0_noise_sd: float = 5.0
    subgroup_slope: float = 4.0
    eta: tuple[float, float] = (0.1, 0.6)                    # FM points per session at saturation
    dose_half: float = 100.0                                 # voluntary reps for half the max increment
    reps_per_block: float = 20.0
    fma_cutoff: float = 30.0                                 # stratum: FMA-UE < 30 = "severe"
    # effort
    e0_mean: float = 0.55
    e0_sd: float = 0.08
    b_cap: float = 0.25
    slack_mean_mild: float = 0.08                            # FMA-UE >= 30: assistance lowers effort more
    slack_mean_severe: float = 0.01                          # FMA-UE < 30: little slacking
    slack_sd: float = 0.03
    gamma: float = 0.10                                      # assistance hurts effort less when overloaded
    poi_center: float = 0.5
    lam: float = 0.10                                        # reliance penalty on unassisted effort
    rho_rel: float = 0.05
    delta_bad: float = 0.10                                  # bad day lowers effort
    p_bad: float = 0.25
    ar: float = 0.30
    effort_noise_sd: float = 0.08
    kappa: tuple[float, float] = (0.0, 0.10)                 # contingency learning per session
    l_decay: float = 0.10
    # POI
    a0: float = -0.6
    a_ch: float = 2.0
    a_cap: float = 1.0
    a_eff: float = 1.5
    a_bad: float = 1.2
    poi_noise_sd: float = 0.5
    challenge: tuple[float, float] = (0.2, 0.8)              # linear ramp over the blocks of a session
    # policies
    poi_threshold: float = 0.6                               # POI threshold for "overload"
    effort_threshold: float = 0.45                           # adaptive: assist after a low-effort block
    mrt_p_high_poi: float = 0.7
    mrt_p_low_poi: float = 0.3
    p_clip: tuple[float, float] = (0.1, 0.9)
    # probe performance
    h_assist: float = 0.2
    # POI validity (sensitivity analysis). Participants with beta-blockers / autonomic dysfunction get a
    # blunted, noisier MEASURED POI; the latent load that drives the true effect is unchanged. 0 = off (main study).
    autonomic_prevalence: float = 0.0
    autonomic_poi_gain: float = 0.3          # measured POI responds with 30 % of the normal gain
    autonomic_poi_noise_mult: float = 2.5    # and 2.5x the noise
    # --- three-policy MRT; none of these change the binary model ---
    # K direction (unresolved: it depends on the actuator's impedance law). Policies set K: adaptive K = 5 - 2.5 POI,
    # reversed K = 2.5 + 2.5 POI, fixed K constant. How K maps to assistance:
    #   "gt"       design-document reading: lower K = MORE assistance (K 2.5 = "full assist"); assistance = (5 - K) / 2.5
    #   "physical" impedance law: lower K = LESS corrective torque; assistance = (K - 2.5) / 2.5
    # Default "gt" is the convention the binary model already uses (A = 1 = low K = high assistance).
    k_direction: str = "gt"
    three_probs: tuple[float, float, float] = (0.4, 0.4, 0.2)   # adaptive, fixed, reversed
    # Fixed policy's constant assistance. None = calibrate to the adaptive policy's mean assistance
    # (dose matching, see calibrate_fixed_assist); set it explicitly to study dose differences.
    fixed_assist: float | None = None
    # Safety-envelope rule (reversed removed while POI >= poi_threshold). Off by default here; when on,
    # the multinomial WCLS is fitted on decision points where all three policies were available.
    envelope3: bool = False

    @property
    def n_sessions(self) -> int:
        return self.n_weeks * self.sessions_per_week

    @property
    def n_blocks(self) -> int:
        return self.n_sessions * self.blocks_per_session

    def no_confounding(self) -> ModelParams:
        """Assignment independent of potential outcomes; effect homogeneous within person over time."""
        return replace(self, a_eff=0.0, a_bad=0.0, a_cap=0.0, delta_bad=0.0, effort_threshold=-1.0,
                       gamma=0.0, lam=0.0, kappa=(0.0, 0.0))

    def null_effect(self) -> ModelParams:
        """True proximal effect exactly 0 (confounding kept)."""
        return replace(self, slack_mean_mild=0.0, slack_mean_severe=0.0, slack_sd=0.0, gamma=0.0, lam=0.0)


@dataclass(frozen=True)
class Traits:
    severe: np.ndarray          # bool, FMA-UE < 30 at trial start
    fm0: np.ndarray
    r: np.ndarray
    tau_w: np.ndarray
    onset: np.ndarray
    eta: np.ndarray
    e0: np.ndarray
    slack: np.ndarray
    kappa: np.ndarray
    fm_start: np.ndarray
    autonomic: np.ndarray = None    # type: ignore[assignment]  # bool: beta-blocker / autonomic dysfunction


def draw_traits(seed: int, n: int, p: ModelParams) -> Traits:
    """Draw participant traits (severity, recovery subgroup, effort, slacking, ...); depends only on (seed, n)."""
    rng = stream(seed, "causal_eval", "traits")
    sev = np.array([draw_severity(rng) for _ in range(n)])
    k = np.array([rng.choice(len(RECOVERY_SUBGROUPS), p=subgroup_probs(s, p.subgroup_slope)) for s in sev])
    r = np.array([RECOVERY_SUBGROUPS[i][0] for i in k])
    tau = np.array([RECOVERY_SUBGROUPS[i][1] for i in k])
    fm0 = np.clip(FM_MAX * (1 - sev) + p.fm0_noise_sd * rng.standard_normal(n), 0.0, FM_MAX)
    onset = rng.uniform(*p.onset_offset_weeks, n)
    fm_start = np.array([fm_spontaneous(fm0[i], r[i], tau[i], onset[i]) for i in range(n)])
    severe = fm_start < p.fma_cutoff
    slack = np.where(severe, p.slack_mean_severe, p.slack_mean_mild) + p.slack_sd * rng.standard_normal(n)
    # separate stream: switching the scenario on never changes any other draw
    autonomic = stream(seed, "causal_eval", "autonomic").random(n) < p.autonomic_prevalence
    return Traits(severe=severe, fm0=fm0, r=r, tau_w=tau, onset=onset, autonomic=autonomic,
                  eta=np.exp(rng.uniform(math.log(p.eta[0]), math.log(p.eta[1]), n)),
                  e0=p.e0_mean + p.e0_sd * rng.standard_normal(n), slack=slack,
                  kappa=rng.uniform(*p.kappa, n), fm_start=fm_start)


@dataclass
class SimResult:
    """Arrays of shape (n, T) unless noted. Y is the proximal outcome of decision t (effort in block t)."""
    A: np.ndarray
    p: np.ndarray               # P(A_t = 1 | H_t) used by the regime (0/1 for deterministic regimes)
    poi: np.ndarray             # MEASURED POI (what the policy and the analysis see)
    y: np.ndarray
    y0: np.ndarray              # potential outcomes (same noise draw)
    y1: np.ndarray
    tau: np.ndarray
    e_prev: np.ndarray
    rel: np.ndarray
    cont: np.ndarray            # contingency state L
    cap: np.ndarray
    bad: np.ndarray
    session: np.ndarray         # (T,)
    block: np.ndarray           # (T,)
    severe: np.ndarray          # (n,)
    probe_p0: np.ndarray        # (n, n_sessions) expected unassisted performance at session end
    probe_p1: np.ndarray        # (n, n_sessions) expected assisted performance at session end
    perf_triggered: np.ndarray  # (n, T) assistance caused by low previous effort
    load: np.ndarray            # (n, T) latent load (== poi unless the participant is autonomic-flagged)
    # three-policy regimes only; None for the binary regimes
    pi: np.ndarray = field(repr=False, default=None)      # type: ignore[assignment]  # (n, T) policy index
    p3: np.ndarray = field(repr=False, default=None)      # type: ignore[assignment]  # (n, T, 3) P(policy)
    y_pol: np.ndarray = field(repr=False, default=None)   # type: ignore[assignment]  # (n, T, 3) potential outcomes
    assist: np.ndarray = field(repr=False, default=None)  # type: ignore[assignment]  # (n, T) assistance level
    traits: Traits = field(repr=False, default=None)  # type: ignore[assignment]
    gain_final: np.ndarray = field(repr=False, default=None)  # type: ignore[assignment]  # training gain G, FM points


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def simulate(regime: str, n: int, seed: int, p: ModelParams = ModelParams(),
             dose_fraction: float = 0.5) -> SimResult:
    """One trial of `n` participants under `regime`. Traits depend only on (seed, n) -> shared across regimes."""
    if regime not in REGIMES + REGIMES3:
        raise ValueError(regime)
    three = regime in REGIMES3
    if three and p.fixed_assist is None:
        raise ValueError("three-policy regimes need p.fixed_assist (use calibrate_fixed_assist)")
    if three and p.k_direction not in ("gt", "physical"):
        raise ValueError("k_direction must be 'gt' or 'physical'")
    probs3, _ = clip_probabilities(dict(zip(POLICIES3, p.three_probs, strict=False)), *p.p_clip) if three else ({}, True)
    pi_out = np.zeros((n, p.n_blocks), dtype=int) if three else None
    p3_out = np.zeros((n, p.n_blocks, 3)) if three else None
    ypol_out = np.zeros((n, p.n_blocks, 3)) if three else None
    tr = draw_traits(seed, n, p)
    rng_noise = stream(seed, "causal_eval", "noise")          # same outcome / POI noise in every regime
    rng_bad = stream(seed, "causal_eval", "bad_day")
    rng_pol = stream(seed, "causal_eval", "policy", regime)
    S, B, T = p.n_sessions, p.blocks_per_session, p.n_blocks
    out = {k: np.zeros((n, T)) for k in ("A", "p", "poi", "y", "y0", "y1", "tau", "e_prev", "rel", "cont",
                                          "cap", "bad", "perf_triggered", "load")}
    probe0, probe1 = np.zeros((n, S)), np.zeros((n, S))
    challenge = np.linspace(*p.challenge, B)
    G = np.zeros(n)
    R = np.zeros(n)
    L = np.zeros(n)
    e_prev = tr.e0.copy()
    for s in range(S):
        weeks = tr.onset + s / p.sessions_per_week
        fm = np.array([fm_spontaneous(tr.fm0[i], tr.r[i], tr.tau_w[i], weeks[i]) for i in range(n)])
        C = np.minimum(FM_MAX, fm + G) / FM_MAX
        D = (rng_bad.random(n) < p.p_bad).astype(float)
        effort_sum = np.zeros(n)
        trig_count = np.zeros(n)
        for j in range(B):
            t = s * B + j
            lin = p.a0 + p.a_ch * challenge[j] - p.a_cap * C + p.a_eff * (e_prev - 0.5) + p.a_bad * D
            noise = p.poi_noise_sd * rng_noise.standard_normal(n)
            load = _sigmoid(lin + noise)                     # latent load: drives the true effect
            poi = np.where(tr.autonomic, _sigmoid(p.autonomic_poi_gain * lin + p.autonomic_poi_noise_mult * noise),
                           load)                             # measured POI (== load unless autonomic)
            eps = p.effort_noise_sd * rng_noise.standard_normal(n)
            u = rng_pol.random(n)
            if regime == "adaptive":
                high = poi >= p.poi_threshold
                low_eff = e_prev < p.effort_threshold
                A = (high | low_eff).astype(float)
                prob = A.copy()
                trig = (~high & low_eff).astype(float)
            elif regime == "mrt":
                prob = np.clip(np.where(poi >= p.poi_threshold, p.mrt_p_high_poi, p.mrt_p_low_poi), *p.p_clip)
                A = (u < prob).astype(float)
                trig = np.zeros(n)
            elif regime == "fixed":
                prob = np.zeros(n)
                A = prob.copy()
                trig = np.zeros(n)
            elif three:
                # assistance level of each policy at this block (POI at the decision tick sets the block's K)
                a_adapt = poi if p.k_direction == "gt" else 1.0 - poi
                a_pol = np.column_stack([a_adapt, np.full(n, p.fixed_assist), 1.0 - a_adapt])
                if regime == "mrt3":
                    P = np.tile([probs3[k] for k in POLICIES3], (n, 1))
                    if p.envelope3:
                        over = poi >= p.poi_threshold
                        two, _ = clip_probabilities({"adaptive": probs3["adaptive"], "fixed": probs3["fixed"]},
                                                    *p.p_clip)
                        P[over] = [two["adaptive"], two["fixed"], 0.0]
                    pi = (u[:, None] >= np.cumsum(P, axis=1)).sum(axis=1).clip(0, 2)
                elif regime == "obs3":   # deterministic, state-contingent choice (deployed-system logs)
                    pi = np.where((poi >= p.poi_threshold) | (e_prev < p.effort_threshold), 0, 1)
                    P = np.eye(3)[pi]
                else:                    # adaptive3: always adaptive (dose calibration)
                    pi = np.zeros(n, dtype=int)
                    P = np.eye(3)[pi]
                A = a_pol[np.arange(n), pi]          # assistance actually delivered
                prob = P[np.arange(n), pi]
                trig = np.zeros(n)
                p3_out[:, t] = P
                pi_out[:, t] = pi
            else:   # fixed_dose_matched: state-independent schedule with the adaptive regime's dose
                prob = np.full(n, dose_fraction)
                A = (u < prob).astype(float)
                trig = np.zeros(n)
            tau = -tr.slack + p.lam * R + p.gamma * (load - p.poi_center)
            base = (tr.e0 + p.b_cap * C - p.delta_bad * D - L - p.lam * R + p.ar * (e_prev - tr.e0) + eps)
            y0, y1 = base, base + tau
            if three:   # effort linear in the assistance level: E(a) = base + a * tau (a in {0, 1} = binary)
                ypol_out[:, t] = base[:, None] + a_pol * tau[:, None]
                y = base + A * tau
            else:
                y = np.where(A == 1, y1, y0)
            for k, v in (("A", A), ("p", prob), ("poi", poi), ("y", y), ("y0", y0), ("y1", y1), ("tau", tau),
                         ("e_prev", e_prev), ("rel", R), ("cont", L), ("cap", C), ("bad", D),
                         ("perf_triggered", trig), ("load", load)):
                out[k][:, t] = v
            R = R + p.rho_rel * (A - R)
            e_prev = y
            effort_sum += y
            trig_count += trig
        # session end: expected (noise-free) probe performance with the state reached
        e0_exp = tr.e0 + p.b_cap * C - L - p.lam * R
        probe0[:, s] = C * e0_exp
        probe1[:, s] = C * (e0_exp + p.lam * R - tr.slack) + p.h_assist * (1 - C)
        G = G + np.array([fm_increment(p.reps_per_block * max(effort_sum[i], 0.0), tr.eta[i], p.dose_half)
                          for i in range(n)])
        L = (1 - p.l_decay) * L + tr.kappa * (trig_count / B)
    sess = np.repeat(np.arange(S), B)
    blk = np.tile(np.arange(B), S)
    res = SimResult(**out, session=sess, block=blk, severe=tr.severe, probe_p0=probe0, probe_p1=probe1,
                    traits=tr, gain_final=G)
    if three:
        res.pi, res.p3, res.y_pol, res.assist = pi_out, p3_out, ypol_out, out["A"].copy()
    return res


def calibrate_fixed_assist(p: ModelParams, n: int = 4000, seed: int = 20270102) -> ModelParams:
    """Dose matching: set fixed_assist to the adaptive policy's mean assistance (always-adaptive regime)."""
    from dataclasses import replace as _replace
    probe = simulate("adaptive3", n, seed, _replace(p, fixed_assist=0.5))
    return _replace(p, fixed_assist=float(probe.assist[:, 1:].mean()))
