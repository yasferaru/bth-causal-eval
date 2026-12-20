"""Role: the distal outcome study. `simulate_distal` simulates a two-arm trial (Arm A adaptive vs Arm B fixed
dose-matched by default) and its ARAT / FMA-UE outcomes; `analyze_distal` runs the frozen pre-registered analysis
(baseline-adjusted mixed model, arm effect = cumulative effect delta, Eq. 2; exploratory HTE with Holm).

ANALYSIS (same code for simulated and real exports; specification frozen in prereg/distal_analysis.yaml):
  * baseline-adjusted random-intercept linear mixed model (ANCOVA-type) for ARAT (primary) and FMA-UE over
    end_of_intervention, month_3, month_6:  y ~ time + arm + arm:time + baseline_y + fma_ue_band
    + days_post_stroke + (1 | participant); arm effect reported at each follow-up;
  * pre-registered HTE: arm x moderator interaction on ARAT at end of intervention (OLS, HC3), Holm-adjusted
    across the 9 moderators; exploratory.
  # DELIBERATELY NOT DONE: change scores (follow-up minus baseline) as outcomes and proportional-recovery
  # analyses. Both suffer mathematical coupling and regression to the mean, which makes "recovery" look
  # proportional and inflates spurious associations (Hawe RL, Scott SH, Dukelow SP. Taking proportional out of
  # stroke recovery. Stroke 2019;50:204-211). Baseline enters as a covariate instead.

SIMULATION (ILLUSTRATIVE; nothing here is patient data):
  * each arm is a separate simulated cohort (randomisation). Which two regimes are compared is set by a
    DistalConfig (parameter, not an environment variable):
      - DEFAULT_DISTAL_CONFIG (three-arm paper design): Arm A = deployed adaptive policy at every block
        ("adaptive") vs Arm B = fixed controller dose-matched to A ("fixed_dose_matched"). A vs B estimates the
        cumulative effect of adapting (delta). Arm C (the MRT) estimates proximal effects and is not a distal arm.
      - LEGACY_DISTAL_CONFIG (original submitted paper): MRT binary regime ("mrt") vs plain "fixed".
    The outer_arm labels stay "adaptive_mrt" (first arm) / "fixed_control" (second arm) in BOTH configs: they are
    the labels the frozen pre-registration and the analysis code use, so only the data-generating regimes change.
    SAFETY ENVELOPE: it is OFF in this simulation (ModelParams.envelope3 = False; see ENVELOPE3_IN_SIMULATION).
    Neither config turns it on, and the distal regimes ("adaptive", "mrt", "fixed", "fixed_dose_matched") do not
    read it anyway (only the three-policy "mrt3" regime does).
  * FMA-UE(t) = spontaneous recovery (van der Vliet curve, see _core.fm_spontaneous) + retained training gain (retention 1.0 /
    0.85 / 0.75 at end / 3 / 6 months, ILLUSTRATIVE) + measurement noise (SD 2.5), clipped 0-66, rounded;
  * ARAT = 57 / (1 + exp(-(FMA - 36) / 7)) + noise (SD 2.5), clipped 0-57, rounded (ILLUSTRATIVE mapping);
  * moderators (age, sex, MoCA, neglect, aphasia, autonomic, handedness, affected side) are drawn with NO effect on
    outcomes; only the FMA-UE stratum differs in its true effect (through slacking in causal_eval.model). So
    "significant" HTE for the other moderators is a false positive, which shows why multiplicity matters.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from causal_eval._core import FM_MAX, fm_spontaneous, stream
from causal_eval.export_format import conform, read_table, sim_to_export
from causal_eval.lmm import fit_lmm
from causal_eval.model import ModelParams, simulate

PREREG = Path(__file__).resolve().parent / "prereg" / "distal_analysis.yaml"
FOLLOW_UPS = ("end_of_intervention", "month_3", "month_6")
TP_WEEKS = {"baseline": 0.0, "end_of_intervention": 6.0, "month_3": 6.0 + 13.0, "month_6": 6.0 + 26.0}
RETENTION = {"baseline": 0.0, "end_of_intervention": 1.0, "month_3": 0.85, "month_6": 0.75}

# The safety envelope (reversed policy removed while POI >= threshold) is NOT simulated here.
# This constant documents that and is checked against ModelParams().envelope3 in the tests.
ENVELOPE3_IN_SIMULATION = False


@dataclass(frozen=True)
class DistalConfig:
    """The two distal arm regimes being compared (causal_eval.model regime names).

    `treated_regime` is simulated as outer_arm "adaptive_mrt" and `control_regime` as "fixed_control" (labels fixed by
    the frozen pre-registration); the arm effect is always treated minus control."""
    name: str
    treated_regime: str
    control_regime: str

    def __post_init__(self):
        from causal_eval.model import REGIMES
        for r in (self.treated_regime, self.control_regime):
            if r not in REGIMES:
                raise ValueError(f"distal regime must be one of {REGIMES}, got {r!r}")


ARM_A_VS_ARM_B = DistalConfig("arm_a_vs_arm_b", "adaptive", "fixed_dose_matched")
LEGACY_MRT_VS_FIXED = DistalConfig("legacy_mrt_vs_fixed", "mrt", "fixed")     # original submitted paper
DEFAULT_DISTAL_CONFIG = ARM_A_VS_ARM_B
TREATED_ARM, CONTROL_ARM = "adaptive_mrt", "fixed_control"


def load_prereg(allow_modified: bool = False) -> tuple[dict, str]:
    """Load the frozen analysis specification; refuse it if its sha256 differs from the recorded one."""
    raw = PREREG.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    frozen = (PREREG.parent / (PREREG.name + ".sha256")).read_text().strip()
    if sha != frozen and not allow_modified:
        raise ValueError(f"{PREREG.name} was modified after freezing (sha {sha[:12]} != {frozen[:12]})")
    return yaml.safe_load(raw), sha


# ---------------------------------------------------------------------------
# simulation -> export tables
# ---------------------------------------------------------------------------

def _arat(fma: np.ndarray) -> np.ndarray:
    return 57.0 / (1.0 + np.exp(-(fma - 36.0) / 7.0))


def _outcomes(sim, rn) -> dict[str, dict[str, np.ndarray]]:
    """Clinical outcomes per time point for a simulated cohort: {'arat': {tp: values}, 'fma_ue': {...}}."""
    tr, n = sim.traits, sim.y.shape[0]
    out: dict[str, dict[str, np.ndarray]] = {"arat": {}, "fma_ue": {}}
    for tp in ("baseline", *FOLLOW_UPS):
        spont = np.array([fm_spontaneous(tr.fm0[i], tr.r[i], tr.tau_w[i], tr.onset[i] + TP_WEEKS[tp]) for i in range(n)])
        fma_true = np.clip(spont + RETENTION[tp] * sim.gain_final, 0, FM_MAX)
        out["fma_ue"][tp] = np.clip(fma_true + rn.normal(0, 2.5, n), 0, FM_MAX).round()
        out["arat"][tp] = np.clip(_arat(fma_true) + rn.normal(0, 2.5, n), 0, 57).round()
    return out


def simulate_distal(n_per_arm: int, seed: int, p: ModelParams = ModelParams(),
                    config: DistalConfig = DEFAULT_DISTAL_CONFIG) -> dict[str, pd.DataFrame]:
    """A simulated two-arm trial: each arm is a DIFFERENT random cohort (as randomisation gives).
    `config` picks the compared regimes (default Arm A adaptive vs Arm B fixed dose-matched). The safety envelope is
    off (ENVELOPE3_IN_SIMULATION)."""
    tables: dict[str, list] = {"decision_points": [], "baseline_moderators": [], "clinical_assessments": []}
    for k, (arm, regime) in enumerate(((TREATED_ARM, config.treated_regime),
                                                    (CONTROL_ARM, config.control_regime))):
        sim = simulate(regime, n_per_arm, seed * 2 + k, p)
        ex = sim_to_export(sim, outer_arm=arm, id_offset=k * n_per_arm)
        tables["decision_points"].append(ex["decision_points"])
        tr = sim.traits
        ids = [f"P_{i + k * n_per_arm:016x}" for i in range(n_per_arm)]
        rm = stream(seed, "causal_eval", "distal", "moderators", arm)
        rn = stream(seed, "causal_eval", "distal", "outcome_noise", arm)
        affected = np.where(rm.random(n_per_arm) < 0.5, "left", "right")
        aphasia = rm.random(n_per_arm) < np.where(affected == "right", 0.45, 0.10)   # left-hemisphere strokes
        neglect = rm.random(n_per_arm) < np.where(affected == "left", 0.30, 0.10)
        age = np.clip(rm.normal(66, 10, n_per_arm), 30, 95).round().astype(int)
        handed = np.where(rm.random(n_per_arm) < 0.9, "right", "left")
        tables["baseline_moderators"].append(pd.DataFrame({
            "participant_pseudonym": ids, "fma_ue_score": tr.fm_start.round(),
            "fma_ue_band": np.where(tr.fm_start < 30, "<30", ">=30"),
            "days_post_stroke": (tr.onset * 7).round().astype(int),
            "age_band": [f"{a // 5 * 5}-{a // 5 * 5 + 4}" for a in age],
            "sex": np.where(rm.random(n_per_arm) < 0.45, "female", "male"),
            "moca_score": np.clip(rm.normal(23, 4, n_per_arm), 0, 30).round(),
            "moca_adapted": aphasia, "star_cancellation_score": np.where(neglect, rm.normal(38, 6, n_per_arm),
                                                                         rm.normal(52, 1.5, n_per_arm)).clip(0, 54).round(),
            "neglect_flag": neglect, "aphasia_flag": aphasia,
            "beta_blocker": rm.random(n_per_arm) < 0.25, "autonomic_dysfunction": False,
            "handedness": handed, "affected_side": affected, "dominant_side_affected": handed == affected,
            "consent_format": np.where(aphasia, "aphasia_friendly", "standard"), "communication_support": aphasia}))
        for inst, by_tp in _outcomes(sim, rn).items():
            for tp, vals in by_tp.items():
                tables["clinical_assessments"].append(pd.DataFrame({
                    "participant_pseudonym": ids, "assessment_id": [f"sim-{inst}-{tp}-{i}" for i in ids],
                    "time_point": tp, "instrument": inst, "instrument_version": "1.0.0",
                    "day": TP_WEEKS[tp] * 7.0, "assessor_pseudonym": "A_simulatedassessor0",
                    "assessor_blinded": tp != "baseline", "assisted": False, "total_score": vals,
                    "complete": True, "superseded": False}))
    return {k: conform(pd.concat(v, ignore_index=True), k) for k, v in tables.items()}


def distal_truth(p: ModelParams, n_big: int, seed: int, config: DistalConfig = DEFAULT_DISTAL_CONFIG) -> dict:
    """Causal arm effect: the SAME simulated participants under both regimes (shared traits and noise), so the
    mean paired difference adaptive_mrt - fixed_control is the true cumulative effect delta (paper Eq. 2; also by
    FMA-UE stratum).
    `config` picks the compared regimes (default Arm A vs Arm B)."""
    sims = {arm: simulate(reg, n_big, seed, p)
            for arm, reg in ((TREATED_ARM, config.treated_regime), (CONTROL_ARM, config.control_regime))}
    outs = {arm: _outcomes(sim, stream(seed, "causal_eval", "distal", "truth_noise")) for arm, sim in sims.items()}
    severe = sims["adaptive_mrt"].traits.fm_start < 30
    out = {}
    for inst in ("arat", "fma_ue"):
        for tp in FOLLOW_UPS:
            diff = outs["adaptive_mrt"][inst][tp] - outs["fixed_control"][inst][tp]
            out[f"{inst}/{tp}"] = float(diff.mean())
            if inst == "arat" and tp == "end_of_intervention":
                out["arat/end_of_intervention/stratum_<30"] = float(diff[severe].mean())
                out["arat/end_of_intervention/stratum_>=30"] = float(diff[~severe].mean())
    return out


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------

def _arms(dp: pd.DataFrame) -> pd.DataFrame:
    a = dp.groupby("participant_pseudonym")["outer_arm"].agg(lambda s: s.mode().iloc[0]).reset_index()
    return a.rename(columns={"outer_arm": "arm"})


def _moderator_frame(bm: pd.DataFrame) -> pd.DataFrame:
    def age(row):
        if "age_years" in row and pd.notna(row.get("age_years")):
            return float(row["age_years"])
        b = row.get("age_band")
        return float(np.mean([int(x) for x in b.split("-")])) if isinstance(b, str) else np.nan
    m = pd.DataFrame({"participant_pseudonym": bm.participant_pseudonym})
    m["fma_ue_band_lt30"] = (bm.fma_ue_band == "<30").astype(float).where(bm.fma_ue_band.notna())
    m["days_post_stroke"] = bm.days_post_stroke.astype(float)
    m["age"] = [age(r) for _, r in bm.iterrows()]
    m["female"] = (bm.sex == "female").astype(float).where(bm.sex.notna())
    m["moca_score"] = bm.moca_score.astype(float)
    for f in ("neglect_flag", "aphasia_flag", "dominant_side_affected"):
        m[f] = bm[f].astype("boolean").astype(float)
    bb, ad = bm.beta_blocker.astype("boolean"), bm.autonomic_dysfunction.astype("boolean")
    m["autonomic_flag"] = (bb.fillna(False) | ad.fillna(False)).astype(float).where(~(bb.isna() & ad.isna()))
    return m


def assemble(tables: dict[str, pd.DataFrame], instrument: str) -> pd.DataFrame:
    """Long data: one row per participant x follow-up with baseline value, arm and covariates."""
    ca = tables["clinical_assessments"]
    ca = ca[(ca.instrument == instrument) & (~ca.superseded.astype(bool)) & (~ca.assisted.astype(bool))
            & ca.complete.astype(bool) & ca.total_score.notna()]
    ca = ca.groupby(["participant_pseudonym", "time_point"], sort=False).tail(1)
    base = ca[ca.time_point == "baseline"][["participant_pseudonym", "total_score"]].rename(
        columns={"total_score": "baseline_y"})
    fu = ca[ca.time_point.isin(FOLLOW_UPS)][["participant_pseudonym", "time_point", "total_score"]]
    d = fu.merge(base, on="participant_pseudonym").merge(_arms(tables["decision_points"]), on="participant_pseudonym")
    d = d.merge(_moderator_frame(tables["baseline_moderators"]), on="participant_pseudonym", how="left")
    return d.dropna(subset=["total_score", "baseline_y", "fma_ue_band_lt30", "days_post_stroke"]).reset_index(drop=True)


def lmm_by_arm(d: pd.DataFrame) -> list[dict]:
    """Arm effect (A minus B = cumulative effect delta, paper Eq. 2) per follow-up from the baseline-adjusted LMM."""
    arm = (d.arm == "adaptive_mrt").to_numpy(float)
    m3 = (d.time_point == "month_3").to_numpy(float)
    m6 = (d.time_point == "month_6").to_numpy(float)
    bc = (d.baseline_y - d.baseline_y.mean()).to_numpy(float)
    dps = ((d.days_post_stroke - d.days_post_stroke.mean()) / 100.0).to_numpy(float)
    X = np.column_stack([np.ones(len(d)), m3, m6, arm, arm * m3, arm * m6, bc, d.fma_ue_band_lt30.to_numpy(float), dps])
    names = ["intercept", "month_3", "month_6", "arm", "arm:month_3", "arm:month_6", "baseline_c", "fma_lt30", "dps_c"]
    cl = pd.factorize(d.participant_pseudonym)[0]
    f = fit_lmm(d.total_score.to_numpy(float), X, cl, names, n_between=5)
    out = []
    for tp, L in (("end_of_intervention", [0, 0, 0, 1, 0, 0, 0, 0, 0]), ("month_3", [0, 0, 0, 1, 1, 0, 0, 0, 0]),
                  ("month_6", [0, 0, 0, 1, 0, 1, 0, 0, 0])):
        est, se, lo, hi, pv = f.contrast(np.array(L, float))
        out.append({"time_point": tp, "arm_effect": est, "se": se, "ci95": [lo, hi], "p": pv, "df": f.df})
    return out


def _ols_hc3(y, X):
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    e = y - X @ beta
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    meat = (X * (e / (1 - h))[:, None] ** 2).T @ X
    return beta, XtX_inv @ meat @ XtX_inv


def holm(p: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (same order as the input)."""
    order = np.argsort(p)
    m, adj, running = len(p), [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def hte(d_eoi: pd.DataFrame, moderators: list[str]) -> list[dict]:
    """Exploratory arm x moderator interactions on the end-of-intervention outcome (OLS, HC3), Holm-adjusted."""
    rows = []
    for mname in moderators:
        g = d_eoi.dropna(subset=[mname])
        arm = (g.arm == "adaptive_mrt").to_numpy(float)
        mod = g[mname].to_numpy(float)
        mc = mod - mod.mean()
        cols = [np.ones(len(g)), arm, mc, arm * mc, (g.baseline_y - g.baseline_y.mean()).to_numpy(float)]
        if mname != "fma_ue_band_lt30":
            cols.append(g.fma_ue_band_lt30.to_numpy(float))
        if mname != "days_post_stroke":
            cols.append(((g.days_post_stroke - g.days_post_stroke.mean()) / 100.0).to_numpy(float))
        X = np.column_stack(cols)
        if len(g) <= X.shape[1] + 2 or np.ptp(mod) == 0:
            rows.append({"moderator": mname, "n": len(g), "interaction": None, "p_raw": None, "note": "not estimable"})
            continue
        beta, cov = _ols_hc3(g.total_score.to_numpy(float), X)
        se = float(np.sqrt(cov[3, 3]))
        dfr = len(g) - X.shape[1]
        rows.append({"moderator": mname, "n": len(g), "interaction": float(beta[3]), "se": se,
                     "p_raw": float(2 * stats.t.sf(abs(beta[3] / se), dfr))})
    ps = [r["p_raw"] for r in rows if r["p_raw"] is not None]
    adj = iter(holm(ps)) if ps else iter([])
    for r in rows:
        if r["p_raw"] is not None:
            r["p_holm"] = next(adj)
    return rows


def analyze_distal(tables: dict[str, pd.DataFrame], allow_modified_prereg: bool = False) -> dict:
    """Pre-registered distal analysis of export tables: arm effect delta (Eq. 2) per outcome, plus exploratory HTE."""
    pre, sha = load_prereg(allow_modified_prereg)
    res = {"prereg_sha256": sha, "note": "No change-score or proportional-recovery analyses (Hawe et al. 2019).",
           "outcomes": {}}
    for inst in [pre["primary"]["outcome"], *pre["secondary_outcomes"]]:
        d = assemble(tables, inst)
        if d.participant_pseudonym.nunique() < 4 or d.arm.nunique() < 2:
            res["outcomes"][inst] = {"error": "need >= 4 participants with baseline + follow-up in both arms"}
            continue
        res["outcomes"][inst] = {"n_participants": int(d.participant_pseudonym.nunique()),
                                 "n_observations": len(d), "lmm": lmm_by_arm(d)}
    d = assemble(tables, pre["hte"]["outcome"])
    eoi = d[d.time_point == pre["hte"]["time_point"]]
    res["hte"] = {"exploratory": True, "multiplicity": "Holm", "tests": hte(eoi, pre["hte"]["moderators"])}
    return res


def analyze_export_dir(path: Path, allow_modified_prereg: bool = False) -> dict:
    """`analyze_distal` on an export folder."""
    tables = {t: read_table(path, t) for t in ("clinical_assessments", "baseline_moderators", "decision_points")}
    return analyze_distal(tables, allow_modified_prereg)
