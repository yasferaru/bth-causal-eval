"""Role: sensitivity analysis for the physiological-overload index (POI). Re-runs the moderation analysis without
participants whose POI may be unreliable (beta-blockers, autonomic dysfunction) and reports whether any conclusion
changes. Used by `run.sensitivity_study` and `analyze_export`.

The POI is built from EDA and HRV. Beta-blockers and autonomic dysfunction blunt or distort the HRV component, so
for those participants the POI may not measure load. The MRT moderation analysis (effect of assistance moderated
by POI, and by FMA-UE stratum) is therefore re-run EXCLUDING participants flagged in baseline_moderators
(beta_blocker or autonomic_dysfunction true), and the conclusions are compared.

"Conclusion changed" for an estimand = the 95 % CI excludes 0 in one analysis and not in the other, OR the point
estimates have opposite signs. Participants with UNKNOWN flags are kept in both analyses (and counted), because
excluding unknowns would conflate missing data with the exposure.
Same code for simulated and real exports.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from causal_eval.analysis import ESTIMANDS, P_TILDE, controls, moderators
from causal_eval.estimators import wcls
from causal_eval.export_format import to_analysis


def flagged_participants(baseline: pd.DataFrame) -> tuple[set[str], int]:
    """Participants with beta-blocker or autonomic dysfunction flagged true, and the count with unknown flags."""
    bb = baseline["beta_blocker"].astype("boolean")
    ad = baseline["autonomic_dysfunction"].astype("boolean")
    flag = (bb.fillna(False) | ad.fillna(False)).astype(bool)
    unknown = int((bb.isna() & ad.isna()).sum())
    return set(baseline.loc[flag.to_numpy(), "participant_pseudonym"]), unknown


def _fit_all(d: dict, poi_center: float) -> dict:
    out = {}
    G = controls(d)
    for mod in ("marginal", "poi", "stratum"):
        F = moderators(d, mod, poi_center)
        if mod == "stratum" and (F.sum(axis=0) == 0).any():
            continue
        e = wcls(d["y"], d["A"], d["p"], d["cluster"], G, F, P_TILDE)
        for k, lab in enumerate([lab for m, lab in ESTIMANDS if m == mod]):
            out[f"{mod}/{lab}"] = (float(e.est[k]), float(e.lo[k]), float(e.hi[k]))
    return out


def autonomic_sensitivity(dp: pd.DataFrame, baseline: pd.DataFrame, treatment: str,
                          outcome: str = "prox_voluntary_work_ratio", poi_center: float = 0.5,
                          allow_simulated: bool = True) -> dict:
    """Re-run the Eq. 1 moderation analysis excluding flagged participants and report whether conclusions change."""
    flagged, unknown = flagged_participants(baseline)
    all_d = to_analysis(dp, treatment, outcome, allow_simulated=allow_simulated)
    kept = dp[~dp["participant_pseudonym"].isin(flagged)]
    ex_d = to_analysis(kept, treatment, outcome, allow_simulated=allow_simulated)
    res = {"n_participants_all": len(np.unique(all_d["cluster"])),
           "n_participants_excluding_flagged": len(np.unique(ex_d["cluster"])),
           "n_flagged": len(flagged & set(dp["participant_pseudonym"])), "n_flags_unknown": unknown,
           "estimands": []}
    a, b = _fit_all(all_d, poi_center), (_fit_all(ex_d, poi_center) if len(np.unique(ex_d["cluster"])) >= 2 else {})
    for key in a:
        ea, eb = a[key], b.get(key)
        sig = lambda e: e[1] > 0 or e[2] < 0  # noqa: E731
        changed = None if eb is None else (sig(ea) != sig(eb)) or (np.sign(ea[0]) != np.sign(eb[0]))
        res["estimands"].append({"estimand": key, "all": ea, "excluding_flagged": eb, "conclusion_changed": changed})
    res["any_conclusion_changed"] = any(e["conclusion_changed"] for e in res["estimands"])
    return res
