"""Role: command-line analysis of a trial export (the proximal effect, Eq. 1) with the same code the simulation
uses, so a real or simulated export gets identical treatment.

    python -m causal_eval.analyze_export --in <export dir> --treatment adaptive [--outcome ...]

Input: an export folder (parquet tables + manifest) in the vendored schema format (or written by
causal_eval.export_format for simulated data). The analysis is the simulation study's: export_format.to_analysis -> analysis.controls / moderators ->
estimators.wcls, for the marginal effect and the POI and FMA-UE-stratum moderators.

Treatment contrast: A = 1 if the block's randomised policy was --treatment, 0 for any other randomised policy, so
with three policies the estimate is "--treatment versus the randomised mixture of the others" (Boruvka et al. 2018
excursion effect against the protocol's own randomisation). Only randomised rows enter (availability indicator).

Refuses exports with simulated kinematics unless --allow-simulated (simulated blocks are not patient data).
Writes <dir>/wcls_analysis.json and prints a table.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from causal_eval.analysis import ESTIMANDS, P_TILDE, controls, moderators
from causal_eval.estimators import wcls
from causal_eval.export_format import read_export, to_analysis


def analyse(path: Path, treatment: str, outcome: str = "prox_voluntary_work_ratio", p_tilde: float = P_TILDE,
            poi_center: float = 0.5, allow_simulated: bool = False) -> dict:
    """WCLS analysis (Eq. 1) of an export folder: marginal effect and POI / FMA-UE-stratum moderation."""
    df, manifest = read_export(path)
    d = to_analysis(df, treatment=treatment, outcome=outcome, allow_simulated=allow_simulated)
    n_cl = len(np.unique(d["cluster"]))
    res = {"export": str(path), "schema_version": manifest["schema_version"], "treatment": treatment,
           "outcome": outcome, "p_tilde": p_tilde, "rows_used": len(d["y"]), "participants": n_cl,
           "manifest_warnings": manifest.get("warnings", []), "estimates": []}
    if n_cl < 2 or len(np.unique(d["A"])) < 2:
        res["error"] = "need >= 2 participants and both treatment levels among randomised rows"
        return res
    G = controls(d)
    for mod in ("marginal", "poi", "stratum"):
        F = moderators(d, mod, poi_center)
        if mod == "stratum":
            keep = F.sum(axis=0) > 0
            if not keep.all():
                res.setdefault("notes", []).append("one FMA-UE stratum is empty: stratum moderation skipped")
                continue
        e = wcls(d["y"], d["A"], d["p"], d["cluster"], G, F, p_tilde)
        labels = [lab for m, lab in ESTIMANDS if m == mod]
        for k, lab in enumerate(labels):
            res["estimates"].append({"estimand": f"{mod}/{lab}", "estimate": float(e.est[k]),
                                     "se": float(e.se[k]), "ci95": [float(e.lo[k]), float(e.hi[k])],
                                     "df": int(e.df)})
    return res


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="path", required=True, type=Path)
    ap.add_argument("--treatment", required=True, help="action coded A = 1 (e.g. adaptive; simulation: high_assistance)")
    ap.add_argument("--outcome", default="prox_voluntary_work_ratio")
    ap.add_argument("--p-tilde", type=float, default=P_TILDE)
    ap.add_argument("--allow-simulated", action="store_true")
    ap.add_argument("--autonomic-sensitivity", action="store_true",
                    help="also re-run excluding beta-blocker / autonomic-dysfunction participants")
    a = ap.parse_args(argv)
    try:
        res = analyse(a.path, a.treatment, a.outcome, a.p_tilde, allow_simulated=a.allow_simulated)
    except ValueError as exc:
        print(f"analysis refused: {exc}", file=sys.stderr)
        return 2
    if a.autonomic_sensitivity:
        from causal_eval.export_format import read_table
        from causal_eval.sensitivity import autonomic_sensitivity
        dp, _ = read_export(a.path)
        res["autonomic_sensitivity"] = autonomic_sensitivity(dp, read_table(a.path, "baseline_moderators"),
                                                             a.treatment, a.outcome, allow_simulated=a.allow_simulated)
        print(f"  autonomic sensitivity: any conclusion changed = {res['autonomic_sensitivity']['any_conclusion_changed']}")
    (a.path / "wcls_analysis.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"{res['participants']} participants, {res['rows_used']} randomised rows, treatment {a.treatment!r}")
    for e in res["estimates"]:
        print(f"  {e['estimand']:28s} {e['estimate']:+.4f}  95% CI [{e['ci95'][0]:+.4f}, {e['ci95'][1]:+.4f}]")
    for w in res["manifest_warnings"]:
        print(f"  WARNING: {w}")
    if "error" in res:
        print(f"  {res['error']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
