"""One command that regenerates every number and figure the paper cites, plus a short results summary.

    python -m causal_eval.reproduce --quick [--out DIR]   # 50 replicates per N, minutes
    python -m causal_eval.reproduce --full  [--out DIR]   # 500 replicates per N (the paper numbers)

It calls `causal_eval.run` for the binary study (Eq. 1, naive vs WCLS, severity moderation, Arm A vs Arm B distal
ARAT, POI-validity sensitivity) and for the three-policy MRT, then repeats the distal study under the legacy
configuration (MRT vs plain fixed, original submitted paper). The summary lands in `results_summary.md` / `.json`.
Everything is seeded; the same command gives the same numbers. ILLUSTRATIVE SIMULATION, not patient data.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from causal_eval import run
from causal_eval.distal import ARM_A_VS_ARM_B, ENVELOPE3_IN_SIMULATION, LEGACY_MRT_VS_FIXED
from causal_eval.model import ModelParams

# (paper item, file written to the output folder, producing function). The paper numbers its own figures; the
# names below follow the output files, in the order they were generated.
PAPER_MAP: list[tuple[str, str, str]] = [
    ("Fig. 1  naive vs WCLS, proximal effect (Eq. 1)", "fig1_naive_vs_wcls.pdf", "figures.fig1_naive_vs_wcls"),
    ("Fig. 2  power of WCLS by N", "fig2_power.pdf", "figures.fig2_power"),
    ("Fig. 3  moderation by FMA-UE severity", "fig3_moderation_by_severity.pdf", "figures.fig3_moderation"),
    ("Fig. 4  slacking / dependence trajectories", "fig4_slacking_dependence.pdf", "figures.fig4_trajectories"),
    ("Fig. 1b three-policy: naive vs WCLS", "fig1b_three_naive_vs_wcls.pdf", "figures.fig1b_three"),
    ("Fig. 2b three-policy: power", "fig2b_three_power.pdf", "figures.fig2b_three"),
    ("Table: binary study (all estimators, N)", "results.csv / results.md", "analysis.summarise, run.write_md"),
    ("Table: three-policy study", "results_three.csv / results_three.md", "three.one_rep3, run.run_three"),
    ("Table: N for 80 % power (three-policy)", "power_n80_three.json", "three.n_for_power"),
    ("Distal ARAT, Arm A vs Arm B (Eq. 2)", "results_sensitivity_distal.json  [distal]", "run.distal_study"),
    ("Distal ARAT, legacy MRT vs fixed", "distal_legacy.json", "run.distal_study(config=LEGACY_MRT_VS_FIXED)"),
    ("POI-validity sensitivity", "results_sensitivity_distal.json  [sensitivity]", "run.sensitivity_study"),
]


def _rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _pick(rows: list[dict], estimator: str, estimand: str, n: int) -> dict:
    hit = [r for r in rows if r["estimator"] == estimator and r["estimand"] == estimand and int(r["N"]) == n]
    if not hit:
        raise KeyError((estimator, estimand, n))
    return hit[0]


def _f(x: str | float, nd: int = 4) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "n/a"
    return "n/a" if v != v else f"{v:.{nd}f}"


def summarise_outputs(out: Path, mode: str, runtime: float) -> dict:
    """Read the files the studies wrote and collect the headline numbers into one dictionary."""
    cfg = run.MODES[mode]
    n = max(cfg["Ns"])
    binary = _rows(out / "results.csv")
    three = _rows(out / "results_three.csv")
    sd = json.loads((out / "results_sensitivity_distal.json").read_text())
    legacy = json.loads((out / "distal_legacy.json").read_text())
    head: dict = {"mode": mode, "N_reported": n, "runtime_s": round(runtime), "base_seed": run.BASE_SEED,
                  "safety_envelope_simulated": ENVELOPE3_IN_SIMULATION, "envelope3_param": ModelParams().envelope3}
    marg = {}
    for est in ("WCLS (MRT logs)", "naive OLS (adaptive logs)", "naive OLS + observed state (adaptive logs)"):
        r = _pick(binary, est, "marginal/effect", n)
        marg[est] = {k: r[k] for k in ("truth", "mean_est", "bias", "rmse", "coverage", "power")}
    head["binary_marginal_effect"] = marg
    head["binary_wcls_by_stratum"] = {
        k: {c: _pick(binary, "WCLS (MRT logs)", k, n)[c] for c in ("truth", "mean_est", "coverage", "power")}
        for k in ("stratum/effect_FMA>=30", "stratum/effect_FMA<30")}
    head["three_policy_marginal"] = {
        c: {c2: _pick(three, "WCLS (MRT logs)", f"{c}/marginal/effect", n)[c2]
            for c2 in ("truth", "mean_est", "coverage", "power")}
        for c in ("adaptive_vs_fixed", "reversed_vs_fixed")}
    head["distal"] = {name: {"config": d["distal_config"], "reps": d["reps"], "n_per_arm": d["n_per_arm"],
                             "summary": d["summary"], "hte_fw_raw": d["hte_familywise_false_positive_raw"],
                             "hte_fw_holm": d["hte_familywise_false_positive_holm"]}
                      for name, d in (("arm_a_vs_arm_b", sd["distal"]), ("legacy_mrt_vs_fixed", legacy))}
    return head


def write_summary(out: Path, head: dict) -> None:
    """results_summary.json and results_summary.md (headline numbers + the figure/table map)."""
    (out / "results_summary.json").write_text(json.dumps(head, indent=1, default=float))
    L = ["# Reproduction summary\n",
         "> **ILLUSTRATIVE SIMULATION. Not patient data and not evidence about real patients.** "
         f"The safety envelope is OFF in this simulation (`ModelParams.envelope3` = {head['envelope3_param']}, "
         f"`distal.ENVELOPE3_IN_SIMULATION` = {head['safety_envelope_simulated']}).\n",
         f"Mode `{head['mode']}`, base seed {head['base_seed']}, total runtime {head['runtime_s']} s. "
         f"Numbers below are for N = {head['N_reported']} participants unless stated.\n",
         "## Proximal effect of high assistance (binary study, Eq. 1)\n",
         "| estimator | truth | mean est. | bias | RMSE | 95% CI coverage | rejection rate |", "|---|---|---|---|---|---|---|"]
    for est, r in head["binary_marginal_effect"].items():
        L.append(f"| {est} | {_f(r['truth'])} | {_f(r['mean_est'])} | {_f(r['bias'])} | {_f(r['rmse'])} | "
                 f"{_f(r['coverage'], 2)} | {_f(r['power'], 2)} |")
    L += ["\n## WCLS by FMA-UE stratum (severity moderation)\n", "| stratum | truth | mean est. | coverage | power |",
          "|---|---|---|---|---|"]
    for k, r in head["binary_wcls_by_stratum"].items():
        L.append(f"| {k} | {_f(r['truth'])} | {_f(r['mean_est'])} | {_f(r['coverage'], 2)} | {_f(r['power'], 2)} |")
    L += ["\n## Three-policy MRT, marginal contrasts (WCLS)\n", "| contrast | truth | mean est. | coverage | power |",
          "|---|---|---|---|---|"]
    for k, r in head["three_policy_marginal"].items():
        L.append(f"| {k} | {_f(r['truth'], 5)} | {_f(r['mean_est'], 5)} | {_f(r['coverage'], 2)} | {_f(r['power'], 2)} |")
    L.append("\n## Distal ARAT, cumulative effect of adapting (Eq. 2)\n")
    for name, d in head["distal"].items():
        L.append(f"**{name}** ({d['reps']} simulated trials, {d['n_per_arm']} per arm): family-wise HTE false positives "
                 f"{d['hte_fw_raw']:.3f} raw, {d['hte_fw_holm']:.3f} after Holm.\n")
        L += ["| outcome / time point | truth | mean est. | emp. SD | coverage | rejection rate |", "|---|---|---|---|---|---|"]
        for r in d["summary"]:
            if r["key"].startswith("arat/"):
                L.append(f"| {r['key']} | {_f(r['truth'])} | {_f(r['mean_est'])} | {_f(r['emp_sd'], 3)} | "
                         f"{_f(r['coverage'], 3)} | {_f(r['rejection_rate'], 3)} |")
        L.append("")
    L += ["## Where each paper item comes from\n", "| item | file | function |", "|---|---|---|"]
    L += [f"| {a} | `{b}` | `{c}` |" for a, b, c in PAPER_MAP]
    (out / "results_summary.md").write_text("\n".join(L) + "\n")


def main(argv: list[str] | None = None) -> None:
    """Run the binary study, the three-policy study and the legacy distal study, then write the summary."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--quick", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--out", type=Path, default=None,
                    help="output folder (default: ./results/ for --full, ./results/quick/ for --quick)")
    args = ap.parse_args(argv)
    mode = "quick" if args.quick else "full"
    out = args.out or (run.OUT if mode == "full" else run.OUT / "quick")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[reproduce/{mode}] outputs -> {out}")
    run.main([f"--{mode}", "--out", str(out)])
    run.main([f"--{mode}", "--treatment", "three", "--out", str(out)])
    legacy = run.distal_study(run.MODES[mode], LEGACY_MRT_VS_FIXED)
    (out / "distal_legacy.json").write_text(json.dumps(legacy, indent=1, default=float))
    print(f"  distal (legacy {LEGACY_MRT_VS_FIXED.name}; default {ARM_A_VS_ARM_B.name} is in the binary run): done")
    write_summary(out, summarise_outputs(out, mode, time.time() - t0))
    print(f"[reproduce/{mode}] done in {time.time() - t0:.0f} s -> {out / 'results_summary.md'}")


if __name__ == "__main__":
    main()
