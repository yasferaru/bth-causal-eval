"""Role: runs the studies and writes the figures and results files. `--treatment binary` (default) is the binary
"more help" study including the distal and sensitivity analyses; `--treatment three` is the three-policy MRT.
`python -m causal_eval.reproduce` calls this module for everything the paper cites.

    python -m causal_eval.run --quick     # ~50 reps, checks the pipeline in well under 2 min
    python -m causal_eval.run --full      # 500 reps (the numbers for the paper)

Outputs (overwritten): --full -> ./results/, --quick -> ./results/quick/ (so a quick check never overwrites
full results), or the folder given by --out: fig{1..4}_*.pdf, results.csv, results.md,
replicates.csv (and the *_three files with --treatment three). `python -m causal_eval.reproduce` runs both studies.
Everything is seeded (named random streams, causal_eval._core.stream); the same command gives the same numbers.
ILLUSTRATIVE ONLY: no parameter comes from patient data.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import time
from pathlib import Path

import numpy as np

from causal_eval import figures
from causal_eval._core import stream
from causal_eval.analysis import Truth, compute_truth, one_rep, summarise
from causal_eval.distal import DistalConfig
from causal_eval.model import ModelParams, simulate

OUT = Path.cwd() / "results"      # default output folder (relative to where the command is run)
BASE_SEED = 20270101

MODES = {
    "quick": dict(reps=50, Ns=(10, 20, 40), power_Ns=(), n_truth=20000, n_traj=300,
                  sens_reps=30, distal_reps=30, distal_n=40, distal_truth_n=5000),
    "full": dict(reps=500, Ns=(10, 20, 40), power_Ns=(60, 80), n_truth=50000, n_traj=1000,
                 sens_reps=200, distal_reps=200, distal_n=40, distal_truth_n=20000),
}
SENS_PREVALENCE = 0.3     # ILLUSTRATIVE share of beta-blocker / autonomic-dysfunction participants (scenario)


def sensitivity_study(cfg: dict) -> dict:
    """POI-validity scenario: 30 % of participants have an invalid (blunted, noisy) measured POI."""
    from causal_eval.export_format import SIM_ACTIONS, sim_to_export
    from causal_eval.sensitivity import autonomic_sensitivity
    p = dataclasses.replace(ModelParams(), autonomic_prevalence=SENS_PREVALENCE)
    # truth among valid-POI participants: the POI slope gamma applies to the latent load = measured POI for them
    big = simulate("mrt", cfg["n_truth"] // 5, BASE_SEED + 50, p)
    keep = ~big.traits.autonomic
    tau, poi = big.tau[keep, 1:].ravel(), big.poi[keep, 1:].ravel()
    truth_slope_valid = float(np.polyfit(poi - p.poi_center, tau, 1)[0])
    tau_a, poi_a = big.tau[:, 1:].ravel(), big.poi[:, 1:].ravel()
    truth_slope_all = float(np.polyfit(poi_a - p.poi_center, tau_a, 1)[0])
    rows = []
    for rep in range(cfg["sens_reps"]):
        sim = simulate("mrt", 40, rep_seed(4040, rep), p)
        t = sim_to_export(sim)
        r = autonomic_sensitivity(t["decision_points"], t["baseline_moderators"], SIM_ACTIONS[0])
        for e in r["estimands"]:
            rows.append({"rep": rep, "estimand": e["estimand"], "all": e["all"][0],
                         "excl": None if e["excluding_flagged"] is None else e["excluding_flagged"][0],
                         "changed": e["conclusion_changed"]})
    df = __import__("pandas").DataFrame(rows)
    summ = df.groupby("estimand").agg(mean_all=("all", "mean"), mean_excl=("excl", "mean"),
                                      changed_rate=("changed", "mean")).reset_index()
    return {"prevalence": SENS_PREVALENCE, "reps": cfg["sens_reps"], "N": 40,
            "truth_poi_slope_valid_poi": truth_slope_valid, "truth_poi_slope_all_measured": truth_slope_all,
            "summary": summ.to_dict(orient="records")}


def distal_study(cfg: dict, config: DistalConfig | None = None) -> dict:
    """Monte Carlo study of the distal arm contrast delta (paper Eq. 2) and the exploratory HTE false-positive rate."""
    from causal_eval.distal import DEFAULT_DISTAL_CONFIG, analyze_distal, distal_truth, simulate_distal
    config = config or DEFAULT_DISTAL_CONFIG
    p = ModelParams()
    truth = distal_truth(p, cfg["distal_truth_n"], BASE_SEED + 60, config)
    est, fw_raw, fw_holm = [], 0, 0
    for rep in range(cfg["distal_reps"]):
        r = analyze_distal(simulate_distal(cfg["distal_n"], rep_seed(6060, rep), p, config))
        for inst, o in r["outcomes"].items():
            for x in o.get("lmm", []):
                key = f"{inst}/{x['time_point']}"
                est.append({"key": key, "est": x["arm_effect"], "lo": x["ci95"][0], "hi": x["ci95"][1],
                            "truth": truth[key]})
        nulls = [h for h in r["hte"]["tests"] if h["moderator"] != "fma_ue_band_lt30" and h.get("p_raw") is not None]
        fw_raw += any(h["p_raw"] < 0.05 for h in nulls)
        fw_holm += any(h["p_holm"] < 0.05 for h in nulls)
    import pandas as pd
    df = pd.DataFrame(est)
    df["cover"] = (df.lo <= df.truth) & (df.truth <= df.hi)
    df["reject"] = (df.lo > 0) | (df.hi < 0)
    summ = df.groupby("key").agg(truth=("truth", "first"), mean_est=("est", "mean"), emp_sd=("est", "std"),
                                 coverage=("cover", "mean"), rejection_rate=("reject", "mean")).reset_index()
    return {"distal_config": config.name, "reps": cfg["distal_reps"], "n_per_arm": cfg["distal_n"], "truth": truth,
            "summary": summ.to_dict(orient="records"),
            "hte_familywise_false_positive_raw": fw_raw / cfg["distal_reps"],
            "hte_familywise_false_positive_holm": fw_holm / cfg["distal_reps"],
            "hte_note": "8 null moderators (all except the FMA-UE stratum); any p < 0.05 = a family-wise false positive"}


def rep_seed(n: int, rep: int) -> int:
    """Replicate seed for the binary study (Eq. 1), derived from the base seed."""
    return int(stream(BASE_SEED, "causal_eval", "mc", f"N{n}", f"rep{rep}").integers(0, 2**31 - 1))


def trajectories(p: ModelParams, n: int, dose: float) -> dict:
    """Mean probe performance with and without assistance by session, per regime (Fig. 4)."""
    out = {}
    for pol in ("adaptive", "fixed_dose_matched", "fixed"):
        s = simulate(pol, n, BASE_SEED + 7, p, dose_fraction=dose)
        out[pol] = {"p0": s.probe_p0.mean(axis=0), "p1": s.probe_p1.mean(axis=0), "dose": float(s.A.mean())}
    return out


def fmt(x: float | None, nd: int = 4) -> str:
    """Format a number for the markdown tables ("n/a" for None / NaN)."""
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def write_md(path: Path, mode: str, cfg: dict, truth: Truth, summary: list[dict], traj: dict, runtime: float, p: ModelParams,
             sens: dict | None = None, dist: dict | None = None) -> None:
    L = []
    L.append("# Causal-evaluation simulation: results\n")
    L.append("> **ILLUSTRATIVE SIMULATION. Not patient data and not evidence about real patients.** Every model "
             "parameter is hand-chosen (`causal_eval/model.py`, `ModelParams`). The numbers show how the "
             "estimators behave under the stated mechanisms, nothing more.\n")
    L.append(f"Mode `{mode}`: {cfg['reps']} replicates per N, N in {list(cfg['Ns'])}"
             + (f", extra power-only N {list(cfg['power_Ns'])}" if cfg["power_Ns"] else "")
             + f". Base seed {BASE_SEED}. Runtime {runtime:.0f} s. 6 weeks x 3 sessions x 10 blocks = "
             f"{p.n_blocks} decision points per participant.\n")
    L.append(f"Truths: {truth.mc_note}; potential outcomes are known in the simulation, so the true effects are "
             "computed directly (projection of the true per-decision effect on the moderators under the MRT "
             "data distribution, as in Boruvka et al. 2018).\n")
    L.append("## 1. Proximal effect of high assistance on next-block voluntary effort (marginal)\n")
    L.append("| estimator | N | truth | mean est. | bias | RMSE | emp. SD | mean SE | 95% CI coverage | power |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for e in ("WCLS (MRT logs)", "naive OLS (adaptive logs)", "naive OLS + observed state (adaptive logs)"):
        for r in sorted((r for r in summary if r["estimator"] == e and r["estimand"] == "marginal/effect"),
                        key=lambda r: r["N"]):
            if e != "WCLS (MRT logs)" and r["N"] not in cfg["Ns"]:
                continue
            L.append(f"| {e} | {r['N']} | {fmt(r['truth'])} | {fmt(r['mean_est'])} | {fmt(r['bias'])} | "
                     f"{fmt(r['rmse'])} | {fmt(r['emp_sd'])} | {fmt(r['mean_se'])} | {fmt(r['coverage'], 2)} | "
                     f"{fmt(r['power'], 2)} |")
    L.append("\nFor the naive estimators the 'power' column is only the rate of rejecting zero with a biased "
             "estimate; it is not power for the true effect.")
    L.append(f"\nMean true effect over the decision points the deterministic adaptive policy visited: "
             f"{truth.naive_regime_avg_tau:.4f} (close to the MRT estimand, so the naive bias is not a "
             "difference of estimands).\n")
    L.append("## 2. Moderation (WCLS)\n")
    L.append("| estimand | N | truth | mean est. | bias | RMSE | coverage | power |")
    L.append("|---|---|---|---|---|---|---|---|")
    for key in ("stratum/effect_FMA>=30", "stratum/effect_FMA<30", "poi/effect_at_poi_center", "poi/slope_per_poi"):
        for r in sorted((r for r in summary if r["estimator"].startswith("WCLS") and r["estimand"] == key),
                        key=lambda r: r["N"]):
            L.append(f"| {key} | {r['N']} | {fmt(r['truth'])} | {fmt(r['mean_est'])} | {fmt(r['bias'])} | "
                     f"{fmt(r['rmse'])} | {fmt(r['coverage'], 2)} | {fmt(r['power'], 2)} |")
    L.append("\n## 3. Off-policy value of the fixed policy (standard K, A = 0) from the MRT logs\n")
    L.append(f"* one-step truth (DR estimand: fixed used at one decision point, MRT history): "
             f"{truth.ope_one_step:.4f}")
    L.append(f"* long-run truth (regime c: fixed policy for the whole trial): {truth.ope_long_run:.4f}\n")
    L.append("| estimator | target | N | truth | mean est. | bias | RMSE | coverage |")
    L.append("|---|---|---|---|---|---|---|---|")
    for e in ("DR off-policy (MRT logs)", "IPW off-policy (MRT logs)"):
        for key in ("fixed_value/one_step", "fixed_value/long_run"):
            for r in sorted((r for r in summary if r["estimator"] == e and r["estimand"] == key),
                            key=lambda r: r["N"]):
                L.append(f"| {e} | {key.split('/')[1]} | {r['N']} | {fmt(r['truth'])} | {fmt(r['mean_est'])} | "
                         f"{fmt(r['bias'])} | {fmt(r['rmse'])} | {fmt(r['coverage'], 2)} |")
    L.append("\nThe DR estimate is right for its own (one-step) estimand and misses the long-run value, because "
             "running a policy for weeks changes reliance and learned contingencies (carry-over the proximal "
             "estimand ignores). That gap is the argument for the outer dose-matched RCT.\n")
    L.append("## 4. Trajectories (Fig. 4)\n")
    L.append("| policy | assisted share of blocks | unassisted probe, session 1 | session 18 | gap, session 1 | "
             "gap, session 18 |")
    L.append("|---|---|---|---|---|---|")
    for pol, d in traj.items():
        L.append(f"| {pol} | {d['dose']:.3f} | {d['p0'][0]:.3f} | {d['p0'][-1]:.3f} | "
                 f"{d['p1'][0] - d['p0'][0]:.3f} | {d['p1'][-1] - d['p0'][-1]:.3f} |")
    if sens:
        L.append("\n## 5. POI-validity sensitivity (beta-blocker / autonomic dysfunction excluded)\n")
        L.append(f"Scenario: {sens['prevalence']:.0%} of participants have a blunted, noisy measured POI "
                 f"(ILLUSTRATIVE); N = {sens['N']}, {sens['reps']} replicates. True POI-moderation slope among "
                 f"valid-POI participants {sens['truth_poi_slope_valid_poi']:.4f}; over everyone's measured POI "
                 f"{sens['truth_poi_slope_all_measured']:.4f}.\n")
        L.append("| estimand | mean estimate, all | mean estimate, flagged excluded | share of replicates where the "
                 "conclusion changes |")
        L.append("|---|---|---|---|")
        for r in sens["summary"]:
            L.append(f"| {r['estimand']} | {fmt(r['mean_all'])} | {fmt(r['mean_excl'])} | {fmt(r['changed_rate'], 2)} |")
    if dist:
        L.append("\n## 6. Distal outcomes by outer arm (baseline-adjusted LMM; no change scores, Hawe et al. 2019)\n")
        L.append(f"{dist['reps']} simulated two-arm trials, {dist['n_per_arm']} per arm. Truth = paired difference "
                 "of the same simulated participants under both arms.\n")
        L.append("| outcome / time point | true arm effect | mean estimate | emp. SD | 95% CI coverage | rejection rate |")
        L.append("|---|---|---|---|---|---|")
        for r in dist["summary"]:
            L.append(f"| {r['key']} | {fmt(r['truth'], 3)} | {fmt(r['mean_est'], 3)} | {fmt(r['emp_sd'], 3)} | "
                     f"{fmt(r['coverage'], 2)} | {fmt(r['rejection_rate'], 2)} |")
        L.append(f"\nHTE (exploratory, 8 null moderators): family-wise false-positive rate "
                 f"{dist['hte_familywise_false_positive_raw']:.2f} with raw p < 0.05, "
                 f"{dist['hte_familywise_false_positive_holm']:.2f} after Holm.\n")
    L.append("\n## Parameters (all ILLUSTRATIVE)\n")
    L.append("```json\n" + json.dumps(dataclasses.asdict(p), indent=1) + "\n```")
    path.write_text("\n".join(L) + "\n")


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point (`--quick` / `--full`, `--treatment binary|three`)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--quick", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--treatment", choices=["binary", "three"], default="binary",
                    help="binary 'more help' study (default, unchanged) or the three-policy MRT")
    ap.add_argument("--out", type=Path, default=None,
                    help="output folder (default: ./results/ for --full, ./results/quick/ for --quick)")
    args = ap.parse_args(argv)
    mode = "quick" if args.quick else "full"
    if args.treatment == "three":
        return run_three(mode, args.out)
    cfg = MODES[mode]
    p = ModelParams()
    t0 = time.time()
    out = args.out or (OUT if mode == "full" else OUT / "quick")
    out.mkdir(parents=True, exist_ok=True)
    truth = compute_truth(p, cfg["n_truth"], BASE_SEED)
    print(f"[{mode}] truths: marginal {truth.wcls['marginal/effect']:.4f}, adaptive dose {truth.adaptive_dose:.3f}")
    rows = []
    for n in cfg["Ns"]:
        for rep in range(cfg["reps"]):
            rows += one_rep(p, n, rep_seed(n, rep), truth)
        print(f"  N={n}: {cfg['reps']} reps done ({time.time() - t0:.0f} s)")
    for n in cfg["power_Ns"]:
        for rep in range(cfg["reps"]):
            rows += one_rep(p, n, rep_seed(n, rep), truth, wcls_only=True)
        print(f"  N={n} (power only): done ({time.time() - t0:.0f} s)")
    summary = summarise(rows)
    traj = trajectories(p, cfg["n_traj"], truth.adaptive_dose)
    sens = sensitivity_study(cfg)
    print(f"  autonomic sensitivity: done ({time.time() - t0:.0f} s)")
    dist = distal_study(cfg)
    print(f"  distal: done ({time.time() - t0:.0f} s)")
    (out / "results_sensitivity_distal.json").write_text(json.dumps({"sensitivity": sens, "distal": dist}, indent=1,
                                                                    default=float))

    with open(out / "replicates.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    figures.fig1_naive_vs_wcls(summary, out / "fig1_naive_vs_wcls.pdf")
    figures.fig2_power(summary, out / "fig2_power.pdf")
    figures.fig3_moderation(summary, out / "fig3_moderation_by_severity.pdf")
    figures.fig4_trajectories({k: {"p0": v["p0"], "p1": v["p1"]} for k, v in traj.items()},
                              out / "fig4_slacking_dependence.pdf")
    write_md(out / "results.md", mode, cfg, truth, summary, traj, time.time() - t0, p, sens, dist)
    print(f"[{mode}] done in {time.time() - t0:.0f} s -> {out}")


# ---------------------------------------------------------------- three-policy MRT

THREE_MODES = {"quick": dict(reps=50, Ns=(10, 20, 40, 80), n_truth=20000),
               "full": dict(reps=500, Ns=(10, 20, 40, 80), n_truth=50000)}


def rep_seed3(n: int, rep: int) -> int:
    """Replicate seed for the three-policy study."""
    return int(stream(BASE_SEED, "causal_eval", "three", f"N{n}", f"rep{rep}").integers(0, 2**31 - 1))


def run_three(mode: str, out: Path | None = None) -> None:
    """Three-policy MRT study: multinomial WCLS (Eq. 1 with three policies); writes the *_three outputs."""
    from causal_eval.model import calibrate_fixed_assist
    from causal_eval.three import CONTRASTS, MODS, n_for_power, one_rep3, p_tilde, truth3
    cfg = THREE_MODES[mode]
    t0 = time.time()
    out = out or (OUT if mode == "full" else OUT / "quick")
    out.mkdir(parents=True, exist_ok=True)
    p = calibrate_fixed_assist(ModelParams())
    truth = truth3(p, cfg["n_truth"], BASE_SEED + 3)
    print(f"[{mode}/three] fixed_assist {p.fixed_assist:.4f}; truths "
          + ", ".join(f"{c} {truth[c + '/marginal/effect']:+.4f}" for c in CONTRASTS))
    rows = []
    for n in cfg["Ns"]:
        for rep in range(cfg["reps"]):
            rows += one_rep3(p, n, rep_seed3(n, rep), truth)
        print(f"  N={n}: {cfg['reps']} reps done ({time.time() - t0:.0f} s)")
    summary = summarise(rows)
    with open(out / "replicates_three.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / "results_three.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    figures.fig1b_three(summary, out / "fig1b_three_naive_vs_wcls.pdf")
    figures.fig2b_three(summary, out / "fig2b_three_power.pdf")
    n80 = [n_for_power(summary, f"{c}/{k}") for c in CONTRASTS
           for k in ("marginal/effect", "stratum/effect_FMA>=30", "stratum/effect_FMA<30")]
    pt, pt_ref = p_tilde(p)
    L = ["# Three-policy MRT (adaptive / fixed / reversed): results\n",
         "> **ILLUSTRATIVE SIMULATION. Not patient data and not evidence about real patients.** All existing "
         "parameters unchanged from the binary study; see `docs/SIMULATION.md`.\n",
         f"Mode `{mode}`: {cfg['reps']} replicates per N, N in {list(cfg['Ns'])}. Randomisation "
         f"adaptive / fixed / reversed = {pt[0]:.2f} / {pt_ref:.2f} / {pt[1]:.2f} after clipping to "
         f"[{p.p_clip[0]}, {p.p_clip[1]}]. K direction `{p.k_direction}`. Fixed policy dose-matched: "
         f"constant assistance {p.fixed_assist:.4f} = adaptive policy's mean. Runtime {time.time() - t0:.0f} s.\n",
         "Truths: projection of each true per-decision contrast on the moderators under the MRT distribution "
         f"({cfg['n_truth']} simulated participants). Mean true adaptive-vs-fixed effect over the states the "
         f"observational policy visited: {truth['obs3_visited/adaptive_vs_fixed']:.5f}.\n",
         "| contrast / estimand | estimator | N | truth | mean est. | bias | RMSE | 95% CI coverage | power |",
         "|---|---|---|---|---|---|---|---|---|"]
    order = [f"{c}/{m}/{lab}" for c in CONTRASTS for m, labs in MODS.items() for lab in labs]
    for key in order:
        for e in ("WCLS (MRT logs)", "naive OLS (observational logs)", "naive OLS + observed state (observational logs)"):
            for r in sorted((r for r in summary if r["estimator"] == e and r["estimand"] == key), key=lambda r: r["N"]):
                L.append(f"| {key} | {e} | {r['N']} | {fmt(r['truth'], 5)} | {fmt(r['mean_est'], 5)} | "
                         f"{fmt(r['bias'], 5)} | {fmt(r['rmse'], 5)} | {fmt(r['coverage'], 2)} | {fmt(r['power'], 2)} |")
    L += ["\n## Participants needed for 80 % power (WCLS)\n",
          "| estimand | true effect | N for 0.8 power | how |", "|---|---|---|---|"]
    for r in n80:
        nn = r["n"]
        nn_s = "never (effect 0)" if nn == float("inf") else (f"{nn:.0f}" if isinstance(nn, float) else str(nn))
        L.append(f"| {r['estimand']} | {fmt(r.get('truth'), 5)} | {nn_s} | {r['method']} |")
    L.append("\nExtrapolations use SE ~ 1/sqrt(N) from the largest simulated N and a normal approximation; "
             "they are rough guides, not simulated results.")
    (out / "results_three.md").write_text("\n".join(L) + "\n")
    (out / "power_n80_three.json").write_text(json.dumps(n80, indent=1, default=float))
    print(f"[{mode}/three] done in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
