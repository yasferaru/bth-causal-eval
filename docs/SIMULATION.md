# causal_eval: simulation behind "Evaluate the Policy, Not Just the Device"

> **ILLUSTRATIVE SIMULATION. It contains no patient data and is not evidence about real patients.** Every
> parameter of the synthetic patient is hand-chosen (`model.py`, `ModelParams`) so that the mechanisms are visible
> at plausible orders of magnitude. The code shows how estimators behave *if* the stated mechanisms hold. It says
> nothing about whether they hold in stroke patients, or about the size of any real effect.
> **The safety envelope is OFF in every simulation here** (`ModelParams.envelope3 = False`).

This repository is the simulation for the CALE-AI 2027 workshop paper *"Evaluate the Policy, Not Just the Device: A
Micro-Randomized Design for Causal and Longitudinal Evaluation of Physiologically Adaptive Rehabilitation
Exosuits"*. It is self-contained (nothing is imported from outside the folder) and runs on Python 3.10+.

## 1. What the paper claims, in plain words

An adaptive exosuit changes how much help it gives from moment to moment, based on the wearer's state (here, a
physiological overload index, POI, and the previous block's effort). That makes it hard to evaluate:

1. **Logs from the adaptive controller are confounded.** Help is given *because* the patient is in a certain
   state, and that state was itself shaped by earlier help. Comparing "blocks with help" to "blocks without" in
   those logs gives the wrong answer, even after adjusting for the observed state.
2. **Patient and controller co-adapt.** A patient who learns that low effort triggers help may slack more, and
   reliance on help builds over weeks. Short-term effects therefore do not add up to the long-term effect.
3. **So evaluate the policy, with a three-arm design:**
   * **Arm A**: the deployed adaptive policy at every block.
   * **Arm B**: a fixed controller, *dose-matched* to A (same average amount of assistance).
   * **Arm C**: a micro-randomized trial (MRT): each block is randomised among adaptive / fixed / reversed
     with probabilities 0.4 / 0.4 / 0.2.

   **A vs B** estimates the *cumulative effect of adapting* on a clinical outcome (ARAT), called delta
   (**Eq. 2**). **Arm C** estimates the *proximal effects*: the effect of a policy on the next block's voluntary
   effort, the causal excursion effect (**Eq. 1**), overall and moderated by severity and POI.

The simulation illustrates (1) and (2) and shows that the MRT analysis recovers the true proximal effect, and
what the distal A-vs-B comparison can and cannot detect at realistic sample sizes.

## 2. What the simulation is

A simulated participant has 6 weeks x 3 sessions x 10 blocks = 180 decision points. Each block has a measured POI
and a voluntary-effort outcome. The full equations are in the `model.py` docstring. In short:

* **Capacity** grows by spontaneous recovery (a van der Vliet-style curve) plus a training gain driven by
  voluntary effort. **Severity** (FMA-UE < 30 vs >= 30) is a trait.
* **Bad day** (the confounder): a per-session state that raises POI *and* lowers effort.
* **Assistance effect** tau: assistance lowers voluntary effort ("slacking") by an amount that depends on severity
  (large in the FMA-UE >= 30 stratum, near zero below 30), less so when the patient is overloaded, plus a reliance term.
* **Reliance** builds with past assistance; **contingency learning** (co-adaptation) builds when assistance was
  triggered by the patient's own low effort, so it exists only under the state-contingent adaptive policy.
* Because the simulation knows both potential outcomes, the **true** effects are computed directly.

### Models

| model | what varies | where |
|---|---|---|
| **Binary** ("more help" or not) | regimes: adaptive (deterministic), MRT (random, p logged), fixed, fixed dose-matched | `model.simulate`, `analysis.py` |
| **Three-policy** (adaptive / fixed / reversed) | each block is randomised among three policies with their own assistance level; fixed is dose-matched to adaptive | `model.simulate` (`mrt3`, `obs3`, `adaptive3`), `three.py` |
| **Distal** | two simulated arms (A vs B by default) followed to end of intervention, month 3, month 6; FMA-UE and ARAT outcomes | `distal.py` |

### Estimators

| estimator | data | what it shows |
|---|---|---|
| **Naive OLS** (also with observed state) | adaptive logs | biased: about ten times the true proximal effect in the example below; adjusting for the observed state leaves bias and coverage worsens with N |
| **WCLS** (weighted, centred least squares; Boruvka et al. 2018), **Eq. 1** | MRT logs | unbiased, correct coverage; overall, by POI, and by severity stratum; three-policy version `wcls_multi` |
| **DR / IPW off-policy value** | MRT logs | right for a one-step value, misses the long-run value (carry-over) |
| **Mixed model**, baseline-adjusted ARAT / FMA-UE, **Eq. 2** | A vs B arms | arm effect delta at each follow-up; exploratory HTE with Holm |

**Severity moderation.** The true marginal proximal effect is small (-0.011) because the two strata have opposite
signs (FMA-UE >= 30: -0.035, slacking; FMA-UE < 30: +0.048, help raises effort). A trial powered for the
marginal effect misses this, so the moderator analysis matters.

**Distal ARAT.** ARAT is a noisy transform of FMA-UE (a logistic mapping plus measurement noise, rounded). In this
parameterisation the true A-vs-B effect is tiny (about -0.06 ARAT points at the end of intervention), so a
40-per-arm trial cannot detect it (rejection rate 0.005); the eight null moderators give a family-wise false-positive
rate of 0.275 uncorrected and 0.025 after Holm. This is a statement about this parameterisation, not about patients.

## 3. Run it

```bash
pip install -e ".[dev]"      # numpy, scipy, pandas, matplotlib, pyarrow, PyYAML (+ pytest, ruff)
python -m causal_eval.reproduce --quick     # 50 replicates per N: about 45 s
python -m causal_eval.reproduce --full      # 500 replicates per N, the paper numbers: about 8 min (measured 461 s)
python -m pytest                            # 41 tests, 1-2 min
ruff check .
```

Run from the repository root. Add `--out DIR` to write somewhere other than the defaults.
Timings are from one laptop run (binary study about 4 min, three-policy study about 3 min, legacy distal study the rest).

**Where outputs go** (overwritten on every run; same command, same numbers, seeds are fixed, base seed 20270101):

| mode | folder |
|---|---|
| `--full` | `./results/` (git-ignored; the committed reference run is `reference_outputs/full/`) |
| `--quick` | `./results/quick/` |
| either, with `--out DIR` | `DIR/` |

Files written: `fig1_*.pdf` ... `fig4_*.pdf`, `fig1b_*.pdf`, `fig2b_*.pdf`; `results.csv` / `results.md` /
`replicates.csv` (binary study); `results_three.csv` / `.md` / `replicates_three.csv` / `power_n80_three.json`
(three-policy); `results_sensitivity_distal.json` (POI sensitivity + distal, Arm A vs B); `distal_legacy.json`
(distal, legacy configuration); **`results_summary.md` / `.json`** (the headline numbers in one page, plus the map below).

`python -m causal_eval.run --quick|--full [--treatment binary|three] [--out DIR]` still works and runs one study at a time.

### Example result (`--full`, N = 40; also in `results_summary.md`)

| quantity | value |
|---|---|
| true marginal proximal effect | -0.0111 |
| WCLS: bias / 95% CI coverage | +0.0002 / 0.94 |
| naive OLS on adaptive logs: bias / coverage | -0.114 / 0.00 |
| naive OLS + observed state: bias / coverage | -0.018 / 0.59 |
| WCLS power: marginal / FMA-UE >= 30 / FMA-UE < 30 | 0.24 / 1.00 / 0.98 |
| three-policy adaptive-vs-fixed (truth +0.0044): coverage / power | 0.96 / 0.40 |
| distal ARAT A vs B at end of intervention: truth / SD of estimate / coverage / rejection | -0.0616 / 1.29 / 0.995 / 0.005 |

## 4. Map: paper item -> file -> code

The paper numbers its own figures; the names below follow the output files. Check them against the paper.

| item | file | produced by |
|---|---|---|
| Naive vs WCLS, proximal effect (Eq. 1) | `fig1_naive_vs_wcls.pdf` | `figures.fig1_naive_vs_wcls`, rows from `analysis.one_rep` via `run.main` |
| Power of WCLS by N | `fig2_power.pdf` | `figures.fig2_power` |
| Moderation by FMA-UE severity | `fig3_moderation_by_severity.pdf` | `figures.fig3_moderation` |
| Slacking / dependence trajectories | `fig4_slacking_dependence.pdf` | `figures.fig4_trajectories`, data from `run.trajectories` |
| Three-policy: naive vs WCLS | `fig1b_three_naive_vs_wcls.pdf` | `figures.fig1b_three`, rows from `three.one_rep3` via `run.run_three` |
| Three-policy: power | `fig2b_three_power.pdf` | `figures.fig2b_three` |
| Binary-study tables (bias, RMSE, coverage, power) | `results.csv`, `results.md` | `analysis.summarise`, `run.write_md` |
| Three-policy tables | `results_three.csv`, `results_three.md` | `three.one_rep3`, `run.run_three` |
| N for 80 % power (three-policy) | `power_n80_three.json` | `three.n_for_power` |
| Distal ARAT, Arm A vs Arm B (Eq. 2) | `results_sensitivity_distal.json` -> `distal` | `run.distal_study` (default config), `distal.distal_truth`, `distal.lmm_by_arm` |
| Distal ARAT, legacy MRT vs fixed (original submission) | `distal_legacy.json` | `run.distal_study(cfg, LEGACY_MRT_VS_FIXED)` |
| POI-validity sensitivity | `results_sensitivity_distal.json` -> `sensitivity` | `run.sensitivity_study`, `sensitivity.autonomic_sensitivity` |
| Headline numbers (one page) | `results_summary.md` | `reproduce.write_summary` |

## 5. Files

| file | role |
|---|---|
| `reproduce.py` | **one command for everything** (`--quick` / `--full`), writes `results_summary.*` |
| `run.py` | the studies and output writing (`--treatment binary|three`) |
| `model.py` | synthetic patient, assignment regimes, `ModelParams` (all parameters) |
| `analysis.py` | truths, one Monte Carlo replicate, summaries |
| `estimators.py` | naive OLS, WCLS (Eq. 1), multinomial WCLS, DR / IPW |
| `three.py` | three-policy study: truths, replicate, N for power |
| `distal.py`, `lmm.py` | distal simulation and analysis (Eq. 2); the mixed model |
| `sensitivity.py` | POI-validity sensitivity |
| `export_format.py`, `schema/` | simulated trial -> export tables -> analysis arrays (same path as a real export; the schema is reduced to the tables and columns this repository uses) |
| `analyze_export.py`, `analyze_distal.py` | command-line analysis of an export folder |
| `figures.py` | all figures |
| `_core.py` | named random streams, recovery curve, severity draw, training increment |
| `prereg/` | frozen distal analysis specification (sha256-checked; the code refuses an edited file) |
| `ADDING_A_POLICY.md` | how to plug in a new controller, policy arm or estimator |
| `tests/` | 41 tests: estimator properties, regime fingerprints, export round trip, distal configurations |

## 6. Adding your own controller or estimator

See [`ADDING_A_POLICY.md`](ADDING_A_POLICY.md). The short version: a controller is one branch in
`model.simulate` that sets the assistance `A`, its probability `prob` and `trig`; an estimator is a function
returning `estimators.Est` plus one row in `analysis.one_rep`.

## 7. Distal configurations

`distal.DistalConfig` chooses the two compared regimes: `ARM_A_VS_ARM_B` (default: adaptive vs fixed dose-matched,
the three-arm paper) or `LEGACY_MRT_VS_FIXED` (MRT binary regime vs plain fixed, the original submission). The
outer-arm labels in the data stay `adaptive_mrt` / `fixed_control` in both, because the frozen pre-registration
uses them.

## 8. Limitations (read before citing)

* **This is an illustrative simulation, not patient data.** Every parameter is hand-chosen; none is estimated from
  patients. Effect sizes, noise and power depend entirely on these values. Only the qualitative pattern (naive bias
  under state-contingent assignment, valid WCLS inference under known randomisation, the gap between one-step and
  long-run values) follows from the design.
* **The safety envelope is OFF.** The rule that removes the reversed policy while the wearer is overloaded exists
  as `ModelParams.envelope3` but is `False` everywhere, and `distal.ENVELOPE3_IN_SIMULATION = False` records it.
  Nothing here says what happens with the envelope on. It is off only in the simulation; whether it is on in a
  real deployment is outside this code.
* **Block-level reduced form.** POI is a logistic summary, not computed from physiological signals; effort is
  linear and additive with Gaussian noise. No dropout, missing data, sensor faults or attendance effects.
* **A simple confounder:** one per-session bad day.
* **The K-direction question is unresolved:** whether lower stiffness means more help is the parameter
  `ModelParams.k_direction`, and the sign of every three-policy contrast depends on it.
* **ARAT is derived from FMA-UE** by an assumed logistic mapping plus noise; the distal effect is therefore a
  transform of the proximal-driven training gain, not an independent mechanism.
* **Severity strata** come from a latent severity draw (a guess), not from a calibrated mapping.
* **Mixed model:** random intercept only; coverage at 6 months is about 0.91 because simulated recovery
  decorrelates over time. Validate against lmerTest (Kenward-Roger) before any real use.
* **Long-run extrapolations** of the N needed for 80 % power (SE proportional to 1/sqrt(N) from N = 80) are rough guides.
* **The DR estimator** uses a linear outcome model without cross-fitting and targets a one-step value by design.
