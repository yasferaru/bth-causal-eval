# bth-causal-eval

Simulation code and reference outputs for **"Evaluate the Policy, Not Just the Device: A Micro-Randomized Design
for Causal and Longitudinal Evaluation of Physiologically Adaptive Rehabilitation Exosuits"**
(Yasmyna Feraru, CALE-AI 2027 workshop).

> **Illustrative simulation. No patient data, and no evidence about real patients.** All parameters are
> hand-chosen. **The safety envelope is OFF in every simulation here** (`ModelParams.envelope3 = False`).

## What the paper says

An adaptive rehabilitation exosuit decides, block by block, how much help a stroke survivor receives, but trials
evaluate devices and fixed strategies, not adaptive decisions. Logs produced by an adaptive controller are subject
to time-varying confounding and patient-controller co-adaptation, so they cannot show whether adapting helps,
harms or does nothing. The paper proposes a three-arm design: **Arm A** runs the adaptive policy as deployed,
**Arm B** a dose-matched fixed controller (A vs B estimates the cumulative effect of adapting over weeks,
Eq. 2), and **Arm C** is a micro-randomized trial among adaptive, fixed and reversed assistance (proximal,
state-dependent effects, Eq. 1). This repository is the illustrative simulation: a naive analysis of adaptive-
controller logs gets the wrong sign (-0.054 where the truth is +0.004, with zero coverage), while weighted and
centred least squares (WCLS) on micro-randomized data is unbiased; effects depend strongly on severity in the binary
model; and a distal ARAT difference between Arm A and Arm B is negligible at 40 participants per arm.

## Figure and table map

| paper item | file in `reference_outputs/full/` | produced by |
|---|---|---|
| Fig. 1 naive vs WCLS, three-policy model | `fig1b_three_naive_vs_wcls.pdf` | `figures.fig1b_three`; rows from `three.one_rep3` via `run.run_three` |
| Fig. 2 severity moderation, binary model | `fig3_moderation_by_severity.pdf` | `figures.fig3_moderation`; rows from `analysis.one_rep` via `run.main` |
| Fig. 3 slacking / dependence trajectories | `fig4_slacking_dependence.pdf` | `figures.fig4_trajectories`; data from `run.trajectories` |
| Text: three-policy numbers (bias, coverage, power) | `results_three.csv`, `results_three.md` | `three.one_rep3`, `analysis.summarise` |
| Text: binary numbers, off-policy value | `results.csv`, `results.md` | `analysis.one_rep`, `analysis.summarise` |
| Text: distal ARAT, Arm A vs Arm B (Eq. 2) | `results_sensitivity_distal.json` (`distal`) | `run.distal_study`, `distal.lmm_by_arm` |
| Text: POI-validity sensitivity | `results_sensitivity_distal.json` (`sensitivity`) | `run.sensitivity_study` |
| Original-submission distal comparison (MRT vs fixed) | `distal_legacy.json` | `run.distal_study(..., LEGACY_MRT_VS_FIXED)` |
| Headline numbers on one page | `results_summary.md` | `reproduce.write_summary` |
| Tables 1-2 (intervention spec, arms) | none: design tables, no simulation | |

`fig1_*`, `fig2_*` and `fig2b_*` are further figures the code produces; they are not in the paper.
`tests/test_paper_numbers.py` checks the numbers quoted in the paper against these reference files.

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/yasferaru/bth-causal-eval.git
cd bth-causal-eval
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # or: pip install -r requirements.txt  (exact tested versions)
```

Dependencies: numpy, scipy, pandas, matplotlib, pyarrow, PyYAML. Nothing else is imported.

## Quick start and reproduction

```bash
python -m pytest                                  # 45 tests, 1-2 min
python -m causal_eval.reproduce --quick           # 50 replicates per N, about 1 min   -> ./results/quick/
python -m causal_eval.reproduce --full            # 500 replicates per N, about 5 min  -> ./results/
```

`--out DIR` chooses another output folder. Everything is seeded (base seed 20270101); the same command in the same
environment gives the same numbers. The full run takes 293 s on an Apple M5 Pro (single process), with the binary
study taking 153 s and the three-policy study 123 s. The command writes the figures, `results*.md/csv/json` and
`results_summary.md`. `reference_outputs/full/` holds the committed full run; `reference_outputs/RUN_INFO.md`
records seed, runtime, environment and one reproducibility caveat.

More detail: [`docs/SIMULATION.md`](docs/SIMULATION.md) (models, estimators, outputs) and
[`docs/ADDING_A_POLICY.md`](docs/ADDING_A_POLICY.md) (plug in a new controller or estimator).

## Layout

```
causal_eval/        the package (model, estimators, studies, figures, reproduce.py)
tests/              pytest suite
docs/               simulation guide, how to add a policy or estimator
reference_outputs/  committed full run (figures, results, run info)
```

## Citation

Please cite the paper (see `CITATION.cff`):

> Feraru, Y. (2027). *Evaluate the Policy, Not Just the Device: A Micro-Randomized Design for Causal and
> Longitudinal Evaluation of Physiologically Adaptive Rehabilitation Exosuits.* CALE-AI 2027 workshop.

## Limitations

* **This is an illustrative simulation, not patient data.** No parameter is estimated from patients. Effect sizes,
  noise and power depend on hand-chosen values; only the qualitative pattern (naive bias under state-contingent
  assignment, valid WCLS inference under known randomisation, the gap between one-step and long-run values) follows
  from the design. The numbers are not a sample-size calculation.
* **The safety envelope is OFF.** The rule that removes the reversed policy while the wearer is overloaded exists as
  `ModelParams.envelope3` but is `False` everywhere (`distal.ENVELOPE3_IN_SIMULATION` records it), so reversed vs
  fixed is estimated over all states, overload included.
* Block-level reduced form: the overload index is a logistic summary, effort is linear with Gaussian noise; no
  dropout, missing data or sensor faults; one simple confounder (a per-session bad day).
* Whether lower stiffness means more help is unresolved and is the parameter `ModelParams.k_direction`.
* ARAT is derived from FMA-UE by an assumed logistic mapping plus noise.
* The mixed model is random-intercept only; 6-month coverage is about 0.91.
* Extrapolated sample sizes (SE proportional to 1/sqrt(N) beyond N = 80) are rough guides.

## Contact

Yasmyna Feraru, University of Bologna / Tetelestai. yasmyna.feraru(at)studio.unibo.it. Issues and questions are
welcome on GitHub.

## License

MIT, see `LICENSE`.
