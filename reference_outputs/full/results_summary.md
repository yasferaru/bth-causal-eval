# Reproduction summary

> **ILLUSTRATIVE SIMULATION. Not patient data and not evidence about real patients.** The safety envelope is OFF in this simulation (`ModelParams.envelope3` = False, `distal.ENVELOPE3_IN_SIMULATION` = False).

Mode `full`, base seed 20270101, total runtime 293 s. Numbers below are for N = 40 participants unless stated.

## Proximal effect of high assistance (binary study, Eq. 1)

| estimator | truth | mean est. | bias | RMSE | 95% CI coverage | rejection rate |
|---|---|---|---|---|---|---|
| WCLS (MRT logs) | -0.0111 | -0.0109 | 0.0002 | 0.0084 | 0.94 | 0.24 |
| naive OLS (adaptive logs) | -0.0111 | -0.1253 | -0.1142 | 0.1192 | 0.00 | 1.00 |
| naive OLS + observed state (adaptive logs) | -0.0111 | -0.0286 | -0.0175 | 0.0210 | 0.59 | 0.75 |

## WCLS by FMA-UE stratum (severity moderation)

| stratum | truth | mean est. | coverage | power |
|---|---|---|---|---|
| stratum/effect_FMA>=30 | -0.0348 | -0.0344 | 0.95 | 1.00 |
| stratum/effect_FMA<30 | 0.0478 | 0.0478 | 0.95 | 0.98 |

## Three-policy MRT, marginal contrasts (WCLS)

| contrast | truth | mean est. | coverage | power |
|---|---|---|---|---|
| adaptive_vs_fixed | 0.00443 | 0.00449 | 0.96 | 0.40 |
| reversed_vs_fixed | -0.00368 | -0.00384 | 0.96 | 0.20 |

## Distal ARAT, cumulative effect of adapting (Eq. 2)

**arm_a_vs_arm_b** (200 simulated trials, 40 per arm): family-wise HTE false positives 0.275 raw, 0.025 after Holm.

| outcome / time point | truth | mean est. | emp. SD | coverage | rejection rate |
|---|---|---|---|---|---|
| arat/end_of_intervention | -0.0616 | -0.0144 | 1.286 | 0.995 | 0.005 |
| arat/month_3 | -0.0486 | -0.0426 | 1.657 | 0.945 | 0.055 |
| arat/month_6 | -0.0427 | -0.0716 | 1.865 | 0.910 | 0.090 |

**legacy_mrt_vs_fixed** (200 simulated trials, 40 per arm): family-wise HTE false positives 0.280 raw, 0.025 after Holm.

| outcome / time point | truth | mean est. | emp. SD | coverage | rejection rate |
|---|---|---|---|---|---|
| arat/end_of_intervention | -0.0554 | -0.0131 | 1.281 | 0.995 | 0.005 |
| arat/month_3 | -0.0407 | -0.0357 | 1.662 | 0.945 | 0.055 |
| arat/month_6 | -0.0356 | -0.0657 | 1.871 | 0.910 | 0.090 |

## Where each paper item comes from

| item | file | function |
|---|---|---|
| Fig. 1  naive vs WCLS, proximal effect (Eq. 1) | `fig1_naive_vs_wcls.pdf` | `figures.fig1_naive_vs_wcls` |
| Fig. 2  power of WCLS by N | `fig2_power.pdf` | `figures.fig2_power` |
| Fig. 3  moderation by FMA-UE severity | `fig3_moderation_by_severity.pdf` | `figures.fig3_moderation` |
| Fig. 4  slacking / dependence trajectories | `fig4_slacking_dependence.pdf` | `figures.fig4_trajectories` |
| Fig. 1b three-policy: naive vs WCLS | `fig1b_three_naive_vs_wcls.pdf` | `figures.fig1b_three` |
| Fig. 2b three-policy: power | `fig2b_three_power.pdf` | `figures.fig2b_three` |
| Table: binary study (all estimators, N) | `results.csv / results.md` | `analysis.summarise, run.write_md` |
| Table: three-policy study | `results_three.csv / results_three.md` | `three.one_rep3, run.run_three` |
| Table: N for 80 % power (three-policy) | `power_n80_three.json` | `three.n_for_power` |
| Distal ARAT, Arm A vs Arm B (Eq. 2) | `results_sensitivity_distal.json  [distal]` | `run.distal_study` |
| Distal ARAT, legacy MRT vs fixed | `distal_legacy.json` | `run.distal_study(config=LEGACY_MRT_VS_FIXED)` |
| POI-validity sensitivity | `results_sensitivity_distal.json  [sensitivity]` | `run.sensitivity_study` |
