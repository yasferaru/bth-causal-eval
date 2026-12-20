# Three-policy MRT (adaptive / fixed / reversed): results

> **ILLUSTRATIVE SIMULATION. Not patient data and not evidence about real patients.** All existing parameters unchanged from the binary study; see `docs/SIMULATION.md`.

Mode `full`: 500 replicates per N, N in [10, 20, 40, 80]. Randomisation adaptive / fixed / reversed = 0.40 / 0.40 / 0.20 after clipping to [0.1, 0.9]. K direction `gt`. Fixed policy dose-matched: constant assistance 0.5623 = adaptive policy's mean. Runtime 123 s.

Truths: projection of each true per-decision contrast on the moderators under the MRT distribution (50000 simulated participants). Mean true adaptive-vs-fixed effect over the states the observational policy visited: 0.00458.

| contrast / estimand | estimator | N | truth | mean est. | bias | RMSE | 95% CI coverage | power |
|---|---|---|---|---|---|---|---|---|
| adaptive_vs_fixed/marginal/effect | WCLS (MRT logs) | 10 | 0.00443 | 0.00420 | -0.00023 | 0.00480 | 0.99 | 0.03 |
| adaptive_vs_fixed/marginal/effect | WCLS (MRT logs) | 20 | 0.00443 | 0.00448 | 0.00005 | 0.00352 | 0.96 | 0.20 |
| adaptive_vs_fixed/marginal/effect | WCLS (MRT logs) | 40 | 0.00443 | 0.00449 | 0.00006 | 0.00244 | 0.96 | 0.40 |
| adaptive_vs_fixed/marginal/effect | WCLS (MRT logs) | 80 | 0.00443 | 0.00448 | 0.00005 | 0.00183 | 0.95 | 0.72 |
| adaptive_vs_fixed/marginal/effect | naive OLS (observational logs) | 10 | 0.00443 | -0.05373 | -0.05816 | 0.06268 | 0.20 | 0.72 |
| adaptive_vs_fixed/marginal/effect | naive OLS (observational logs) | 20 | 0.00443 | -0.05342 | -0.05785 | 0.06034 | 0.03 | 0.95 |
| adaptive_vs_fixed/marginal/effect | naive OLS (observational logs) | 40 | 0.00443 | -0.05378 | -0.05821 | 0.05942 | 0.00 | 1.00 |
| adaptive_vs_fixed/marginal/effect | naive OLS (observational logs) | 80 | 0.00443 | -0.05366 | -0.05809 | 0.05870 | 0.00 | 1.00 |
| adaptive_vs_fixed/marginal/effect | naive OLS + observed state (observational logs) | 10 | 0.00443 | 0.00107 | -0.00337 | 0.00983 | 0.91 | 0.07 |
| adaptive_vs_fixed/marginal/effect | naive OLS + observed state (observational logs) | 20 | 0.00443 | 0.00058 | -0.00385 | 0.00744 | 0.89 | 0.06 |
| adaptive_vs_fixed/marginal/effect | naive OLS + observed state (observational logs) | 40 | 0.00443 | 0.00002 | -0.00441 | 0.00656 | 0.81 | 0.06 |
| adaptive_vs_fixed/marginal/effect | naive OLS + observed state (observational logs) | 80 | 0.00443 | -0.00021 | -0.00464 | 0.00568 | 0.72 | 0.05 |
| adaptive_vs_fixed/poi/effect_at_poi_center | WCLS (MRT logs) | 10 | 0.00491 | 0.00448 | -0.00042 | 0.00519 | 1.00 | 0.00 |
| adaptive_vs_fixed/poi/effect_at_poi_center | WCLS (MRT logs) | 20 | 0.00491 | 0.00478 | -0.00012 | 0.00372 | 0.96 | 0.18 |
| adaptive_vs_fixed/poi/effect_at_poi_center | WCLS (MRT logs) | 40 | 0.00491 | 0.00491 | 0.00000 | 0.00270 | 0.96 | 0.41 |
| adaptive_vs_fixed/poi/effect_at_poi_center | WCLS (MRT logs) | 80 | 0.00491 | 0.00493 | 0.00002 | 0.00195 | 0.94 | 0.75 |
| adaptive_vs_fixed/poi/slope_per_poi | WCLS (MRT logs) | 10 | -0.00781 | -0.00788 | -0.00007 | 0.03377 | 1.00 | 0.00 |
| adaptive_vs_fixed/poi/slope_per_poi | WCLS (MRT logs) | 20 | -0.00781 | -0.00609 | 0.00172 | 0.02206 | 0.96 | 0.04 |
| adaptive_vs_fixed/poi/slope_per_poi | WCLS (MRT logs) | 40 | -0.00781 | -0.00767 | 0.00014 | 0.01678 | 0.95 | 0.08 |
| adaptive_vs_fixed/poi/slope_per_poi | WCLS (MRT logs) | 80 | -0.00781 | -0.00776 | 0.00005 | 0.01084 | 0.96 | 0.09 |
| adaptive_vs_fixed/stratum/effect_FMA>=30 | WCLS (MRT logs) | 10 | 0.00397 | 0.00353 | -0.00043 | 0.00585 | 1.00 | 0.00 |
| adaptive_vs_fixed/stratum/effect_FMA>=30 | WCLS (MRT logs) | 20 | 0.00397 | 0.00393 | -0.00003 | 0.00420 | 0.96 | 0.11 |
| adaptive_vs_fixed/stratum/effect_FMA>=30 | WCLS (MRT logs) | 40 | 0.00397 | 0.00401 | 0.00005 | 0.00304 | 0.95 | 0.26 |
| adaptive_vs_fixed/stratum/effect_FMA>=30 | WCLS (MRT logs) | 80 | 0.00397 | 0.00398 | 0.00001 | 0.00221 | 0.94 | 0.46 |
| adaptive_vs_fixed/stratum/effect_FMA<30 | WCLS (MRT logs) | 10 | 0.00559 | 0.00587 | 0.00028 | 0.01063 | 1.00 | 0.00 |
| adaptive_vs_fixed/stratum/effect_FMA<30 | WCLS (MRT logs) | 20 | 0.00559 | 0.00584 | 0.00025 | 0.00670 | 0.92 | 0.14 |
| adaptive_vs_fixed/stratum/effect_FMA<30 | WCLS (MRT logs) | 40 | 0.00559 | 0.00556 | -0.00004 | 0.00466 | 0.95 | 0.20 |
| adaptive_vs_fixed/stratum/effect_FMA<30 | WCLS (MRT logs) | 80 | 0.00559 | 0.00571 | 0.00012 | 0.00332 | 0.95 | 0.38 |
| reversed_vs_fixed/marginal/effect | WCLS (MRT logs) | 10 | -0.00368 | -0.00395 | -0.00027 | 0.00648 | 0.99 | 0.02 |
| reversed_vs_fixed/marginal/effect | WCLS (MRT logs) | 20 | -0.00368 | -0.00376 | -0.00009 | 0.00456 | 0.97 | 0.11 |
| reversed_vs_fixed/marginal/effect | WCLS (MRT logs) | 40 | -0.00368 | -0.00384 | -0.00016 | 0.00325 | 0.96 | 0.20 |
| reversed_vs_fixed/marginal/effect | WCLS (MRT logs) | 80 | -0.00368 | -0.00365 | 0.00003 | 0.00225 | 0.96 | 0.34 |
| reversed_vs_fixed/poi/effect_at_poi_center | WCLS (MRT logs) | 10 | -0.00307 | -0.00309 | -0.00002 | 0.00657 | 1.00 | 0.00 |
| reversed_vs_fixed/poi/effect_at_poi_center | WCLS (MRT logs) | 20 | -0.00307 | -0.00309 | -0.00002 | 0.00464 | 0.96 | 0.07 |
| reversed_vs_fixed/poi/effect_at_poi_center | WCLS (MRT logs) | 40 | -0.00307 | -0.00312 | -0.00006 | 0.00334 | 0.95 | 0.15 |
| reversed_vs_fixed/poi/effect_at_poi_center | WCLS (MRT logs) | 80 | -0.00307 | -0.00298 | 0.00009 | 0.00228 | 0.96 | 0.25 |
| reversed_vs_fixed/poi/slope_per_poi | WCLS (MRT logs) | 10 | -0.01000 | -0.01037 | -0.00037 | 0.03807 | 1.00 | 0.00 |
| reversed_vs_fixed/poi/slope_per_poi | WCLS (MRT logs) | 20 | -0.01000 | -0.00933 | 0.00068 | 0.02834 | 0.95 | 0.07 |
| reversed_vs_fixed/poi/slope_per_poi | WCLS (MRT logs) | 40 | -0.01000 | -0.01080 | -0.00080 | 0.01799 | 0.96 | 0.07 |
| reversed_vs_fixed/poi/slope_per_poi | WCLS (MRT logs) | 80 | -0.01000 | -0.01050 | -0.00049 | 0.01333 | 0.96 | 0.11 |
| reversed_vs_fixed/stratum/effect_FMA>=30 | WCLS (MRT logs) | 10 | -0.00040 | -0.00066 | -0.00026 | 0.00748 | 1.00 | 0.00 |
| reversed_vs_fixed/stratum/effect_FMA>=30 | WCLS (MRT logs) | 20 | -0.00040 | -0.00042 | -0.00002 | 0.00536 | 0.96 | 0.03 |
| reversed_vs_fixed/stratum/effect_FMA>=30 | WCLS (MRT logs) | 40 | -0.00040 | -0.00048 | -0.00008 | 0.00377 | 0.95 | 0.06 |
| reversed_vs_fixed/stratum/effect_FMA>=30 | WCLS (MRT logs) | 80 | -0.00040 | -0.00038 | 0.00002 | 0.00255 | 0.95 | 0.06 |
| reversed_vs_fixed/stratum/effect_FMA<30 | WCLS (MRT logs) | 10 | -0.01185 | -0.01207 | -0.00022 | 0.01348 | 1.00 | 0.01 |
| reversed_vs_fixed/stratum/effect_FMA<30 | WCLS (MRT logs) | 20 | -0.01185 | -0.01190 | -0.00004 | 0.00846 | 0.93 | 0.26 |
| reversed_vs_fixed/stratum/effect_FMA<30 | WCLS (MRT logs) | 40 | -0.01185 | -0.01207 | -0.00022 | 0.00591 | 0.94 | 0.49 |
| reversed_vs_fixed/stratum/effect_FMA<30 | WCLS (MRT logs) | 80 | -0.01185 | -0.01177 | 0.00009 | 0.00422 | 0.96 | 0.76 |

## Participants needed for 80 % power (WCLS)

| estimand | true effect | N for 0.8 power | how |
|---|---|---|---|
| adaptive_vs_fixed/marginal/effect | 0.00443 | 101 | extrapolated from N = 80 |
| adaptive_vs_fixed/stratum/effect_FMA>=30 | 0.00397 | 177 | extrapolated from N = 80 |
| adaptive_vs_fixed/stratum/effect_FMA<30 | 0.00559 | 232 | extrapolated from N = 80 |
| reversed_vs_fixed/marginal/effect | -0.00368 | 242 | extrapolated from N = 80 |
| reversed_vs_fixed/stratum/effect_FMA>=30 | -0.00040 | 26379 | extrapolated from N = 80 |
| reversed_vs_fixed/stratum/effect_FMA<30 | -0.01185 | 83 | extrapolated from N = 80 |

Extrapolations use SE ~ 1/sqrt(N) from the largest simulated N and a normal approximation; they are rough guides, not simulated results.
