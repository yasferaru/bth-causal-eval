# Causal-evaluation simulation: results

> **ILLUSTRATIVE SIMULATION. Not patient data and not evidence about real patients.** Every model parameter is hand-chosen (`causal_eval/model.py`, `ModelParams`). The numbers show how the estimators behave under the stated mechanisms, nothing more.

Mode `full`: 500 replicates per N, N in [10, 20, 40], extra power-only N [60, 80]. Base seed 20270101. Runtime 153 s. 6 weeks x 3 sessions x 10 blocks = 180 decision points per participant.

Truths: truths from one simulation of 50000 participants per regime (seed 20270101); potential outcomes are known in the simulation, so the true effects are computed directly (projection of the true per-decision effect on the moderators under the MRT data distribution, as in Boruvka et al. 2018).

## 1. Proximal effect of high assistance on next-block voluntary effort (marginal)

| estimator | N | truth | mean est. | bias | RMSE | emp. SD | mean SE | 95% CI coverage | power |
|---|---|---|---|---|---|---|---|---|---|
| WCLS (MRT logs) | 10 | -0.0111 | -0.0117 | -0.0006 | 0.0160 | 0.0160 | 0.0169 | 0.97 | 0.06 |
| WCLS (MRT logs) | 20 | -0.0111 | -0.0113 | -0.0001 | 0.0118 | 0.0118 | 0.0117 | 0.96 | 0.16 |
| WCLS (MRT logs) | 40 | -0.0111 | -0.0109 | 0.0002 | 0.0084 | 0.0084 | 0.0082 | 0.94 | 0.24 |
| WCLS (MRT logs) | 60 | -0.0111 | -0.0117 | -0.0005 | 0.0068 | 0.0068 | 0.0067 | 0.96 | 0.40 |
| WCLS (MRT logs) | 80 | -0.0111 | -0.0112 | -0.0001 | 0.0056 | 0.0056 | 0.0058 | 0.96 | 0.49 |
| naive OLS (adaptive logs) | 10 | -0.0111 | -0.1229 | -0.1118 | 0.1306 | 0.0677 | 0.0514 | 0.48 | 0.63 |
| naive OLS (adaptive logs) | 20 | -0.0111 | -0.1212 | -0.1100 | 0.1205 | 0.0492 | 0.0405 | 0.17 | 0.93 |
| naive OLS (adaptive logs) | 40 | -0.0111 | -0.1253 | -0.1142 | 0.1192 | 0.0343 | 0.0331 | 0.00 | 1.00 |
| naive OLS + observed state (adaptive logs) | 10 | -0.0111 | -0.0228 | -0.0117 | 0.0242 | 0.0211 | 0.0162 | 0.81 | 0.28 |
| naive OLS + observed state (adaptive logs) | 20 | -0.0111 | -0.0250 | -0.0139 | 0.0218 | 0.0168 | 0.0128 | 0.74 | 0.44 |
| naive OLS + observed state (adaptive logs) | 40 | -0.0111 | -0.0286 | -0.0175 | 0.0210 | 0.0117 | 0.0102 | 0.59 | 0.75 |

For the naive estimators the 'power' column is only the rate of rejecting zero with a biased estimate; it is not power for the true effect.

Mean true effect over the decision points the deterministic adaptive policy visited: -0.0108 (close to the MRT estimand, so the naive bias is not a difference of estimands).

## 2. Moderation (WCLS)

| estimand | N | truth | mean est. | bias | RMSE | coverage | power |
|---|---|---|---|---|---|---|---|
| stratum/effect_FMA>=30 | 10 | -0.0348 | -0.0357 | -0.0009 | 0.0135 | 0.99 | 0.33 |
| stratum/effect_FMA>=30 | 20 | -0.0348 | -0.0347 | 0.0001 | 0.0092 | 0.96 | 0.92 |
| stratum/effect_FMA>=30 | 40 | -0.0348 | -0.0344 | 0.0005 | 0.0068 | 0.95 | 1.00 |
| stratum/effect_FMA>=30 | 60 | -0.0348 | -0.0350 | -0.0002 | 0.0055 | 0.95 | 1.00 |
| stratum/effect_FMA>=30 | 80 | -0.0348 | -0.0348 | 0.0000 | 0.0047 | 0.95 | 1.00 |
| stratum/effect_FMA<30 | 10 | 0.0478 | 0.0487 | 0.0009 | 0.0233 | 0.95 | 0.34 |
| stratum/effect_FMA<30 | 20 | 0.0478 | 0.0476 | -0.0001 | 0.0169 | 0.93 | 0.70 |
| stratum/effect_FMA<30 | 40 | 0.0478 | 0.0478 | 0.0000 | 0.0105 | 0.95 | 0.98 |
| stratum/effect_FMA<30 | 60 | 0.0478 | 0.0475 | -0.0003 | 0.0087 | 0.96 | 1.00 |
| stratum/effect_FMA<30 | 80 | 0.0478 | 0.0473 | -0.0004 | 0.0075 | 0.95 | 1.00 |
| poi/effect_at_poi_center | 10 | -0.0206 | -0.0210 | -0.0004 | 0.0147 | 0.98 | 0.08 |
| poi/effect_at_poi_center | 20 | -0.0206 | -0.0207 | -0.0001 | 0.0106 | 0.96 | 0.44 |
| poi/effect_at_poi_center | 40 | -0.0206 | -0.0203 | 0.0003 | 0.0077 | 0.94 | 0.74 |
| poi/slope_per_poi | 10 | 0.1472 | 0.1437 | -0.0034 | 0.0358 | 1.00 | 0.72 |
| poi/slope_per_poi | 20 | 0.1472 | 0.1456 | -0.0015 | 0.0252 | 0.97 | 1.00 |
| poi/slope_per_poi | 40 | 0.1472 | 0.1455 | -0.0017 | 0.0190 | 0.95 | 1.00 |

## 3. Off-policy value of the fixed policy (standard K, A = 0) from the MRT logs

* one-step truth (DR estimand: fixed used at one decision point, MRT history): 0.7069
* long-run truth (regime c: fixed policy for the whole trial): 0.7679

| estimator | target | N | truth | mean est. | bias | RMSE | coverage |
|---|---|---|---|---|---|---|---|
| DR off-policy (MRT logs) | one_step | 10 | 0.7069 | 0.7065 | -0.0004 | 0.0384 | 0.96 |
| DR off-policy (MRT logs) | one_step | 20 | 0.7069 | 0.7074 | 0.0005 | 0.0301 | 0.93 |
| DR off-policy (MRT logs) | one_step | 40 | 0.7069 | 0.7073 | 0.0004 | 0.0197 | 0.96 |
| DR off-policy (MRT logs) | long_run | 10 | 0.7679 | 0.7065 | -0.0614 | 0.0724 | 0.75 |
| DR off-policy (MRT logs) | long_run | 20 | 0.7679 | 0.7074 | -0.0605 | 0.0676 | 0.48 |
| DR off-policy (MRT logs) | long_run | 40 | 0.7679 | 0.7073 | -0.0606 | 0.0638 | 0.16 |
| IPW off-policy (MRT logs) | one_step | 10 | 0.7069 | 0.7064 | -0.0006 | 0.0387 | n/a |
| IPW off-policy (MRT logs) | one_step | 20 | 0.7069 | 0.7074 | 0.0004 | 0.0303 | n/a |
| IPW off-policy (MRT logs) | one_step | 40 | 0.7069 | 0.7072 | 0.0002 | 0.0198 | n/a |

The DR estimate is right for its own (one-step) estimand and misses the long-run value, because running a policy for weeks changes reliance and learned contingencies (carry-over the proximal estimand ignores). That gap is the argument for the outer dose-matched RCT.

## 4. Trajectories (Fig. 4)

| policy | assisted share of blocks | unassisted probe, session 1 | session 18 | gap, session 1 | gap, session 18 |
|---|---|---|---|---|---|
| adaptive | 0.487 | 0.478 | 0.509 | 0.034 | 0.035 |
| fixed_dose_matched | 0.488 | 0.477 | 0.524 | 0.034 | 0.037 |
| fixed | 0.000 | 0.490 | 0.560 | 0.021 | 0.000 |

## 5. POI-validity sensitivity (beta-blocker / autonomic dysfunction excluded)

Scenario: 30% of participants have a blunted, noisy measured POI (ILLUSTRATIVE); N = 40, 200 replicates. True POI-moderation slope among valid-POI participants 0.1474; over everyone's measured POI 0.1062.

| estimand | mean estimate, all | mean estimate, flagged excluded | share of replicates where the conclusion changes |
|---|---|---|---|
| marginal/effect | -0.0118 | -0.0115 | 0.24 |
| poi/effect_at_poi_center | -0.0171 | -0.0208 | 0.19 |
| poi/slope_per_poi | 0.1046 | 0.1457 | 0.00 |
| stratum/effect_FMA<30 | 0.0457 | 0.0476 | 0.10 |
| stratum/effect_FMA>=30 | -0.0349 | -0.0353 | 0.01 |

## 6. Distal outcomes by outer arm (baseline-adjusted LMM; no change scores, Hawe et al. 2019)

200 simulated two-arm trials, 40 per arm. Truth = paired difference of the same simulated participants under both arms.

| outcome / time point | true arm effect | mean estimate | emp. SD | 95% CI coverage | rejection rate |
|---|---|---|---|---|---|
| arat/end_of_intervention | -0.062 | -0.014 | 1.286 | 0.99 | 0.01 |
| arat/month_3 | -0.049 | -0.043 | 1.657 | 0.94 | 0.06 |
| arat/month_6 | -0.043 | -0.072 | 1.865 | 0.91 | 0.09 |
| fma_ue/end_of_intervention | -0.055 | -0.020 | 1.004 | 0.99 | 0.01 |
| fma_ue/month_3 | -0.047 | -0.039 | 1.385 | 0.93 | 0.07 |
| fma_ue/month_6 | -0.043 | -0.046 | 1.406 | 0.92 | 0.09 |

HTE (exploratory, 8 null moderators): family-wise false-positive rate 0.28 with raw p < 0.05, 0.03 after Holm.


## Parameters (all ILLUSTRATIVE)

```json
{
 "n_weeks": 6,
 "sessions_per_week": 3,
 "blocks_per_session": 10,
 "onset_offset_weeks": [
  2.0,
  8.0
 ],
 "fm0_noise_sd": 5.0,
 "subgroup_slope": 4.0,
 "eta": [
  0.1,
  0.6
 ],
 "dose_half": 100.0,
 "reps_per_block": 20.0,
 "fma_cutoff": 30.0,
 "e0_mean": 0.55,
 "e0_sd": 0.08,
 "b_cap": 0.25,
 "slack_mean_mild": 0.08,
 "slack_mean_severe": 0.01,
 "slack_sd": 0.03,
 "gamma": 0.1,
 "poi_center": 0.5,
 "lam": 0.1,
 "rho_rel": 0.05,
 "delta_bad": 0.1,
 "p_bad": 0.25,
 "ar": 0.3,
 "effort_noise_sd": 0.08,
 "kappa": [
  0.0,
  0.1
 ],
 "l_decay": 0.1,
 "a0": -0.6,
 "a_ch": 2.0,
 "a_cap": 1.0,
 "a_eff": 1.5,
 "a_bad": 1.2,
 "poi_noise_sd": 0.5,
 "challenge": [
  0.2,
  0.8
 ],
 "poi_threshold": 0.6,
 "effort_threshold": 0.45,
 "mrt_p_high_poi": 0.7,
 "mrt_p_low_poi": 0.3,
 "p_clip": [
  0.1,
  0.9
 ],
 "h_assist": 0.2,
 "autonomic_prevalence": 0.0,
 "autonomic_poi_gain": 0.3,
 "autonomic_poi_noise_mult": 2.5,
 "k_direction": "gt",
 "three_probs": [
  0.4,
  0.4,
  0.2
 ],
 "fixed_assist": null,
 "envelope3": false
}
```
