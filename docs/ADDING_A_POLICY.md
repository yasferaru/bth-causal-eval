# Adding a controller (policy) or an estimator

Everything here is illustrative simulation code. Run `python -m pytest` after each change; a new
regime or estimator must not change any existing number (`tests/test_three.py` pins a fingerprint of the binary
simulation).

## A. A new binary controller (assistance on / off each block)

1. **Name it.** Add the name to `REGIMES` in `model.py`.
2. **Write its assignment rule** as a new `elif regime == "my_policy":` branch inside the block loop of
   `model.simulate`. The branch must set three arrays of length `n` (one entry per participant):
   * `A`: 1.0 if the block is high-assistance, 0.0 otherwise;
   * `prob`: the probability with which this regime gave A = 1, given the history (use 0/1 for a deterministic rule);
   * `trig`: 1.0 where assistance was triggered by low previous effort (drives the co-adaptation term; usually zeros).

   The controller may use only what was known before the decision: `poi` (measured), `e_prev` (previous effort),
   and the block/session index. Do not read `y0`, `y1`, `tau`, `load` or `D` (bad day): they are hidden from a real
   controller, and using them would make the simulated controller cheat.
3. **Randomness.** `rng_pol = stream(seed, "causal_eval", "policy", regime)` is a separate stream per regime name,
   so a new regime cannot shift the draws of any existing one. Draw policy randomness from `u`, as the `mrt` branch does.
4. **Use it.**
   * Proximal study: `simulate("my_policy", n, seed, ModelParams())`. If the rule is randomised with known `prob`,
     WCLS (`estimators.wcls`) is valid on its logs. If it is deterministic or state-contingent, analyse with
     `analysis.exported(sim, require_randomized=False)` and expect the naive estimator's bias.
   * Distal study: no code needed. Pass a `DistalConfig("name", treated_regime, control_regime)` to
     `distal.simulate_distal` / `distal.distal_truth` / `run.distal_study`, with any names from `REGIMES`.
5. **Test it** in `tests/test_causal_eval.py`: probabilities lie in the range you intend, the controller does not
   depend on hidden variables, and the existing fingerprints still pass.

## B. A new three-policy arm

The three-policy regimes (`mrt3`, `obs3`, `adaptive3`) pick a policy index per block from `POLICIES3`
(`adaptive`, `fixed`, `reversed`). Each policy is a column of `a_pol` in `model.simulate`: the assistance level in
[0, 1] it delivers given the POI. To add a fourth policy:

1. extend `POLICIES3`, the `a_pol` columns and `ModelParams.three_probs`;
2. extend `CONTRASTS`, `ACTIONS` and the contrasts in `three.py` (`wcls_multi` already handles K levels);
3. extend the policy-name handling in `export_format.sim_to_export` / `to_analysis3`.

The K-direction question (does lower stiffness mean more help?) is the parameter `ModelParams.k_direction`; the
sign of every policy contrast depends on it.

## C. A new estimator

1. Put it in `estimators.py` with this shape: take arrays `y` (outcome), `A` (treatment), `p` (probability of the
   treatment actually received), `cluster` (participant id) and return an `Est(est, se, lo, hi, df)` with array
   fields. Reuse `_fit` for weighted least squares with participant-clustered sandwich errors and t intervals.
2. Add it to `analysis.one_rep` as one more row: `dict(N=n, seed=seed, estimator="my estimator", estimand=key,
   truth=..., est=..., se=..., lo=..., hi=...)`. `summarise` then reports bias, RMSE, coverage and power for it
   with no further change; `results.csv` and `results.md` pick up the rows.
3. To plot it, add its name to `STYLE` in `figures.py` (marker, face colour, edge colour, label).
4. Test it on a case with a known answer (for example, an MRT with no confounding, where the truth is the effect
   built into the model: `ModelParams().no_confounding()`).

## D. Checklist before you trust a new result

* The truth for the new quantity is computed from potential outcomes in a large simulation (see
  `analysis.compute_truth`), not from the estimator itself.
* The safety envelope is OFF (`ModelParams.envelope3 = False`, `distal.ENVELOPE3_IN_SIMULATION`). A controller that
  needs it must say so in its docstring; do not switch it on silently.
* Seeds and `ModelParams` defaults are unchanged, so earlier results stay reproducible.
