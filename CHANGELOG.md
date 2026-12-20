# Changelog

## v1.0.0 (CALE-AI 2027 camera-ready)

First public release. The code and reference outputs behind the figures and numbers of *"Evaluate the Policy, Not
Just the Device"*.

- Binary and three-policy micro-randomized simulations; naive vs WCLS (Eq. 1); off-policy value; severity moderation.
- Distal ARAT study: Arm A (adaptive) vs Arm B (fixed, dose-matched) is the default (Eq. 2); the original
  submission's MRT-vs-fixed comparison stays available as `LEGACY_MRT_VS_FIXED`.
- `python -m causal_eval.reproduce --quick|--full` regenerates every figure and number and writes `results_summary.md`.
- Reference outputs of the full run in `reference_outputs/full/` (seed 20270101, runtime recorded in `RUN_INFO.md`).
- Safety envelope OFF in all simulations (`ModelParams.envelope3 = False`).
- Self-contained: Python 3.10+, numpy / scipy / pandas / matplotlib / pyarrow / PyYAML only.
