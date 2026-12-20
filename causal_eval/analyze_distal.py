"""Role: command-line distal analysis (Eq. 2) of a trial export with the frozen pre-registered specification
(prereg/distal_analysis.yaml); the same `distal.analyze_export_dir` the simulation study calls.

    python -m causal_eval.analyze_distal --in <export dir>

Baseline-adjusted random-intercept LMM for ARAT (primary) and FMA-UE by outer arm at end of intervention, 3 and
6 months, adjusted for FMA-UE stratum and days post-stroke; exploratory HTE (Holm). No change scores and no
proportional-recovery analyses (Hawe et al. 2019). Writes <dir>/distal_analysis.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from causal_eval.distal import analyze_export_dir


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="path", required=True, type=Path)
    a = ap.parse_args(argv)
    try:
        res = analyze_export_dir(a.path)
    except ValueError as exc:
        print(f"analysis refused: {exc}", file=sys.stderr)
        return 2
    (a.path / "distal_analysis.json").write_text(json.dumps(res, indent=1, default=float))
    for inst, o in res["outcomes"].items():
        if "error" in o:
            print(f"{inst}: {o['error']}")
            continue
        for x in o["lmm"]:
            print(f"{inst:7s} {x['time_point']:20s} arm effect {x['arm_effect']:+.2f} "
                  f"[{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}]")
    for h in res["hte"]["tests"]:
        if h.get("p_raw") is not None:
            print(f"  HTE {h['moderator']:24s} p {h['p_raw']:.3f}  Holm {h['p_holm']:.3f}  (exploratory)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
