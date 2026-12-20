"""The single reproduction entry point: its figure/table map names real functions, and a tiny run end to end."""
import importlib
import json

import pytest

from causal_eval import reproduce, run


def test_paper_map_points_at_real_functions():
    for _item, _file, func in reproduce.PAPER_MAP:
        for ref in func.split(","):
            name = ref.strip().split("(")[0]
            if name.count(".") != 1:
                continue
            mod, attr = name.split(".")
            assert hasattr(importlib.import_module(f"causal_eval.{mod}"), attr), name


def test_reproduce_end_to_end_tiny(tmp_path, monkeypatch):
    tiny = dict(reps=3, Ns=(10,), power_Ns=(), n_truth=2000, n_traj=50, sens_reps=2, distal_reps=2, distal_n=20,
                distal_truth_n=500)
    monkeypatch.setitem(run.MODES, "quick", tiny)
    monkeypatch.setitem(run.THREE_MODES, "quick", dict(reps=3, Ns=(10,), n_truth=2000))
    reproduce.main(["--quick", "--out", str(tmp_path)])
    for name in ("results.csv", "results_three.csv", "results_sensitivity_distal.json", "distal_legacy.json",
                 "results_summary.md", "results_summary.json", "fig1_naive_vs_wcls.pdf", "fig1b_three_naive_vs_wcls.pdf"):
        assert (tmp_path / name).exists(), name
    summary = json.loads((tmp_path / "results_summary.json").read_text())
    assert summary["safety_envelope_simulated"] is False and summary["envelope3_param"] is False
    assert set(summary["distal"]) == {"arm_a_vs_arm_b", "legacy_mrt_vs_fixed"}
    assert "OFF" in (tmp_path / "results_summary.md").read_text()


def test_mutually_exclusive_modes():
    with pytest.raises(SystemExit):
        reproduce.main(["--quick", "--full"])
