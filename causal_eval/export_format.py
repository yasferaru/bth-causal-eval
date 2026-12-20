"""Role: the bridge between simulated and real data. A simulated trial is written in the same export format a real
trial uses (parquet tables + manifest, vendored schema), then read back by `to_analysis` / `to_analysis3`, so the
analysis code never knows whether the data are simulated. Reading, writing and schema conformance live here.

`schema/trial_export.v1.json` is the vendored export schema; integration with the system that produces real
exports is through files only.

* `sim_to_export(sim)`         simulated trial -> export tables (decision_points etc.), schema-conformant
* `write_export / read_export` parquet + manifest, the same layout a real trial export would use
* `to_analysis(df, ...)`       export decision_points -> the arrays the WCLS / naive estimators use

The Monte Carlo (`analysis.one_rep`) and `analyze_export` both go through `to_analysis`, so simulated and real
exports are analysed by the same code. The simulated export stores the simulated voluntary-effort index in
`prox_voluntary_work_ratio` (marked `prox_kinematics_source = "simulated"`).

`conform` and the manifest writer enforce the schema in `schema/trial_export.v1.json` (reduced to the tables and
columns this repository uses).
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from causal_eval.model import SimResult

SCHEMA_PATH = Path(__file__).resolve().parent / "schema" / "trial_export.v1.json"
SIM_ACTIONS = ("high_assistance", "standard")
SIM_POLICY_VERSION = "causal_eval-sim/1"


@lru_cache(maxsize=1)
def load_schema() -> dict:
    """The vendored export schema (cached)."""
    return json.loads(SCHEMA_PATH.read_text())


def table_columns(table: str) -> list[dict]:
    """Column specifications of an export table (following schema aliases)."""
    cols = load_schema()["tables"][table]["columns"]
    if isinstance(cols, str):
        return table_columns(cols.split(":", 1)[1])
    return cols


def conform(df: pd.DataFrame, table: str, flags: dict | None = None) -> pd.DataFrame:
    """Schema order and dtypes; unknown columns are an error."""
    flags = flags or {}
    cols = [c for c in table_columns(table) if not c.get("only_with_flag") or flags.get(c["only_with_flag"])]
    names = [c["name"] for c in cols]
    extra = set(df.columns) - set(names)
    if extra:
        raise ValueError(f"{table}: columns not in the export schema: {sorted(extra)}")
    out = pd.DataFrame({n: df[n] if n in df.columns else pd.Series([None] * len(df), dtype="object")
                        for n in names}, index=df.index).reset_index(drop=True)
    for c in cols:
        out[c["name"]] = out[c["name"]].astype(c["dtype"])
        if not c["nullable"] and out[c["name"]].isna().any():
            raise ValueError(f"{table}.{c['name']} must not be null")
    return out


# ---------------------------------------------------------------------------
# simulated trial -> export
# ---------------------------------------------------------------------------

def sim_to_export(sim: SimResult, outer_arm: str = "adaptive_mrt", sessions_per_week: int = 3,
                  id_offset: int = 0) -> dict[str, pd.DataFrame]:
    """SimResult -> export tables. Pseudonyms are synthetic ("P_" + zero-padded index) so the participant order
    of the simulation is kept; nothing here is or derives from a real identifier."""
    n, T = sim.y.shape
    i = np.repeat(np.arange(n), T) + id_offset
    s = np.tile(sim.session, n)
    j = np.tile(sim.block, n)
    if sim.pi is not None:   # three-policy regimes (real policy names and probabilities)
        from causal_eval.model import POLICIES3
        P3 = sim.p3.reshape(-1, 3)
        randomized = (P3.max(axis=1) < 1.0).reshape(sim.p.shape)
        A = sim.A.ravel()
        p = sim.p.ravel()
        chosen = np.array(POLICIES3)[sim.pi.ravel()]
        uniq: dict[tuple, str] = {}
        p_json = []
        for row in map(tuple, P3):
            if row not in uniq:
                uniq[row] = json.dumps({k: float(v) for k, v in zip(POLICIES3, row, strict=False)})
            p_json.append(uniq[row])
    else:
        randomized = (sim.p > 0) & (sim.p < 1)
        A = sim.A.ravel()
        p = sim.p.ravel()
        chosen = np.where(A == 1, SIM_ACTIONS[0], SIM_ACTIONS[1])
        p_json = [json.dumps({SIM_ACTIONS[0]: float(pv), SIM_ACTIONS[1]: float(1 - pv)}) for pv in p]
    y = sim.y.ravel()
    df = pd.DataFrame({
        "participant_pseudonym": [f"P_{k:016x}" for k in i],
        "session_pseudonym": [f"S_{a:08x}{b:08x}" for a, b in zip(i, s, strict=False)],
        "participant_session_index": s + 1,
        "decision_id": [f"sim-{a}-{t}" for a, t in zip(i, np.tile(np.arange(T), n), strict=False)],
        "day": s * 7.0 / sessions_per_week,
        "block_index": j,
        "block_type": "standard",
        "is_decision_point": True,
        "available": True,
        "randomized": randomized.ravel(),
        "outer_arm": outer_arm,
        "stratum_fma_ue_band": np.where(np.repeat(sim.severe, T), "<30", ">=30"),
        "poi": sim.poi.ravel(),
        "chosen_policy": chosen,
        "p_effective_json": p_json,
        "policy_version": SIM_POLICY_VERSION,
        "algorithm_version": "causal_eval simulation (ILLUSTRATIVE)",
        "prox_voluntary_work_ratio": y,
        "prox_kinematics_source": "simulated",
        "proximal_outcomes_version": "causal_eval-sim/1",
    })
    df["p_chosen"] = (np.where(randomized.ravel(), p, 1.0) if sim.pi is not None
                      else np.where(randomized.ravel(), np.where(A == 1, p, 1 - p), 1.0))
    # previous block of the same participant, null for the first block
    df["prev_outcome"] = df.groupby("participant_pseudonym", sort=False)["prox_voluntary_work_ratio"].shift(1)
    dp = conform(df, "decision_points")
    empty = {"clinical_assessments": conform(pd.DataFrame(), "clinical_assessments")}
    tr = sim.traits
    flag = tr.autonomic if tr.autonomic is not None else np.zeros(n, bool)
    base = conform(pd.DataFrame({
        "participant_pseudonym": [f"P_{k + id_offset:016x}" for k in range(n)],
        "fma_ue_score": tr.fm_start, "fma_ue_band": np.where(sim.severe, "<30", ">=30"),
        "beta_blocker": flag, "autonomic_dysfunction": flag}), "baseline_moderators")
    return {"decision_points": dp, "baseline_moderators": base, **empty}


def write_export(tables: dict[str, pd.DataFrame], out: Path, provenance: dict) -> dict:
    """Parquet per table + manifest.json (with row counts and sha256)."""
    out.mkdir(parents=True, exist_ok=True)
    schema = load_schema()
    files = {}
    for name, t in schema["tables"].items():
        if t.get("only_with_flag"):
            continue
        df = conform(tables.get(name, pd.DataFrame()), name)
        path = out / t["file"]
        df.to_parquet(path, index=False)
        files[t["file"]] = {"rows": len(df), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    manifest = {"format": schema["format"], "schema_version": schema["schema_version"], "flags": {},
                "provenance": provenance, "files": files,
                "warnings": ["SIMULATED data (causal_eval): not patient data"]}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def _check_manifest(path: Path) -> dict:
    manifest = json.loads((path / "manifest.json").read_text())
    schema = load_schema()
    if manifest.get("format") != schema["format"] or manifest.get("schema_version") != schema["schema_version"]:
        raise ValueError(f"{path}: export is {manifest.get('format')} {manifest.get('schema_version')}, this code "
                         f"reads {schema['format']} {schema['schema_version']}")
    return manifest


def read_export(path: Path) -> tuple[pd.DataFrame, dict]:
    """decision_points + manifest of an export folder; checks format and schema version."""
    manifest = _check_manifest(path)
    df = pd.read_parquet(path / "decision_points.parquet")
    return conform(df, "decision_points"), manifest


def read_table(path: Path, table: str) -> pd.DataFrame:
    """Any table of an export folder (empty, schema-conformant frame if the file is absent)."""
    _check_manifest(path)
    f = path / load_schema()["tables"][table]["file"]
    return conform(pd.read_parquet(f) if f.exists() else pd.DataFrame(), table)


# ---------------------------------------------------------------------------
# export -> analysis arrays (the ONE path used for simulated and real data)
# ---------------------------------------------------------------------------

def _p_of(p_json: pd.Series, action: str) -> np.ndarray:
    uniq = {u: float(json.loads(u).get(action, 0.0)) for u in p_json.dropna().unique()}
    return p_json.map(uniq).to_numpy(dtype=float)


def to_analysis(df: pd.DataFrame, treatment: str, outcome: str = "prox_voluntary_work_ratio",
                require_randomized: bool = True, allow_simulated: bool = True) -> dict[str, np.ndarray]:
    """Rows used: (randomized, if required) AND outcome, POI and prev_outcome present.
    A = 1{chosen_policy == treatment}; p = P(treatment) from p_effective_json (randomized rows).
    Controls/moderators then come from analysis.controls / analysis.moderators."""
    if not allow_simulated and (df["prox_kinematics_source"] == "simulated").any():
        raise ValueError("export contains blocks with SIMULATED kinematics; pass allow_simulated=True only for "
                         "simulation studies")
    m = (df[outcome].notna() & df["poi"].notna() & df["prev_outcome"].notna()
         & df["participant_session_index"].notna())
    if require_randomized:
        m &= df["randomized"].fillna(False).astype(bool)
    d = df[m].sort_values(["participant_pseudonym", "participant_session_index", "block_index"], kind="stable")
    codes, _ = pd.factorize(d["participant_pseudonym"], sort=False)
    max_idx = float(df["participant_session_index"].max())
    out = {
        "y": d[outcome].to_numpy(dtype=float),
        "A": (d["chosen_policy"] == treatment).to_numpy(dtype=float),
        "p": _p_of(d["p_effective_json"], treatment) if require_randomized else
        (d["chosen_policy"] == treatment).to_numpy(dtype=float),
        "poi": d["poi"].to_numpy(dtype=float),
        "e_prev": d["prev_outcome"].to_numpy(dtype=float),
        "session": ((d["participant_session_index"].to_numpy(dtype=float) - 1.0) / max_idx),
        "severe": (d["stratum_fma_ue_band"] == "<30").to_numpy(dtype=float),
        "cluster": codes.astype(int),
    }
    return out


def to_analysis3(df: pd.DataFrame, actions: tuple[str, ...] = ("adaptive", "reversed"), reference: str = "fixed",
                 outcome: str = "prox_voluntary_work_ratio", require_randomized: bool = True,
                 require_all_available: bool = True, allow_simulated: bool = True) -> dict[str, np.ndarray]:
    """Export -> arrays for the multinomial WCLS. D[:, k] = 1{chosen == actions[k]}, P[:, k] = its
    randomisation probability, p_ref = P(reference). With require_all_available, only decision points where every
    policy had probability > 0 enter (e.g. a safety envelope removing `reversed` in OVERLOAD), so both contrasts
    are estimated over the same states. Same rows and covariates as to_analysis."""
    if not allow_simulated and (df["prox_kinematics_source"] == "simulated").any():
        raise ValueError("export contains blocks with SIMULATED kinematics")
    m = (df[outcome].notna() & df["poi"].notna() & df["prev_outcome"].notna()
         & df["participant_session_index"].notna())
    if require_randomized:
        m &= df["randomized"].fillna(False).astype(bool)
    d = df[m].sort_values(["participant_pseudonym", "participant_session_index", "block_index"], kind="stable")
    names = (*actions, reference)
    probs = np.column_stack([_p_of(d["p_effective_json"], a) for a in names]) if len(d) else np.zeros((0, len(names)))
    if require_all_available and len(d):
        keep = (probs > 0).all(axis=1)
        d, probs = d[keep], probs[keep]
    codes, _ = pd.factorize(d["participant_pseudonym"], sort=False)
    max_idx = float(df["participant_session_index"].max())
    return {
        "y": d[outcome].to_numpy(dtype=float),
        "D": np.column_stack([(d["chosen_policy"] == a).to_numpy(dtype=float) for a in actions]) if len(d)
        else np.zeros((0, len(actions))),
        "P": probs[:, : len(actions)], "p_ref": probs[:, -1],
        "chosen": d["chosen_policy"].to_numpy(), "actions": actions, "reference": reference,
        "poi": d["poi"].to_numpy(dtype=float), "e_prev": d["prev_outcome"].to_numpy(dtype=float),
        "session": ((d["participant_session_index"].to_numpy(dtype=float) - 1.0) / max_idx),
        "severe": (d["stratum_fma_ue_band"] == "<30").to_numpy(dtype=float),
        "cluster": codes.astype(int),
    }
