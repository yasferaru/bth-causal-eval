"""Role: the few helpers every other module needs (named random streams, recovery curve, severity draw, training
increment), kept here so the package has no dependency outside this folder. Streams make runs reproducible:
the same (seed, names) path always gives the same draws, and adding a component never shifts another's draws.

Everything here is ILLUSTRATIVE: the recovery-subgroup values are literature-style guesses to be verified against
van der Vliet et al., Ann Neurol 2020;87:383-393, and the severity distribution is a guess.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

FM_MAX = 66.0  # Fugl-Meyer upper-extremity motor score maximum (Fugl-Meyer et al. 1975)

# Five recovery subgroups (r_k, tau_k in weeks), after van der Vliet et al. 2020. Values to be verified.
RECOVERY_SUBGROUPS: tuple[tuple[float, float], ...] = (
    (0.09, 5.3),
    (0.46, 10.1),
    (0.86, 9.8),
    (0.89, 2.7),
    (0.93, 1.2),
)


def _key(name: str) -> int:
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:4], "little")


def stream(seed: int, *names: str) -> np.random.Generator:
    """Named, independent random stream: a Generator that depends only on `seed` and the `names` path.

    Adding a component never shifts the draws of another one, so regimes compared on the same seed share
    their noise.
    """
    if seed < 0:
        raise ValueError("seed must be non-negative")
    ss = np.random.SeedSequence(entropy=seed, spawn_key=tuple(_key(n) for n in names))
    return np.random.Generator(np.random.PCG64(ss))


def draw_severity(rng: np.random.Generator) -> float:
    """Latent impairment in [0, 1] (larger = more impaired); Beta(2, 2), a guess."""
    return float(rng.beta(2.0, 2.0))


def subgroup_probs(severity: float, slope: float, n: int = 5) -> np.ndarray:
    """P(recovery subgroup k | severity): higher severity shifts mass to poorer recovery (low k). Guessed shape."""
    k = np.arange(n, dtype=float) - (n - 1) / 2.0
    w = np.exp(slope * (0.5 - severity) * k)
    return np.asarray(w / w.sum(), dtype=float)


def fm_spontaneous(fm0: float, r: float, tau_weeks: float, weeks_since_onset: float) -> float:
    """Spontaneous-recovery curve (mixture component): FM0 + r (66 - FM0) (1 - exp(-t / tau)), capped at 66."""
    return min(FM_MAX, fm0 + r * (FM_MAX - fm0) * (1.0 - math.exp(-max(weeks_since_onset, 0.0) / tau_weeks)))


def fm_increment(dose: float, eta: float, dose_half: float) -> float:
    """Training gain per session: eta * dose / (dose + dose_half) (saturating; 0 at zero dose)."""
    return eta * dose / (dose + dose_half) if dose > 0 else 0.0
