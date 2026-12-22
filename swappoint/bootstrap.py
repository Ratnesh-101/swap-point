"""Bootstrap resampling of matches for win-probability uncertainty."""

from collections import Counter

import numpy as np


def weights(match_ids: list[str], b: int, seed: int) -> dict[str, int]:
    """Draw ``len(match_ids)`` matches with replacement from ``match_ids``.

    Deterministic for a given ``(b, seed)`` pair. Every unique id in
    ``match_ids`` appears as a key (0 if never drawn), so
    ``sum(result.values()) == len(match_ids)`` and all counts are ints >= 0.
    """
    ids = list(match_ids)
    n = len(ids)
    if n == 0:
        return {}
    rng = np.random.default_rng([int(seed), int(b)])
    idx = rng.integers(0, n, size=n)
    drawn = Counter(ids[i] for i in idx.tolist())
    return {mid: int(drawn.get(mid, 0)) for mid in dict.fromkeys(ids)}


def p5(gains) -> float:
    """Fifth percentile (linear interpolation) of bootstrap gains."""
    return float(np.percentile(gains, 5, method="linear"))
