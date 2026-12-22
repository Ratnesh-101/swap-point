"""Ball-level feature preparation for the swappoint outcome model."""

import numpy as np
import pandas as pd

BUCKETS = (0, 5, 10, 20, 30)
RUNS = (0, 1, 2, 3, 4, 6, 0)

_ILLEGAL_Y = -1
_WICKET_Y = 6
_RR_CAP = 36.0

# clipped runs_batter 0..6 -> class index (5 -> 4, 6 -> 5)
_RUNS_TO_Y = np.array([0, 1, 2, 3, 4, 4, 5], dtype=np.int64)


def bucket_index(balls_faced: int | np.ndarray | pd.Series) -> int | np.ndarray:
    """Map balls faced to 0..4 via BUCKETS lower edges; negatives clamp to 0."""
    vals = balls_faced.to_numpy() if isinstance(balls_faced, pd.Series) else balls_faced
    idx = np.searchsorted(BUCKETS, np.clip(vals, 0, None), side="right") - 1
    if np.ndim(vals) == 0:
        return int(idx)
    return idx.astype(np.int64)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with y, rrr and bucket columns added."""
    out = df.copy()
    if len(out) == 0:
        out["y"] = pd.Series(dtype="int64", index=out.index)
        out["rrr"] = pd.Series(dtype="float64", index=out.index)
        out["bucket"] = pd.Series(dtype="int64", index=out.index)
        return out

    illegal = (
        ~out["legal"].to_numpy(dtype=bool)
        | (out["wides"].to_numpy() > 0)
        | (out["noballs"].to_numpy() > 0)
    )
    is_wicket = out["is_wicket"].to_numpy(dtype=bool)
    if "wicket_type" in out.columns:
        # "retired out" happens after the ball was bowled normally, so such
        # deliveries keep their runs_batter class instead of the wicket class.
        retired_out = (
            out["wicket_type"].fillna("").astype(str).eq("retired out").to_numpy(dtype=bool)
        )
        is_wicket = is_wicket & ~retired_out
    runs = np.clip(out["runs_batter"].fillna(0).to_numpy(np.int64), 0, 6)
    y = np.where(illegal, _ILLEGAL_Y, np.where(is_wicket, _WICKET_Y, _RUNS_TO_Y[runs]))
    y = y.astype(np.int64)

    balls_left = np.maximum(out["legal_balls_left"].to_numpy(np.int64), 1)
    rrr = np.clip(6.0 * out["runs_needed"].to_numpy(np.float64) / balls_left, 0.0, _RR_CAP)

    out["y"] = y
    out["rrr"] = rrr
    out["bucket"] = bucket_index(out["batter_balls"])
    return out
