"""Unpenalised logistic baseline for the chase win probability."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


_FEATURES = ("runs_needed", "legal_balls_left", "wickets_lost")


def fit(df: pd.DataFrame, seasons: list[int] | set[int]) -> Pipeline:
    """Fit the over-start baseline on chases from the given seasons.

    Training rows are the first delivery of each over 6..20 of every match,
    in delivery order. The label is 1 when the chase won, i.e. on the last
    delivery of the match ``runs_needed - runs_total <= 0`` (0 otherwise).
    """
    sub = df[df["season"].isin(seasons)]
    train = sub[sub["over"].between(6, 20)].drop_duplicates(
        subset=["match_id", "over"], keep="first"
    )
    final = df.drop_duplicates(subset="match_id", keep="last")
    won = ((final["runs_needed"] - final["runs_total"]) <= 0).astype(int)
    labels = dict(zip(final["match_id"], won))
    y = train["match_id"].map(labels).to_numpy(dtype=int)
    X = train[list(_FEATURES)].to_numpy(dtype=float)
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1e12, max_iter=1000)),
        ]
    )
    model.fit(X, y)
    return model


def predict(model, runs_needed, balls_left, wkts) -> np.ndarray:
    """Predict chase win probabilities; scalars or 1D array-likes -> (n,) float."""
    rn, bl, wk = np.broadcast_arrays(
        np.asarray(runs_needed, dtype=float),
        np.asarray(balls_left, dtype=float),
        np.asarray(wkts, dtype=float),
    )
    X = np.column_stack([rn.ravel(), bl.ravel(), wk.ravel()])
    return np.asarray(model.predict_proba(X)[:, 1], dtype=float)
