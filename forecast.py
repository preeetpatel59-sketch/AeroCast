"""CS771 Mini-Project 1 - Part 5 submission.

forecast(history, issue_time) -> pd.Series of 468 PM2.5 forecasts for issue_time + 24 h.

Model (fitted once in notebook.ipynb, Cell 33, on all 12:00 targets 9 Jan - 30 Nov 2024; never refitted here):
equal-weight blend of (1) standardised ridge, (2) log ridge with smearing correction, (3) extra trees predicting the
change from the reading at the issue time; the blend is then mixed with a small share of persistence (weight stored
in the model).

The fitted parameters are stored as plain numpy arrays in model_arrays.npz (no pickle), so forecast() needs only
numpy and pandas and does not depend on the scikit-learn version installed by the grader. The notebook checks
that this numpy implementation reproduces the scikit-learn models to within 1e-8.
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STATIONS = pd.read_csv(HERE / "bihar_stations.csv", dtype={"sensor_id": str}).set_index("sensor_id")
IDS = list(STATIONS.index)
_Z = np.load(HERE / "model_arrays.npz", allow_pickle=False)
A = {k: _Z[k] for k in _Z.files}
COLS = [str(c) for c in A["cols"]]                  # ridge / log-ridge inputs
ET_COLS = [str(c) for c in A["et_cols"]]            # extra-trees inputs (same as COLS for this model)
PERSIST_W = float(A["persist_w"])
HISTORY_HOURS = 336                                  # 14 days (exponentially weighted means)

# Station geometry (assignment km formula), computed once at import
_x = ((STATIONS["longitude"] - 85.5) * 100.3).to_numpy()
_y = ((STATIONS["latitude"] - 25.7) * 110.6).to_numpy()
_dist = np.hypot(_x[:, None] - _x[None, :], _y[:, None] - _y[None, :])
np.fill_diagonal(_dist, np.inf)
NBR10 = np.argsort(_dist, axis=1)[:, :10]


def _radius_weights(r_km):
    # Row-normalised averaging matrix; a station with no neighbour inside r_km uses its 10 nearest instead
    M = (_dist <= r_km).astype(float)
    for k in np.where(M.sum(axis=1) == 0)[0]:
        M[k, NBR10[k]] = 1.0
    return M / M.sum(axis=1, keepdims=True)


RADII = {r: _radius_weights(r) for r in (25, 50, 100)}


def extended_features(past, issue_time):
    """past: hourly readings up to and including the issue time (rows = hours, last row = t).
    Must stay identical to extended_features() in the notebook (Cell 16)."""
    w = past[-168:]
    w14 = past[-336:] if len(past) >= 336 else np.vstack([np.repeat(past[:1], 336 - len(past), axis=0), past])
    now, mean24, n = w[-1], w[-24:].mean(axis=0), w.shape[1]
    full = lambda value: np.full(n, value)
    f = {f"lag_{k}h": w[-1 - k] for k in range(24)}
    f["nbr10_now"] = now[NBR10].mean(axis=1)
    f["nbr10_mean_24h"] = w[-24:][:, NBR10].mean(axis=(0, 2))
    f["nbr10_change_1d"] = (now - w[-25])[NBR10].mean(axis=1)
    f["nbr10_max_now"] = now[NBR10].max(axis=1)
    for r, M in RADII.items():
        f[f"r{r}_now"], f[f"r{r}_mean_24h"] = M @ now, M @ mean24
    net = w.mean(axis=1)
    f["network_now"], f["network_mean_24h"], f["network_mean_7d"] = full(net[-1]), full(net[-24:].mean()), full(net.mean())
    f["network_change_1d"], f["network_std_now"] = full(net[-1] - net[-25]), full(now.std())
    for k in range(1, 7):
        f[f"same_hour_{k}d"] = w[-1 - 24 * k]
        f[f"day_mean_{k}d_ago"] = w[-24 * (k + 1):-24 * k].mean(axis=0)
    f["mean_7d"] = w.mean(axis=0)
    for hl in (1, 3, 7):                                   # exponentially weighted mean, half-life hl days, last 14 days
        wt = 0.5 ** (np.arange(336)[::-1] / (24 * hl))
        f[f"ewm_hl{hl}d"] = (wt / wt.sum()) @ w14
    f["change_1d"], f["change_3h"] = now - w[-25], now - w[-4]
    f["day_mean_change"] = mean24 - f["day_mean_1d_ago"]
    d = (issue_time.normalize() - pd.Timestamp("2024-01-01")).days
    f["sin_doy"], f["cos_doy"], f["dow"] = full(np.sin(2 * np.pi * d / 365)), full(np.cos(2 * np.pi * d / 365)), full(issue_time.dayofweek)
    return pd.DataFrame(f)


def prepare_history(history, issue_time):
    """Readings at or before issue_time, in station order, as a float array with >= 168 rows.
    (336 rows are kept: the exponentially weighted means look back 14 days.)
    The provided data have no gaps, so on normal input this only selects and orders columns. Defensive handling,
    used only if the evaluator's history is unusual: missing station columns or NaN/inf values are filled from the
    station's own last reading (forward fill), then its next reading, then its 10 nearest stations, then the network
    mean; a history shorter than 336 h is padded with its first row. Nothing after issue_time is used."""
    h = history.copy()
    h.columns = h.columns.astype(str)
    h = h.sort_index().loc[:issue_time].reindex(columns=IDS)
    past = h.to_numpy(dtype=float)[-HISTORY_HOURS:]
    if not np.isfinite(past).all():
        warnings.warn("history contains missing/non-finite values; filling them (see prepare_history)")
        past = pd.DataFrame(np.where(np.isfinite(past), past, np.nan)).ffill().bfill().to_numpy()
        if np.isnan(past).any():
            nbr = np.nanmean(past[:, NBR10], axis=2) if np.isfinite(past).any() else past
            past = np.where(np.isnan(past), nbr, past)
            rowmean = np.nanmean(past, axis=1, keepdims=True) if np.isfinite(past).any() else np.zeros((len(past), 1))
            past = np.where(np.isnan(past), rowmean, past)
            past = np.nan_to_num(past, nan=float(np.nanmean(past)) if np.isfinite(past).any() else 0.0)
    if len(past) < HISTORY_HOURS:
        past = np.vstack([np.repeat(past[:1], HISTORY_HOURS - len(past), axis=0), past])
    return past


# ---------------------------------------------------------------- numpy implementations of the fitted models
_LOG_COLS = np.array(["change" not in c and c not in ("sin_doy", "cos_doy", "dow") for c in COLS])


def _ridge(X):
    return np.clip(((X - A["lin_mean"]) / A["lin_scale"]) @ A["lin_coef"] + A["lin_intercept"], 0, None)


def _log_ridge(X):
    Z = X.copy()
    Z[:, _LOG_COLS] = np.log1p(Z[:, _LOG_COLS])
    z = ((Z - A["log_mean"]) / A["log_scale"]) @ A["log_coef"] + A["log_intercept"]
    return np.clip(np.exp(z) * A["smear"] - 1, 0, None)


def _extra_trees_change(X):
    """Mean over trees of the leaf value reached by each row (scikit-learn compares float32 inputs to thresholds)."""
    X32 = X.astype(np.float32)
    node = np.repeat(A["et_starts"][:, None], X.shape[0], axis=1)
    rows = np.broadcast_to(np.arange(X.shape[0]), node.shape)
    while True:
        left = A["et_left"][node]
        internal = left != -1
        if not internal.any():
            break
        go_left = X32[rows, A["et_feature"][node]] <= A["et_threshold"][node]
        node = np.where(internal, np.where(go_left, left, A["et_right"][node]), node)
    return A["et_value"][node].mean(axis=0)


def predict_blend(F):
    """F: feature DataFrame from extended_features -> three-model blend before persistence mixing."""
    w = A["weights"]
    X, Xe = F[COLS].to_numpy(dtype=float), F[ET_COLS].to_numpy(dtype=float)
    lag0 = X[:, COLS.index("lag_0h")]
    return w[0] * _ridge(X) + w[1] * _log_ridge(X) + w[2] * (_extra_trees_change(Xe) + lag0)


def forecast(history: pd.DataFrame, issue_time: pd.Timestamp) -> pd.Series:
    issue_time = pd.Timestamp(issue_time)
    past = prepare_history(history, issue_time)
    F = extended_features(past, issue_time)                  # same columns, same order as in training
    base = F["lag_0h"].to_numpy(dtype=float)
    prediction = np.clip((1 - PERSIST_W) * predict_blend(F) + PERSIST_W * base, 0, None)
    prediction = np.where(np.isfinite(prediction), prediction, np.clip(base, 0, None))   # last resort: persistence
    return pd.Series(prediction, index=pd.Index(IDS, name="sensor_id"), name="pm25_forecast")
