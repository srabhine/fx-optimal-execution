"""What top-of-book quotes can (and cannot) say about liquidity."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    x = x - x.mean()
    y = y - y.mean()
    slope = float(x @ y / (x @ x))
    return slope, float(slope**2 * (x @ x) / (y @ y))


def tick_rule_regression_check(ticks: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """
    Regress mid changes on 'signed volume' = quoted size * sign(mid change).

    The sign comes from the dependent variable itself and the size is a quoted
    size, not a traded one. If shuffling the sizes at random leaves slope and R2
    unchanged, the regression carries no information about price impact.
    """
    dp = ticks["mid"].diff().to_numpy()[1:]
    size = ((ticks["ask_volume"] + ticks["bid_volume"]) / 2).to_numpy(dtype=float)[1:] * 1e6  # EUR
    sign = np.sign(dp)
    shuffled = np.random.default_rng(seed).permutation(size)
    rows = {
        "quoted size x sign(dp)": _ols(size * sign, dp),
        "SHUFFLED size x sign(dp)": _ols(shuffled * sign, dp),
        "sign(dp) alone, no size": _ols(sign, dp),
    }
    return pd.DataFrame(rows, index=["slope", "r_squared"]).T


def quote_imbalance_check(ticks: pd.DataFrame, horizon: int = 200) -> dict:
    """Correlation of top-of-book size imbalance with the next `horizon`-tick mid return."""
    total = ticks["bid_volume"] + ticks["ask_volume"]
    imb = ((ticks["bid_volume"] - ticks["ask_volume"]) / total.where(total > 0)).to_numpy(dtype=float)
    mid = ticks["mid"].to_numpy()
    fwd = np.log(mid[horizon:] / mid[:-horizon])
    imb = imb[:-horizon]
    ok = np.isfinite(imb)
    r = float(np.corrcoef(imb[ok], fwd[ok])[0, 1])
    return {"horizon_ticks": horizon, "pearson_r": r, "r_squared": r**2}


def volatility_signature(grid: pd.DataFrame, minutes=(1, 2, 5, 10, 15, 30, 60)) -> pd.Series:
    """Annualised volatility (%) of the mid by sampling interval (252 days of 24 h)."""
    out = {}
    for m in minutes:
        ret = np.log(grid["mid"].iloc[::m]).diff().dropna()
        out[m] = ret.std() * np.sqrt(252 * 24 * 60 / m) * 100
    return pd.Series(out, name="annualised_vol_pct").rename_axis("minutes")
