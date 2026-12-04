"""
Out-of-sample replay of execution schedules on non-overlapping windows.

Observed in the data : mid path and quoted half spread paid on each slice.
Assumed (model)      : market impact -- our orders are not in the historical quotes.
So the replay tests price risk and spread cost; it cannot validate impact.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.almgren_chriss import AlmgrenChriss


def session_of(hour: int) -> str:
    if hour < 7:
        return "Tokyo"
    if hour < 12:
        return "London"
    if hour < 16:
        return "Overlap"
    if hour < 21:
        return "NewYork"
    return "Off-Hours"


def build_windows(grid: pd.DataFrame, n: int = 30, offset_min: int = 0) -> dict:
    """
    Non-overlapping windows of n one-minute slices, aligned on the clock
    (shifted by `offset_min` minutes).
    A window is kept only if every slice has a fresh quote, so every order
    is completed in full.
    """
    shift = pd.Timedelta(minutes=offset_min)
    key = (grid.index - shift).floor(f"{n}min") + shift
    size = grid["mid"].groupby(key).count()
    valid = size[size == n].index
    keep = key.isin(valid)
    mid = grid["mid"].to_numpy()[keep].reshape(-1, n)
    half = grid["spread"].to_numpy()[keep].reshape(-1, n) / 2
    start = pd.DatetimeIndex(grid.index[keep][::n])

    # Ex-ante volatility: realised over the n minutes BEFORE arrival
    prior = grid["mid"].diff().rolling(n, min_periods=n).std()
    prior_vol = prior.reindex(start).to_numpy()
    return {"start": start, "mid": mid, "half_spread": half, "prior_vol": prior_vol,
            "session": np.array([session_of(h) for h in start.hour])}


def replay(model: AlmgrenChriss, windows: dict, X: float, T: float, kappa_T: float) -> dict:
    """Implementation shortfall (USD) of one schedule on every window, buy and sell."""
    n = windows["mid"].shape[1]
    trades = model.trades(X, n, kappa_T)
    arrival = windows["mid"][:, 0]
    price_term = (windows["mid"] - arrival[:, None]) @ trades   # sign: buy
    spread = windows["half_spread"] @ trades
    impact = model.impact_cost(trades, T)
    cost = spread + impact
    return {"trades": trades, "buy": cost + price_term, "sell": cost - price_term,
            "spread": spread, "impact": impact, "price_term": price_term,
            "notional": X * arrival}


def summarise(res: dict, lam: float) -> dict:
    bps = 1e4 / res["notional"]
    var_buy, var_sell = res["buy"].var(ddof=1), res["sell"].var(ddof=1)
    mean = 0.5 * (res["buy"].mean() + res["sell"].mean())   # market drift cancels
    return {
        "cost_bps": float(np.mean((res["spread"] + res["impact"]) * bps)),
        "spread_bps": float(np.mean(res["spread"] * bps)),
        "impact_bps": float(np.mean(res["impact"] * bps)),
        "risk_std_bps": float(np.std(res["price_term"] * bps, ddof=1)),
        "buy_is_mean_bps": float(np.mean(res["buy"] * bps)),
        "utility_usd": float(mean + lam * 0.5 * (var_buy + var_sell)),
    }


def day_bootstrap(res: dict, twap: dict, days: np.ndarray, lam: float,
                  n_boot: int = 2000, seed: int = 42) -> dict:
    """95% intervals versus TWAP, resampling whole days (windows within a day are dependent)."""
    uniq, inv = np.unique(days, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    rng = np.random.default_rng(seed)

    def metrics(idx):
        out = []
        for r in (res, twap):
            std = np.std((r["price_term"] * 1e4 / r["notional"])[idx], ddof=1)
            u = (0.5 * (r["buy"][idx].mean() + r["sell"][idx].mean())
                 + lam * 0.5 * (r["buy"][idx].var(ddof=1) + r["sell"][idx].var(ddof=1)))
            out.append((std, u))
        (s_a, u_a), (s_t, u_t) = out
        return 100 * (1 - s_a / s_t), 100 * (1 - u_a / u_t)

    draws = np.array([metrics(np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))]))
                      for _ in range(n_boot)])
    point = metrics(np.arange(len(days)))
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return {"std_reduction_pct": float(point[0]), "std_reduction_ci": [float(lo[0]), float(hi[0])],
            "utility_saving_pct": float(point[1]), "utility_saving_ci": [float(lo[1]), float(hi[1])],
            "n_days": len(uniq)}
