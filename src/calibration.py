"""Quote grid and in-sample calibration of the quantities that quotes can measure."""
from __future__ import annotations

import numpy as np
import pandas as pd

IN_SAMPLE = ("2023-01-02", "2023-02-28")
OUT_OF_SAMPLE = ("2023-03-01", "2023-06-30")
MAX_STALENESS_S = 60


def minute_grid(ticks: pd.DataFrame) -> pd.DataFrame:
    """
    Last quote at or before each minute boundary. Rows with no tick in the
    previous 60 s are NaN (weekends, holidays, feed gaps): nothing is forward-filled
    across them.
    """
    q = ticks[["timestamp", "bid", "ask", "bid_volume", "ask_volume"]].sort_values("timestamp")
    q["timestamp"] = q["timestamp"].astype("datetime64[ns]")
    grid = pd.DataFrame({"time": pd.date_range(q.timestamp.iloc[0].ceil("min"),
                                               q.timestamp.iloc[-1].floor("min"), freq="min")})
    grid["time"] = grid["time"].astype("datetime64[ns]")
    out = pd.merge_asof(grid, q, left_on="time", right_on="timestamp",
                        tolerance=pd.Timedelta(seconds=MAX_STALENESS_S))
    out = out.drop(columns="timestamp").set_index("time")
    out["mid"] = (out.bid + out.ask) / 2
    out["spread"] = out.ask - out.bid
    return out


def period(frame: pd.DataFrame, bounds: tuple[str, str]) -> pd.DataFrame:
    return frame.loc[bounds[0]:bounds[1]]


def sigma_per_sqrt_second(grid: pd.DataFrame, minutes: int = 1) -> float:
    """Std of mid changes over `minutes` (consecutive valid points only), per sqrt(second)."""
    g = grid["mid"].iloc[::minutes]
    return float(g.diff().dropna().std() / np.sqrt(60 * minutes))


def calibrate(grid: pd.DataFrame) -> dict:
    """Calibrate on the in-sample period only."""
    ins = period(grid, IN_SAMPLE).dropna()
    full = period(grid, IN_SAMPLE)
    return {
        "sample": list(IN_SAMPLE),
        "sigma": sigma_per_sqrt_second(full, 1),
        "sigma_5min": sigma_per_sqrt_second(full, 5),
        "mean_spread": float(ins.spread.mean()),
        "mean_mid": float(ins.mid.mean()),
    }
