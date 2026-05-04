"""
backtest.py
===========
Walk-forward backtesting engine for FX optimal execution strategies.

Methodology
-----------
For each simulated order in the backtest universe:
  1. Pick a random arrival time within a trading session.
  2. Extract the tick-data price path over the execution horizon T.
  3. Execute the order using each strategy (AC Optimal, TWAP, VWAP).
  4. Measure the realised implementation shortfall (IS) for each strategy.
  5. Compare IS across strategies and market regimes.

Implementation Shortfall (IS)
------------------------------
    IS = Σ_j  n_j · (p_exec_j − S₀)   (for a buy order)

where:
  n_j    = trade size at step j
  p_exec = realised execution price (mid + ½·spread + temporary impact)
  S₀     = arrival mid price (decision price)

IS in bps = IS / (X₀ · S₀) × 10,000

Usage
-----
    from src.backtest import BacktestEngine
    from src.almgren_chriss import AlmgrenChriss, ACParameters

    engine = BacktestEngine(df=tick_df, ac_model=ac_model)
    results = engine.run(n_orders=500, X0=1e6, T=1800, n_slices=30,
                         risk_aversion=1e-6)
    summary = engine.session_summary(results)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional
from tqdm import tqdm

from src.almgren_chriss import AlmgrenChriss, ExecutionSchedule


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class OrderResult:
    """Result of executing a single simulated order."""
    order_id:        int
    arrival_time:    pd.Timestamp
    session:         str
    X0:              float       # order size (EUR)
    S0:              float       # arrival mid price
    horizon_s:       float       # execution horizon (seconds)
    vol_regime:      str         # 'Low', 'Medium', 'High' based on realised vol
    is_ac_bps:       float       # IS for AC optimal (bps)
    is_twap_bps:     float       # IS for TWAP (bps)
    is_front_bps:    float       # IS for front-loaded (bps)
    saving_vs_twap:  float       # AC saving vs TWAP (bps)
    spread_bps:      float       # avg spread during execution


# ---------------------------------------------------------------------------
# BacktestEngine
# ---------------------------------------------------------------------------

SESSION_MAP = {
    range(0, 7):   "Tokyo",
    range(7, 12):  "London",
    range(12, 16): "Overlap",
    range(16, 21): "NewYork",
    range(21, 24): "Off-Hours",
}

def _get_session(hour: int) -> str:
    for r, name in SESSION_MAP.items():
        if hour in r:
            return name
    return "Unknown"


class BacktestEngine:
    """
    Walk-forward backtesting engine.

    Parameters
    ----------
    df : pd.DataFrame
        Tick data from DukascopyLoader.load_with_derived(). Must contain:
        timestamp, mid, spread, spread_bps, log_return, ask_volume, bid_volume.
        A 'volume' column ((ask_volume + bid_volume) / 2) is derived automatically.
    ac_model : AlmgrenChriss
        Pre-calibrated Almgren-Chriss model instance.
    """

    def __init__(self, df: pd.DataFrame, ac_model: AlmgrenChriss):
        _df = df.copy()
        # 'volume' is not produced by load_with_derived(); derive it here
        # so the rest of the class can rely on a single 'volume' column.
        if "volume" not in _df.columns:
            _df["volume"] = (_df["ask_volume"] + _df["bid_volume"]) / 2
        self.df = _df.set_index("timestamp").sort_index()
        self.ac = ac_model
        self._sigma  = ac_model.p.sigma
        self._eta    = ac_model.p.eta
        self._gamma  = ac_model.p.gamma
        self._eps    = ac_model.p.epsilon

    # ------------------------------------------------------------------
    # Price-path extraction
    # ------------------------------------------------------------------

    def _extract_path(
        self,
        arrival: pd.Timestamp,
        horizon_s: float,
        n_slices: int,
    ) -> Optional[pd.DataFrame]:
        """
        Extract tick data covering [arrival, arrival + horizon_s].

        Returns resampled DataFrame with n_slices rows (one per trading interval),
        or None if insufficient data.
        """
        end = arrival + pd.Timedelta(seconds=horizon_s)
        path = self.df.loc[arrival:end, ["mid", "spread_bps", "volume"]].copy()

        if len(path) < max(10, n_slices):
            return None

        # Resample to n_slices equal intervals
        freq_s = horizon_s / n_slices
        freq = f"{max(1, int(freq_s))}s"
        resampled = path.resample(freq).agg(
            mid=("mid", "last"),
            spread_bps=("spread_bps", "mean"),
            volume=("volume", "sum"),
        ).dropna()

        if len(resampled) < n_slices // 2:
            return None

        # Pad or trim to exactly n_slices rows
        if len(resampled) > n_slices:
            resampled = resampled.iloc[:n_slices]

        return resampled

    # ------------------------------------------------------------------
    # Single order simulation
    # ------------------------------------------------------------------

    def _simulate_order(
        self,
        order_id: int,
        arrival: pd.Timestamp,
        X0: float,
        horizon_s: float,
        n_slices: int,
        risk_aversion: float,
        path: pd.DataFrame,
    ) -> Optional[OrderResult]:
        """Simulate one order using AC, TWAP, and Front-Loaded strategies."""
        S0     = path["mid"].iloc[0]
        n_rows = len(path)
        tau    = horizon_s / n_slices

        # Realised volatility of this specific path
        log_rets = np.log(path["mid"]).diff().dropna()
        realised_vol = log_rets.std() * np.sqrt(n_rows)
        vol_percentile = realised_vol  # will classify later

        # Session
        session = _get_session(arrival.hour)

        # ------------------------------------------------------------------
        # Build execution schedules
        # ------------------------------------------------------------------
        try:
            ac_sched   = self.ac.optimal_trajectory(X0, horizon_s, n_slices, risk_aversion)
            twap_sched = self.ac.twap_trajectory(X0, horizon_s, n_slices)
            front_sched = self.ac.front_loaded_trajectory(X0, horizon_s, n_slices, alpha=2.0)
        except (ValueError, FloatingPointError):
            return None

        # ------------------------------------------------------------------
        # Realised IS: simulate execution against actual price path
        # ------------------------------------------------------------------
        prices = path["mid"].values
        spreads = path["spread_bps"].values

        def realised_is(sched: ExecutionSchedule) -> float:
            """Compute realised IS against the extracted price path."""
            n = min(len(sched.trade_sizes), n_rows)
            total_is = 0.0
            for j in range(n):
                p_mid   = prices[j] if j < len(prices) else prices[-1]
                sp_bps  = spreads[j] if j < len(spreads) else spreads[-1]
                # Execution price = mid ± half spread ± temporary impact
                half_spread = p_mid * sp_bps / 2 / 1e4   # in price units
                temp_impact = self._eta * abs(sched.trade_rates[j]) if j < len(sched.trade_rates) else 0
                # Buy order: pay mid + half_spread + impact
                p_exec  = p_mid + half_spread + temp_impact
                is_j    = sched.trade_sizes[j] * (p_exec - S0)
                total_is += is_j
            return total_is

        is_ac_raw    = realised_is(ac_sched)
        is_twap_raw  = realised_is(twap_sched)
        is_front_raw = realised_is(front_sched)

        # Convert to bps
        notional     = abs(X0) * S0
        is_ac_bps    = is_ac_raw    / notional * 1e4
        is_twap_bps  = is_twap_raw  / notional * 1e4
        is_front_bps = is_front_raw / notional * 1e4

        # Volatility regime classification (raw — will classify after all runs)
        return OrderResult(
            order_id=order_id,
            arrival_time=arrival,
            session=session,
            X0=X0,
            S0=S0,
            horizon_s=horizon_s,
            vol_regime=f"{vol_percentile:.6f}",   # placeholder; classified below
            is_ac_bps=is_ac_bps,
            is_twap_bps=is_twap_bps,
            is_front_bps=is_front_bps,
            saving_vs_twap=is_twap_bps - is_ac_bps,
            spread_bps=path["spread_bps"].mean(),
        )

    # ------------------------------------------------------------------
    # Full backtest loop
    # ------------------------------------------------------------------

    def run(
        self,
        n_orders: int = 500,
        X0: float = 1_000_000,
        T: float = 1800,
        n_slices: int = 30,
        risk_aversion: float = 1e-6,
        random_seed: int = 42,
    ) -> pd.DataFrame:
        """
        Run the full walk-forward backtest.

        Parameters
        ----------
        n_orders      : Number of simulated orders to execute.
        X0            : Order size in base currency (e.g., EUR).
        T             : Execution horizon in seconds.
        n_slices      : Number of execution intervals per order.
        risk_aversion : AC risk-aversion parameter λ.
        random_seed   : For reproducibility.

        Returns
        -------
        pd.DataFrame with one row per successfully simulated order.
        """
        rng = np.random.default_rng(random_seed)
        timestamps = self.df.index
        horizon_td = pd.Timedelta(seconds=T)
        # Valid arrival times: need at least T seconds of data remaining
        valid_idx = timestamps[timestamps <= timestamps[-1] - horizon_td]

        if len(valid_idx) == 0:
            raise RuntimeError("Insufficient data for the chosen horizon T.")

        results = []
        attempts = 0
        max_attempts = n_orders * 5

        pbar = tqdm(total=n_orders, desc="Running backtest orders")
        while len(results) < n_orders and attempts < max_attempts:
            attempts += 1
            # Sample random arrival time
            idx = rng.integers(0, len(valid_idx))
            arrival = valid_idx[idx]

            path = self._extract_path(arrival, T, n_slices)
            if path is None:
                continue

            result = self._simulate_order(
                order_id=len(results),
                arrival=arrival,
                X0=X0,
                horizon_s=T,
                n_slices=n_slices,
                risk_aversion=risk_aversion,
                path=path,
            )
            if result is None:
                continue

            results.append(result)
            pbar.update(1)
        pbar.close()

        df_results = pd.DataFrame([vars(r) for r in results])

        # Classify volatility regime from raw vol_regime column
        vols = df_results["vol_regime"].astype(float)
        low_thresh, high_thresh = vols.quantile(0.33), vols.quantile(0.67)
        df_results["vol_regime"] = pd.cut(
            vols,
            bins=[-np.inf, low_thresh, high_thresh, np.inf],
            labels=["Low Vol", "Medium Vol", "High Vol"],
        )

        print(f"\n{'='*60}")
        print(f"  BACKTEST COMPLETE  —  {len(df_results)} orders executed")
        print(f"{'='*60}")
        print(f"  X0 = {X0:,.0f}  |  T = {T}s  |  n = {n_slices}  |  λ = {risk_aversion:.1e}")
        print(f"\n  === Mean IS by Strategy ===")
        print(f"  AC Optimal : {df_results['is_ac_bps'].mean():.3f} bps")
        print(f"  TWAP       : {df_results['is_twap_bps'].mean():.3f} bps")
        print(f"  Front-Load : {df_results['is_front_bps'].mean():.3f} bps")
        print(f"\n  AC saves   : {df_results['saving_vs_twap'].mean():.3f} bps vs TWAP on average")
        print(f"{'='*60}\n")

        return df_results

    # ------------------------------------------------------------------
    # Analysis helpers
    # ------------------------------------------------------------------

    def session_summary(self, results: pd.DataFrame) -> pd.DataFrame:
        """
        Summarise backtest results by market session and volatility regime.

        Returns
        -------
        pd.DataFrame with mean IS (bps) per strategy, per session.
        """
        summary = results.groupby("session").agg(
            n_orders=("order_id", "count"),
            ac_mean_bps=("is_ac_bps", "mean"),
            twap_mean_bps=("is_twap_bps", "mean"),
            front_mean_bps=("is_front_bps", "mean"),
            saving_vs_twap=("saving_vs_twap", "mean"),
            avg_spread_bps=("spread_bps", "mean"),
        ).round(3)

        summary["saving_pct"] = (
            (summary["twap_mean_bps"] - summary["ac_mean_bps"])
            / summary["twap_mean_bps"] * 100
        ).round(1)

        return summary

    def vol_regime_summary(self, results: pd.DataFrame) -> pd.DataFrame:
        """Summarise results by volatility regime."""
        return results.groupby("vol_regime", observed=True).agg(
            n_orders=("order_id", "count"),
            ac_mean_bps=("is_ac_bps", "mean"),
            twap_mean_bps=("is_twap_bps", "mean"),
            saving_vs_twap=("saving_vs_twap", "mean"),
            avg_spread_bps=("spread_bps", "mean"),
        ).round(3)

    def compute_t_test(self, results: pd.DataFrame) -> dict:
        """
        Paired t-test: is AC IS significantly lower than TWAP IS?

        H0: E[IS_AC] = E[IS_TWAP]  (no difference)
        H1: E[IS_AC] < E[IS_TWAP]  (AC is cheaper)
        """
        from scipy import stats as scipy_stats
        diff = results["is_twap_bps"] - results["is_ac_bps"]   # saving
        t_stat, p_value = scipy_stats.ttest_1samp(diff, popmean=0)

        result = {
            "mean_saving_bps": round(diff.mean(), 4),
            "std_saving_bps":  round(diff.std(), 4),
            "t_statistic":     round(t_stat, 4),
            "p_value":         round(p_value, 6),
            "significant_5pct": p_value < 0.05,
            "n_orders":        len(results),
        }

        print("\n  Paired t-test: AC Optimal vs TWAP")
        print(f"  H₀: Mean saving = 0  |  H₁: Mean saving > 0")
        for k, v in result.items():
            print(f"    {k:<25} = {v}")
        return result

    def rolling_performance(
        self, results: pd.DataFrame, window: int = 50
    ) -> pd.DataFrame:
        """Rolling mean IS for AC and TWAP over time (order sequence)."""
        df = results.sort_values("arrival_time").copy()
        df["roll_ac_bps"]   = df["is_ac_bps"].rolling(window).mean()
        df["roll_twap_bps"] = df["is_twap_bps"].rolling(window).mean()
        df["roll_saving"]   = df["saving_vs_twap"].rolling(window).mean()
        return df[["arrival_time", "session", "roll_ac_bps", "roll_twap_bps", "roll_saving"]]
