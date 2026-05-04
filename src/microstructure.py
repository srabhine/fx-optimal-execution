"""
microstructure.py
=================
FX market microstructure analysis toolkit.

Implements the core metrics used by eFX strategists to characterise liquidity,
price impact, and intraday trading patterns:

    1. Bid-ask spread decomposition (quoted, effective, realised)
    2. Intraday liquidity patterns (spread & volatility by UTC hour)
    3. Kyle's λ — price-impact coefficient from order flow
    4. Roll's measure — effective spread from return autocorrelation
    5. Amihud illiquidity ratio
    6. Order-flow imbalance (OFI) as a short-term directional signal
    7. Volatility signature (realised vol at different sampling frequencies)

All functions accept a DataFrame produced by DukascopyLoader.load_with_derived().

Usage
-----
    from src.microstructure import MicrostructureAnalyzer
    msa = MicrostructureAnalyzer(df)
    spread_stats = msa.spread_summary()
    kl = msa.kyles_lambda(window=1000)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import warnings
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Market session labels (UTC)
# ---------------------------------------------------------------------------

SESSION_HOURS: dict[str, range] = {
    "Tokyo":   range(0,  8),
    "London":  range(7, 16),
    "NewYork": range(12, 21),
}

def label_session(hour: int) -> str:
    """Return the dominant FX trading session for a given UTC hour."""
    if hour in range(0, 7):
        return "Tokyo"
    elif hour in range(7, 12):
        return "London"
    elif hour in range(12, 16):
        return "Overlap"    # London–NY overlap: peak liquidity
    elif hour in range(16, 21):
        return "NewYork"
    else:
        return "Off-Hours"


# ---------------------------------------------------------------------------
# MicrostructureAnalyzer
# ---------------------------------------------------------------------------

class MicrostructureAnalyzer:
    """
    Compute market microstructure metrics from FX tick data.

    Parameters
    ----------
    df : pd.DataFrame
        Output of DukascopyLoader.load_with_derived(). Must contain:
        timestamp, ask, bid, mid, spread, spread_bps, log_return,
        ask_volume, bid_volume, hour_utc.
    """

    def __init__(self, df: pd.DataFrame):
        required = {"timestamp", "ask", "bid", "mid", "spread",
                    "spread_bps", "log_return", "ask_volume",
                    "bid_volume", "hour_utc"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"DataFrame missing columns: {missing}")

        self.df = df.copy()
        self.df["session"] = self.df["hour_utc"].map(label_session)
        # Trade-direction sign via tick rule (Lee-Ready simplified)
        self.df["tick_direction"] = np.sign(self.df["mid"].diff()).fillna(0)
        # Volume proxy: mean of ask and bid volumes
        self.df["volume"] = (self.df["ask_volume"] + self.df["bid_volume"]) / 2

    # ------------------------------------------------------------------
    # 1. Spread analysis
    # ------------------------------------------------------------------

    def spread_summary(self) -> pd.DataFrame:
        """
        Descriptive statistics of the bid-ask spread.

        Returns
        -------
        pd.DataFrame — one row per session (+ 'All Sessions'),
        columns: mean_bps, median_bps, std_bps, p25_bps, p75_bps, p95_bps,
                 min_bps, max_bps, n_ticks.
        """
        def _stats(s: pd.Series) -> dict:
            return {
                "mean_bps":   round(s.mean(), 4),
                "median_bps": round(s.median(), 4),
                "std_bps":    round(s.std(), 4),
                "p25_bps":    round(s.quantile(0.25), 4),
                "p75_bps":    round(s.quantile(0.75), 4),
                "p95_bps":    round(s.quantile(0.95), 4),
                "min_bps":    round(s.min(), 4),
                "max_bps":    round(s.max(), 4),
                "n_ticks":    int(len(s)),
            }

        rows = {"All Sessions": _stats(self.df["spread_bps"])}
        for sess, grp in self.df.groupby("session")["spread_bps"]:
            rows[sess] = _stats(grp)

        return pd.DataFrame(rows).T

    def spread_by_hour(self) -> pd.DataFrame:
        """
        Mean and std of bid-ask spread (in bps) grouped by UTC hour.
        Reveals the classic U-shape intraday liquidity pattern.
        """
        grouped = self.df.groupby("hour_utc")["spread_bps"].agg(["mean", "std", "count"])
        grouped.columns = ["mean_bps", "std_bps", "n_ticks"]
        grouped.index.name = "hour_utc"
        return grouped

    def spread_vs_volatility(self, freq: str = "5min") -> pd.DataFrame:
        """
        Regress spread_bps on realised volatility at a given resampling frequency.

        Hypothesis: in periods of high short-term volatility, market makers
        widen spreads to compensate for adverse selection risk.

        Parameters
        ----------
        freq : str
            Pandas offset alias for resampling (e.g. '5min', '15min').

        Returns
        -------
        pd.DataFrame with regression summary + coefficient, t-stat, R².
        """
        tmp = self.df.set_index("timestamp").copy()
        resampled = tmp.resample(freq).agg(
            spread_bps=("spread_bps", "mean"),
            log_return=("log_return", lambda x: x.std() * np.sqrt(len(x))),  # realised vol
        ).dropna()

        X = sm.add_constant(resampled["log_return"])
        y = resampled["spread_bps"]
        result = sm.OLS(y, X).fit()

        coef_df = pd.DataFrame({
            "coefficient": result.params,
            "std_err":     result.bse,
            "t_stat":      result.tvalues,
            "p_value":     result.pvalues,
        })
        coef_df.loc["__R2__", "coefficient"] = result.rsquared
        coef_df.loc["__n__",  "coefficient"] = result.nobs
        return coef_df

    # ------------------------------------------------------------------
    # 2. Kyle's Lambda (price impact)
    # ------------------------------------------------------------------

    def kyles_lambda(self, window: int = 500, min_periods: int = 100) -> pd.DataFrame:
        """
        Estimate Kyle's λ — the permanent price-impact coefficient.

        Model:  Δp_t = λ · x_t + ε_t

        where x_t = signed volume (volume × tick_direction) and Δp_t = mid-price change.

        λ measures how much the price moves permanently per unit of order flow.
        Higher λ → lower market depth → higher transaction costs.

        Parameters
        ----------
        window : int
            Rolling OLS window size (number of ticks).

        Returns
        -------
        pd.DataFrame with rolling λ estimates and their t-statistics.
        """
        df = self.df.copy()
        df["signed_volume"] = df["volume"] * df["tick_direction"]
        df["delta_mid"]     = df["mid"].diff()

        # Full-sample OLS
        mask = df["delta_mid"].notna() & df["signed_volume"].notna()
        X = sm.add_constant(df.loc[mask, "signed_volume"])
        y = df.loc[mask, "delta_mid"]
        full_result = sm.OLS(y, X).fit()

        full_lambda = full_result.params["signed_volume"]
        full_tstat  = full_result.tvalues["signed_volume"]
        full_r2     = full_result.rsquared

        # Rolling OLS
        roll_lambda = []
        for start in range(0, len(df) - window, window // 2):
            chunk = df.iloc[start: start + window].dropna(
                subset=["delta_mid", "signed_volume"]
            )
            if len(chunk) < min_periods:
                continue
            Xc = sm.add_constant(chunk["signed_volume"])
            yc = chunk["delta_mid"]
            res = sm.OLS(yc, Xc).fit()
            roll_lambda.append({
                "timestamp":    chunk["timestamp"].iloc[-1],
                "lambda":       res.params.get("signed_volume", np.nan),
                "t_stat":       res.tvalues.get("signed_volume", np.nan),
                "r_squared":    res.rsquared,
                "session":      chunk["session"].mode()[0],
            })

        roll_df = pd.DataFrame(roll_lambda)

        print(f"\n{'='*55}")
        print(f"Kyle's Lambda — Full-Sample Estimate ({len(y):,} ticks)")
        print(f"{'='*55}")
        print(f"  λ       = {full_lambda:.6f}   (price move per unit volume)")
        print(f"  t-stat  = {full_tstat:.2f}")
        print(f"  R²      = {full_r2:.4f}")
        print(f"{'='*55}\n")

        return roll_df, {"lambda": full_lambda, "t_stat": full_tstat, "r_squared": full_r2}

    # ------------------------------------------------------------------
    # 3. Roll's Measure (effective spread from autocorrelation)
    # ------------------------------------------------------------------

    def roll_measure(self, freqs: list[str] | None = None) -> dict:
        """
        Estimate the effective spread using Roll's (1984) covariance model.

        Roll's model: Cov(Δp_t, Δp_{t-1}) = -c²  →  Effective spread = 2√(-Cov)

        **Dukascopy quote data caveat:** Roll's model was designed for
        *transaction* prices that alternate between bid and ask. Dukascopy
        provides *quote* updates — consecutive mid prices are often identical,
        making the tick-level autocovariance ≈ 0 rather than negative.

        Strategy (in order):
          1. Tick-level ask prices, keeping only *changes* (drop flat ticks) —
             most likely to show the bid-ask bounce.
          2. Resampled ask prices at progressively coarser frequencies.
          3. Resampled mid prices at progressively coarser frequencies.
          4. Fallback: quoted spread (valid proxy for ECN/prime-brokerage).

        Parameters
        ----------
        freqs : list of str
            Resampling frequencies to try. Defaults to
            ['1s', '5s', '15s', '30s', '1min', '5min', '15min', '30min'].

        Returns
        -------
        dict with keys: roll_spread_bps, autocovariance, freq_used,
                        quoted_spread_bps, source, applicable.
        """
        if freqs is None:
            freqs = ["1s", "5s", "15s", "30s", "1min", "5min", "15min", "30min"]

        mid_mean        = self.df["mid"].mean()
        quoted_bps      = round(self.df["spread_bps"].mean(), 4)
        tmp             = self.df.set_index("timestamp")

        cov_used        = np.nan
        freq_used       = None
        roll_spread_bps = np.nan
        source_used     = None

        def _try_series(dp_arr: np.ndarray, label: str, freq: str) -> bool:
            """Return True and update outer variables if a valid Roll estimate is found."""
            nonlocal cov_used, freq_used, roll_spread_bps, source_used
            if len(dp_arr) < 30:
                return False
            cov = float(np.cov(dp_arr[1:], dp_arr[:-1])[0, 1])
            if cov < -1e-20:                        # strictly negative → valid
                cov_used        = cov
                freq_used       = freq
                source_used     = label
                roll_spread_bps = 2 * np.sqrt(-cov) / mid_mean * 1e4
                return True
            return False

        # --- Pass 1: tick-level ask, dropping flat (unchanged) prices ---
        ask_changes = self.df["ask"].diff().dropna()
        ask_changes = ask_changes[ask_changes != 0.0].values
        _try_series(ask_changes, "ask (tick, changes only)", "tick")

        # --- Pass 2 & 3: resampled ask then mid ---
        if freq_used is None:
            for source_label, col in [("ask (resampled)", "ask"),
                                      ("mid (resampled)", "mid")]:
                if col not in tmp.columns:
                    continue
                series = tmp[col]
                for freq in freqs:
                    sampled = series.resample(freq).last().dropna()
                    dp_arr  = sampled.diff().dropna().values
                    if _try_series(dp_arr, source_label, freq):
                        break
                if freq_used is not None:
                    break

        # --- Fallback: Roll not applicable with quote data ---
        applicable = freq_used is not None
        if not applicable:
            roll_spread_bps = quoted_bps
            source_used     = "quoted spread (Roll N/A — no bid-ask bounce in quote data)"
            freq_used       = "N/A"
            print(
                "\n[roll_measure] INFO: Roll's model requires transaction prices that "
                "alternate between bid/ask.\nDukascopy provides quote updates — mid prices "
                "are often flat between ticks, so\nautocovariance ≈ 0. Falling back to "
                "quoted spread as the effective spread proxy."
            )

        result = {
            "applicable":        applicable,
            "source":            source_used,
            "freq_used":         freq_used,
            "autocovariance":    round(float(cov_used), 14) if not np.isnan(cov_used) else None,
            "roll_spread_bps":   round(float(roll_spread_bps), 4),
            "quoted_spread_bps": quoted_bps,
        }

        ratio = result["roll_spread_bps"] / quoted_bps if quoted_bps else None

        print("\nRoll's Effective Spread")
        for k, v in result.items():
            print(f"  {k:<25} = {v}")
        if ratio is not None:
            print(f"  {'ratio (eff/quoted)':<25} = {ratio:.2%}")
        return result

    # ------------------------------------------------------------------
    # 4. Amihud Illiquidity Ratio
    # ------------------------------------------------------------------

    def amihud_illiquidity(self, freq: str = "1min") -> pd.DataFrame:
        """
        Amihud (2002) illiquidity ratio adapted for FX tick data.

        ILLIQ_t = |Δp_t| / Volume_t

        High ILLIQ → large price impact per unit volume → illiquid market.

        Parameters
        ----------
        freq : str
            Aggregation frequency (e.g. '1min', '5min').

        Returns
        -------
        pd.DataFrame with per-period illiquidity, grouped by session.
        """
        tmp = self.df.set_index("timestamp").copy()
        agg = tmp.resample(freq).agg(
            abs_return=("log_return", lambda x: np.abs(x).sum()),
            total_vol=("volume", "sum"),
            session=("session", lambda x: x.mode()[0] if len(x) > 0 else "Unknown"),
        ).dropna()
        agg = agg[agg["total_vol"] > 0]
        agg["amihud"] = agg["abs_return"] / agg["total_vol"]

        by_session = agg.groupby("session")["amihud"].agg(["mean", "std"]).round(8)
        by_session.columns = ["mean_illiquidity", "std_illiquidity"]
        return by_session

    # ------------------------------------------------------------------
    # 5. Order-Flow Imbalance (OFI)
    # ------------------------------------------------------------------

    def order_flow_imbalance(self, window: int = 100) -> pd.DataFrame:
        """
        Compute the Order-Flow Imbalance (OFI) and test its predictive power.

        OFI_t = (bid_volume_t - ask_volume_t) / (bid_volume_t + ask_volume_t)

        A positive OFI (more buy pressure) tends to predict upward price movement
        over the next `window` ticks — this is the core order-book signal.

        Returns
        -------
        pd.DataFrame with OFI and forward mid-price returns.
        """
        df = self.df.copy()
        total_vol = df["ask_volume"] + df["bid_volume"]
        df["ofi"] = np.where(
            total_vol > 0,
            (df["bid_volume"] - df["ask_volume"]) / total_vol,
            0.0
        )
        # Forward return: log price change over next `window` ticks
        df["fwd_return"] = np.log(df["mid"].shift(-window) / df["mid"])

        valid = df[["ofi", "fwd_return"]].dropna()
        corr, pval = stats.pearsonr(valid["ofi"], valid["fwd_return"])

        print(f"\nOFI → Forward Return ({window}-tick horizon)")
        print(f"  Pearson r  = {corr:.4f}")
        print(f"  p-value    = {pval:.4e}")
        print(f"  Significant at 5%: {pval < 0.05}")

        df["ofi_rolling"] = df["ofi"].rolling(window).mean()
        return df[["timestamp", "ofi", "ofi_rolling", "fwd_return", "session"]]

    # ------------------------------------------------------------------
    # 6. Volatility Signature
    # ------------------------------------------------------------------

    def volatility_signature(self, freqs: list[str] | None = None) -> pd.DataFrame:
        """
        Realised volatility at increasing sampling frequencies.

        In theory, as sampling becomes finer, RV converges to integrated variance.
        In practice, microstructure noise inflates RV at very high frequencies
        (bid-ask bounce). The "signature plot" reveals the optimal sampling freq.

        Parameters
        ----------
        freqs : list of str
            Pandas offset aliases to test. Defaults to 30s…60min.

        Returns
        -------
        pd.DataFrame with columns: freq, annualised_vol_pct, n_obs
        """
        if freqs is None:
            freqs = ["30s", "1min", "2min", "5min", "10min", "15min", "30min", "1h"]

        tmp = self.df.set_index("timestamp")["mid"]
        rows = []
        for f in freqs:
            resampled = tmp.resample(f).last().dropna()
            log_ret = np.log(resampled).diff().dropna()
            # Annualise: 252 trading days × 24h × (3600/seconds_in_freq) observations per day
            rv = log_ret.std()
            # Approximate periods per year
            n_obs = len(log_ret)
            # Use empirical scaling
            periods_per_day = pd.Timedelta("1D") / pd.tseries.frequencies.to_offset(f)
            ann_vol = rv * np.sqrt(periods_per_day * 252) * 100
            rows.append({"freq": f, "annualised_vol_pct": round(ann_vol, 4), "n_obs": n_obs})

        sig = pd.DataFrame(rows).set_index("freq")
        print("\nVolatility Signature Plot")
        print(sig.to_string())
        return sig

    # ------------------------------------------------------------------
    # 7. Full Report
    # ------------------------------------------------------------------

    def full_report(self) -> dict:
        """Run all metrics and return a summary dictionary."""
        print("\n" + "="*60)
        print("  MICROSTRUCTURE ANALYSIS REPORT")
        print("="*60)
        print(f"  Instrument : {self.df.get('instrument', ['EURUSD'])[0] if 'instrument' in self.df else 'FX Pair'}")
        print(f"  Ticks      : {len(self.df):,}")
        print(f"  Start      : {self.df['timestamp'].min()}")
        print(f"  End        : {self.df['timestamp'].max()}")

        spread = self.spread_summary()
        roll   = self.roll_measure()
        _, kyle = self.kyles_lambda()
        vol_sig = self.volatility_signature()

        return {
            "spread_summary": spread,
            "roll_measure":   roll,
            "kyles_lambda":   kyle,
            "vol_signature":  vol_sig,
        }
