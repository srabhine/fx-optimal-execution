"""
almgren_chriss.py
=================
Almgren–Chriss (2001) optimal execution model for FX markets.

The model solves the following stochastic control problem:

    Minimise  E[X(τ)] + λ · Var[X(τ)]

where X(τ) is the total execution cost of liquidating/acquiring a position
of size X₀ over a horizon T, subject to:

    Linear permanent impact:  g(v) = γ · v
    Linear temporary impact:  h(v) = η · v   (+ fixed ε per trade)

The closed-form optimal trading trajectory is:

    x*(t) = X₀ · sinh(κ(T−t)) / sinh(κT)

    where  κ = √(λσ²/η_tilde)    and    η_tilde ≈ η  (for small τγ)

Expected execution cost:
    E[X] = ε·X₀ + ½·γ·X₀² + η·X₀² · (τκ / sinh(κT))² · Σ cosh(...)

Variance of execution cost:
    Var[X] = σ² · X₀² · Σ_{j} x_j² · τ

References
----------
Almgren R. and Chriss N. (2001). "Optimal Execution of Portfolio Transactions."
Journal of Risk 3(2), 5–39.

Usage
-----
    from src.almgren_chriss import AlmgrenChriss, calibrate_from_ticks

    # Calibrate parameters from tick data
    params = calibrate_from_ticks(df, kyle_lambda=2.1e-6)

    # Create model and compute optimal schedule
    ac = AlmgrenChriss(**params)
    schedule = ac.optimal_trajectory(X0=1e6, T=1800, n=30, risk_aversion=1e-6)
    print(schedule)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Parameter container
# ---------------------------------------------------------------------------

@dataclass
class ACParameters:
    """
    Almgren-Chriss model parameters.

    Attributes
    ----------
    sigma   : float   Annualised mid-price volatility (in price units / s^0.5)
    gamma   : float   Permanent market impact coefficient (price per volume)
    eta     : float   Temporary market impact coefficient (price per volume/time)
    epsilon : float   Fixed cost per trade (half-spread proxy), in price units
    """
    sigma:   float = 1e-4    # ~1 bps/s^0.5 typical for EURUSD
    gamma:   float = 5e-9    # permanent impact — very small for liquid FX
    eta:     float = 5e-7    # temporary impact
    epsilon: float = 5e-5    # ~0.5 pip fixed cost (half of 1-pip spread)

    def __str__(self):
        return (
            f"ACParameters(\n"
            f"  σ (volatility)           = {self.sigma:.3e}\n"
            f"  γ (permanent impact)     = {self.gamma:.3e}\n"
            f"  η (temporary impact)     = {self.eta:.3e}\n"
            f"  ε (fixed cost/trade)     = {self.epsilon:.3e}\n"
            f")"
        )


# ---------------------------------------------------------------------------
# Execution schedule (output)
# ---------------------------------------------------------------------------

@dataclass
class ExecutionSchedule:
    """
    Optimal execution schedule and associated cost metrics.

    Attributes
    ----------
    times           : array of trade midpoint times (seconds from 0)
    inventory       : remaining position after each trade (in currency units)
    trade_sizes     : signed trade executed at each step
    trade_rates     : trade rate v_j = trade_size / τ
    expected_cost   : E[X] in price units × volume = cost in the quote currency
    cost_variance   : Var[X]
    expected_cost_bps : E[X] expressed as basis points of X0 × initial_price
    strategy        : name tag ('AC Optimal', 'TWAP', 'VWAP', …)
    """
    times:              np.ndarray
    inventory:          np.ndarray
    trade_sizes:        np.ndarray
    trade_rates:        np.ndarray
    expected_cost:      float
    cost_variance:      float
    expected_cost_bps:  float
    strategy:           str = "AC Optimal"

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame({
            "time_s":        self.times,
            "inventory":     self.inventory,
            "trade_size":    self.trade_sizes,
            "trade_rate":    self.trade_rates,
        })


# ---------------------------------------------------------------------------
# Core model
# ---------------------------------------------------------------------------

class AlmgrenChriss:
    """
    Almgren-Chriss optimal execution model.

    Parameters
    ----------
    params : ACParameters
        Calibrated model parameters.
    initial_price : float
        Current mid price (used for bps conversion). Default 1.10 (EURUSD).
    """

    def __init__(self, params: ACParameters, initial_price: float = 1.10):
        self.p = params
        self.S0 = initial_price

    # ------------------------------------------------------------------
    # Analytical optimal trajectory
    # ------------------------------------------------------------------

    def optimal_trajectory(
        self,
        X0: float,
        T: float,
        n: int,
        risk_aversion: float,
    ) -> ExecutionSchedule:
        """
        Compute the Almgren-Chriss optimal trading trajectory.

        Parameters
        ----------
        X0 : float
            Total order size (e.g., 1_000_000 EUR).
        T : float
            Total execution horizon in seconds (e.g., 1800 = 30 min).
        n : int
            Number of equally-spaced trading intervals.
        risk_aversion : float
            Risk-aversion parameter λ. Higher λ → trade faster (less risk),
            higher cost. Typical range: 1e-7 to 1e-5.

        Returns
        -------
        ExecutionSchedule
        """
        tau = T / n           # seconds per interval
        sigma, gamma, eta, eps = self.p.sigma, self.p.gamma, self.p.eta, self.p.epsilon

        # Adjusted temporary impact (corrects for permanent impact during interval)
        # Constraint: η_tilde > 0  ↔  γ < 2η/τ
        # For liquid FX with large τ, we clamp to η (conservative approximation)
        eta_tilde = eta - 0.5 * gamma * tau
        if eta_tilde <= 0:
            # Permanent impact correction is negligible vs temporary impact
            # (valid when γ << η/τ, which holds for G10 FX)
            eta_tilde = max(eta * 0.01, eta - 0.5 * gamma * tau)
            if eta_tilde <= 0:
                eta_tilde = eta  # fall back to unadjusted η
        kappa = np.sqrt(risk_aversion * sigma**2 / eta_tilde)

        # ------------------------------------------------------------------
        # Trajectory: x_j = X0 * sinh(κ(T - j·τ)) / sinh(κT)
        # ------------------------------------------------------------------
        # Node times: we solve for j = 0, 1, ..., n  (boundaries included)
        j_nodes = np.arange(n + 1)
        t_nodes = j_nodes * tau                           # time from start at each node

        # Remaining inventory at each node
        sinh_kT = np.sinh(kappa * T)
        if sinh_kT < 1e-15:
            # κ → 0: uniform liquidation (risk-neutral limit)
            x_nodes = X0 * (1 - j_nodes / n)
        else:
            x_nodes = X0 * np.sinh(kappa * (T - t_nodes)) / sinh_kT

        x_nodes[-1] = 0.0  # enforce zero terminal inventory

        # Trade sizes at each interval: n_j = x_{j-1} - x_j  (all > 0 for liquidation)
        trades = np.diff(-x_nodes) if X0 < 0 else np.diff(-x_nodes) * (-1)
        trades = x_nodes[:-1] - x_nodes[1:]    # buy positive, sell positive

        # Trade rates: v_j = n_j / τ
        rates = trades / tau

        # Midpoint times for each trade
        t_trades = (t_nodes[:-1] + t_nodes[1:]) / 2

        # ------------------------------------------------------------------
        # Expected cost
        # ------------------------------------------------------------------
        # E[X] = ε·X0 + ½γX0² + η_tilde·Σ v_j²·τ
        # The last two terms are the permanent and temporary impact costs.
        perm_impact   = 0.5 * gamma * X0**2
        temp_impact   = eta_tilde * np.sum(rates**2) * tau
        fixed_cost    = eps * abs(X0)
        expected_cost = fixed_cost + perm_impact + temp_impact

        # ------------------------------------------------------------------
        # Variance of execution cost
        # ------------------------------------------------------------------
        # Var[X] = σ² · Σ x_j²·τ   (sum over interior nodes)
        # (position risk: the remaining inventory is exposed to price moves)
        cost_variance = sigma**2 * np.sum(x_nodes[:-1]**2) * tau

        # Convert expected cost to bps of notional
        expected_cost_bps = expected_cost / (abs(X0) * self.S0) * 1e4

        return ExecutionSchedule(
            times=t_trades,
            inventory=x_nodes[:-1],
            trade_sizes=trades,
            trade_rates=rates,
            expected_cost=expected_cost,
            cost_variance=cost_variance,
            expected_cost_bps=expected_cost_bps,
            strategy="AC Optimal",
        )

    # ------------------------------------------------------------------
    # Benchmark strategies
    # ------------------------------------------------------------------

    def twap_trajectory(self, X0: float, T: float, n: int) -> ExecutionSchedule:
        """
        Time-Weighted Average Price (TWAP) — uniform liquidation schedule.
        x_j = X0 · (1 - j/n)
        """
        tau     = T / n
        j_nodes = np.arange(n + 1)
        t_nodes = j_nodes * tau
        x_nodes = X0 * (1 - j_nodes / n)
        trades  = x_nodes[:-1] - x_nodes[1:]
        rates   = trades / tau
        t_trades = (t_nodes[:-1] + t_nodes[1:]) / 2

        sigma, gamma, eta, eps = self.p.sigma, self.p.gamma, self.p.eta, self.p.epsilon
        eta_tilde = eta - 0.5 * gamma * tau

        perm_impact   = 0.5 * gamma * X0**2
        temp_impact   = eta_tilde * np.sum(rates**2) * tau
        fixed_cost    = eps * abs(X0)
        expected_cost = fixed_cost + perm_impact + temp_impact
        cost_variance = sigma**2 * np.sum(x_nodes[:-1]**2) * tau
        expected_cost_bps = expected_cost / (abs(X0) * self.S0) * 1e4

        return ExecutionSchedule(
            times=t_trades,
            inventory=x_nodes[:-1],
            trade_sizes=trades,
            trade_rates=rates,
            expected_cost=expected_cost,
            cost_variance=cost_variance,
            expected_cost_bps=expected_cost_bps,
            strategy="TWAP",
        )

    def front_loaded_trajectory(
        self, X0: float, T: float, n: int, alpha: float = 2.0
    ) -> ExecutionSchedule:
        """
        Front-loaded schedule: trade aggressively early (mimics IS strategy).
        x_j = X0 · (1 - j/n)^alpha   with alpha > 1 → front-loaded.
        """
        tau     = T / n
        j_nodes = np.arange(n + 1)
        t_nodes = j_nodes * tau
        x_nodes = X0 * (1 - j_nodes / n) ** alpha
        x_nodes[-1] = 0.0
        trades  = x_nodes[:-1] - x_nodes[1:]
        rates   = trades / tau
        t_trades = (t_nodes[:-1] + t_nodes[1:]) / 2

        sigma, gamma, eta, eps = self.p.sigma, self.p.gamma, self.p.eta, self.p.epsilon
        eta_tilde = eta - 0.5 * gamma * tau

        perm_impact   = 0.5 * gamma * X0**2
        temp_impact   = eta_tilde * np.sum(rates**2) * tau
        fixed_cost    = eps * abs(X0)
        expected_cost = fixed_cost + perm_impact + temp_impact
        cost_variance = sigma**2 * np.sum(x_nodes[:-1]**2) * tau
        expected_cost_bps = expected_cost / (abs(X0) * self.S0) * 1e4

        return ExecutionSchedule(
            times=t_trades,
            inventory=x_nodes[:-1],
            trade_sizes=trades,
            trade_rates=rates,
            expected_cost=expected_cost,
            cost_variance=cost_variance,
            expected_cost_bps=expected_cost_bps,
            strategy=f"Front-Loaded (α={alpha})",
        )

    # ------------------------------------------------------------------
    # Efficient frontier
    # ------------------------------------------------------------------

    def efficient_frontier(
        self,
        X0: float,
        T: float,
        n: int,
        lambdas: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        """
        Compute the mean-variance efficient frontier over a grid of risk-aversion λ.

        Returns
        -------
        pd.DataFrame with columns: lambda, expected_cost_bps, cost_std_bps
        """
        if lambdas is None:
            lambdas = np.logspace(-8, -4, 50)

        rows = []
        for lam in lambdas:
            try:
                sched = self.optimal_trajectory(X0, T, n, risk_aversion=lam)
                rows.append({
                    "lambda":            lam,
                    "expected_cost_bps": sched.expected_cost_bps,
                    "cost_std_bps":      np.sqrt(sched.cost_variance) / (abs(X0) * self.S0) * 1e4,
                })
            except ValueError:
                pass

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Strategy comparison table
    # ------------------------------------------------------------------

    def compare_strategies(
        self,
        X0: float,
        T: float,
        n: int,
        risk_aversion: float,
    ) -> pd.DataFrame:
        """
        Compare AC Optimal, TWAP, and Front-Loaded strategies.

        Returns
        -------
        pd.DataFrame with E[cost], Var[cost], E[cost] (bps) for each strategy.
        """
        schedules = [
            self.optimal_trajectory(X0, T, n, risk_aversion),
            self.twap_trajectory(X0, T, n),
            self.front_loaded_trajectory(X0, T, n, alpha=2.0),
            self.front_loaded_trajectory(X0, T, n, alpha=0.5),  # back-loaded
        ]
        # Adjust last strategy name
        schedules[-1].strategy = "Back-Loaded (α=0.5)"

        rows = []
        for s in schedules:
            rows.append({
                "Strategy":            s.strategy,
                "E[Cost] (bps)":       round(s.expected_cost_bps, 3),
                "√Var[Cost] (bps)":    round(np.sqrt(s.cost_variance) / (abs(X0) * self.S0) * 1e4, 3),
                "E[Cost] (USD)":       round(s.expected_cost, 2),
                "Utility (E+λ·Var)":   round(
                    s.expected_cost + risk_aversion * s.cost_variance, 4
                ),
            })

        df = pd.DataFrame(rows).set_index("Strategy")
        print("\n" + "="*60)
        print(f"  Strategy Comparison  |  X0={X0:,.0f}  T={T}s  n={n}  λ={risk_aversion:.1e}")
        print("="*60)
        print(df.to_string())
        print("="*60 + "\n")
        return df


# ---------------------------------------------------------------------------
# Calibration from tick data
# ---------------------------------------------------------------------------

def calibrate_from_ticks(
    df: pd.DataFrame,
    kyle_lambda: float,
    target_freq: str = "5min",
) -> ACParameters:
    """
    Calibrate Almgren-Chriss parameters from FX tick data.

    Parameters
    ----------
    df : pd.DataFrame
        Tick data with columns: mid, spread_bps, log_return, volume, timestamp.
    kyle_lambda : float
        Pre-estimated Kyle's λ (from MicrostructureAnalyzer.kyles_lambda).
    target_freq : str
        Resampling frequency for volatility estimation.

    Returns
    -------
    ACParameters
    """
    # ------------------------------------------------------------------
    # σ — price volatility (per second)
    # ------------------------------------------------------------------
    tmp = df.set_index("timestamp")["mid"].resample(target_freq).last().dropna()
    log_ret = np.log(tmp).diff().dropna()
    freq_seconds = pd.Timedelta(target_freq).total_seconds()
    sigma_per_period = log_ret.std()
    sigma = sigma_per_period / np.sqrt(freq_seconds)   # volatility per second

    # Convert from log-return to price-unit volatility
    sigma_price = sigma * df["mid"].mean()

    # ------------------------------------------------------------------
    # ε — fixed cost per trade ≈ half quoted spread
    # ------------------------------------------------------------------
    epsilon = df["spread"].mean() / 2

    # ------------------------------------------------------------------
    # η — temporary impact (from Kyle's λ and typical trade rate)
    # ------------------------------------------------------------------
    # In Kyle's framework: Δp = λ · flow  →  η ≈ λ × avg_volume_per_second
    # 'volume' is not produced by load_with_derived(); derive it from ask/bid volumes
    avg_vol_per_second = ((df["ask_volume"] + df["bid_volume"]) / 2).mean()
    eta = kyle_lambda

    # ------------------------------------------------------------------
    # γ — permanent impact: much smaller than temporary for liquid FX
    # Typically γ ≈ η / 10 for G10 majors
    # ------------------------------------------------------------------
    # γ much smaller than η: in G10 FX, permanent impact is ~1% of temporary
    # Constraint for numerical stability: γ < 2η/τ_typical  (τ_typical ≈ 60s)
    gamma = min(eta * 0.01, eta / (2 * 60) * 0.5)

    params = ACParameters(
        sigma=sigma_price,
        gamma=gamma,
        eta=eta,
        epsilon=epsilon,
    )

    print("\nCalibrated Almgren-Chriss Parameters")
    print(params)
    return params


# ---------------------------------------------------------------------------
# Simulation helper: realise a schedule on simulated price paths
# ---------------------------------------------------------------------------

def simulate_execution_cost(
    schedule: ExecutionSchedule,
    n_paths: int,
    sigma: float,
    S0: float,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Monte Carlo simulation of execution cost for a given schedule.

    For each simulated price path (arithmetic Brownian motion), computes the
    realised implementation shortfall:
        IS = Σ n_j · (p_j - S0)

    where p_j is the price at trade time j, n_j is the trade size, and S0
    is the arrival price.

    Parameters
    ----------
    schedule : ExecutionSchedule
    n_paths  : int     Number of Monte Carlo paths.
    sigma    : float   Per-second volatility in price units.
    S0       : float   Arrival (initial) mid price.
    seed     : int

    Returns
    -------
    pd.DataFrame with columns: path_id, realised_is, realised_is_bps
    """
    rng = np.random.default_rng(seed)
    n  = len(schedule.times)
    dt = np.diff(np.concatenate([[0], schedule.times]))   # time intervals

    results = []
    for path in range(n_paths):
        # Simulate mid-price path (ABM)
        dW  = rng.normal(0, 1, n)
        dp  = sigma * np.sqrt(dt) * dW
        prices = S0 + np.cumsum(dp)

        # Implementation shortfall: Σ trade_j × (price_j - S0)
        is_cost = np.sum(schedule.trade_sizes * (prices - S0))
        is_bps  = is_cost / (np.sum(schedule.trade_sizes) * S0) * 1e4
        results.append({"path_id": path, "realised_is": is_cost, "realised_is_bps": is_bps})

    return pd.DataFrame(results)
