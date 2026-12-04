"""
Almgren-Chriss (2001) optimal execution, discrete-time version with linear impact.

Convention (parent order of X base-currency units, N slices of length tau):
  * slice k = 1..N trades n_k at the mid observed at time (k-1)*tau,
    so the first slice is done at the arrival price;
  * x_k = inventory left after slice k, x_0 = X, x_N = 0.

  E[IS]   = eps*X + 0.5*gamma*X^2 + (eta_tilde/tau) * sum n_k^2
  Var[IS] = sigma^2 * tau * sum_{k=1..N} x_k^2
  eta_tilde = eta - 0.5*gamma*tau

Units: price in USD per EUR, volume in EUR, time in seconds, IS in USD,
risk aversion lambda in 1/USD.

Impact is NOT estimated from data: the sample contains quotes, not trades
(see notebook 01). eta and gamma come from an explicit assumption,
`impact_from_adv`, and are stress-tested.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SECONDS_PER_DAY = 86_400


@dataclass(frozen=True)
class ACParameters:
    sigma: float    # price volatility, USD/EUR per sqrt(second)   -- measured
    epsilon: float  # half quoted spread, USD/EUR                  -- measured
    eta: float      # temporary impact, (USD/EUR) per (EUR/second) -- assumed
    gamma: float    # permanent impact, (USD/EUR) per EUR          -- assumed


def impact_from_adv(spread: float, adv_eur: float) -> tuple[float, float]:
    """
    Rule of thumb from the numerical example of Almgren & Chriss (2001):
      temporary: trading at a rate of 1% of daily volume costs one spread;
      permanent: trading 10% of daily volume moves the price by one spread.

    `adv_eur` is an assumption about accessible daily volume in EUR.
    Returns (eta, gamma).
    """
    eta = spread / (0.01 * adv_eur / SECONDS_PER_DAY)
    gamma = spread / (0.10 * adv_eur)
    return eta, gamma


class AlmgrenChriss:
    def __init__(self, params: ACParameters):
        self.p = params

    def _eta_tilde(self, tau: float) -> float:
        value = self.p.eta - 0.5 * self.p.gamma * tau
        if value <= 0:
            raise ValueError("eta - gamma*tau/2 must be positive")
        return value

    # -- risk aversion <-> urgency ------------------------------------------
    def kappa(self, lam: float, T: float, n: int) -> float:
        """Exact discrete urgency: cosh(kappa*tau) = 1 + lam*sigma^2*tau^2/(2*eta_tilde)."""
        tau = T / n
        return float(np.arccosh(1 + lam * self.p.sigma**2 * tau**2 / (2 * self._eta_tilde(tau))) / tau)

    def lambda_for_urgency(self, kappa_T: float, T: float, n: int) -> float:
        """Risk aversion (1/USD) whose optimal schedule has urgency kappa*T."""
        tau = T / n
        return float(2 * self._eta_tilde(tau) * (np.cosh(kappa_T / n) - 1) / (self.p.sigma**2 * tau**2))

    # -- schedules -----------------------------------------------------------
    @staticmethod
    def inventory(X: float, n: int, kappa_T: float) -> np.ndarray:
        """x_0..x_n. kappa_T = 0 is TWAP."""
        frac = np.linspace(0.0, 1.0, n + 1)
        if kappa_T < 1e-8:
            return X * (1 - frac)
        # sinh(k(1-f))/sinh(k), written to stay finite for large k
        k = kappa_T
        x = X * np.exp(-k * frac) * (-np.expm1(-2 * k * (1 - frac))) / (-np.expm1(-2 * k))
        x[-1] = 0.0
        return x

    @staticmethod
    def trades(X: float, n: int, kappa_T: float) -> np.ndarray:
        return -np.diff(AlmgrenChriss.inventory(X, n, kappa_T))

    # -- model moments -------------------------------------------------------
    def impact_cost(self, trades: np.ndarray, T: float) -> float:
        """Expected impact cost in USD (spread excluded)."""
        tau = T / len(trades)
        X = trades.sum()
        return float(0.5 * self.p.gamma * X**2 + self._eta_tilde(tau) / tau * np.sum(trades**2))

    def expected_cost(self, trades: np.ndarray, T: float) -> float:
        return float(self.p.epsilon * trades.sum() + self.impact_cost(trades, T))

    def variance(self, trades: np.ndarray, T: float) -> float:
        tau = T / len(trades)
        x_after = trades.sum() - np.cumsum(trades)
        return float(self.p.sigma**2 * tau * np.sum(x_after**2))
