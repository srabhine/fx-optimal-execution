import numpy as np
import pandas as pd

from src.almgren_chriss import ACParameters, AlmgrenChriss, impact_from_adv
from src.backtest import build_windows, replay

T, N, X = 1800.0, 30, 1e8
SPREAD = 5e-5
ETA, GAMMA = impact_from_adv(SPREAD, 1e11)
MODEL = AlmgrenChriss(ACParameters(sigma=2.5e-5, epsilon=SPREAD / 2, eta=ETA, gamma=GAMMA))


def test_impact_rule_units():
    rate = 0.01 * 1e11 / 86_400               # 1% of daily volume, EUR/s
    assert np.isclose(ETA * rate, SPREAD)
    assert np.isclose(GAMMA * 0.10 * 1e11, SPREAD)


def test_closed_form_matches_numerical_optimum():
    lam = MODEL.lambda_for_urgency(2.0, T, N)
    tau = T / N
    eta_t = ETA - 0.5 * GAMMA * tau
    # first-order conditions of the quadratic problem in x_1..x_{N-1}
    A = np.zeros((N - 1, N - 1))
    b = np.zeros(N - 1)
    a = lam * MODEL.p.sigma**2 * tau**2 / eta_t
    for i in range(N - 1):
        A[i, i] = 2 + a
        if i:
            A[i, i - 1] = -1
        if i < N - 2:
            A[i, i + 1] = -1
    b[0] = X
    x = np.linalg.solve(A, b)
    assert np.allclose(x, MODEL.inventory(X, N, 2.0)[1:-1], rtol=1e-9)
    assert np.isclose(MODEL.kappa(lam, T, N) * T, 2.0)


def test_schedule_is_optimal_for_its_lambda():
    lam = MODEL.lambda_for_urgency(2.0, T, N)
    u = lambda k: MODEL.expected_cost(MODEL.trades(X, N, k), T) + lam * MODEL.variance(MODEL.trades(X, N, k), T)
    assert u(2.0) < min(u(0.0), u(1.8), u(2.2))


def test_limits():
    assert np.allclose(MODEL.trades(X, N, 0.0), X / N)
    fast = MODEL.trades(X, N, 500.0)
    assert np.isclose(fast[0], X) and MODEL.variance(fast, T) < 1e-3
    assert np.isclose(MODEL.trades(X, N, 3.0).sum(), X)


def test_replay_matches_model_moments_on_random_walk():
    rng = np.random.default_rng(1)
    m = 20_000
    steps = rng.normal(0, MODEL.p.sigma * np.sqrt(60), (m, N - 1))
    mid = 1.08 + np.hstack([np.zeros((m, 1)), np.cumsum(steps, axis=1)])
    w = {"mid": mid, "half_spread": np.full((m, N), SPREAD / 2)}
    res = replay(MODEL, w, X, T, 2.0)
    assert np.isclose(res["price_term"].var(), MODEL.variance(res["trades"], T), rtol=0.03)
    assert np.isclose((res["buy"] + res["sell"]).mean() / 2, MODEL.expected_cost(res["trades"], T))


def test_windows_require_complete_data():
    idx = pd.date_range("2023-03-01", periods=90, freq="min")
    g = pd.DataFrame({"mid": 1.08, "spread": SPREAD}, index=idx)
    g.iloc[40] = np.nan
    w = build_windows(g, 30)
    assert list(w["start"]) == [idx[0], idx[60]]
    shifted = build_windows(g, 30, offset_min=15)
    assert list(shifted["start"]) == [idx[45]]
