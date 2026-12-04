# FX optimal execution: Almgren–Chriss on EURUSD quotes

How much does front-loading a 30-minute EURUSD order reduce price risk, and what does it cost, compared with TWAP?

Data: Dukascopy top-of-book quotes, January–June 2023 (about 15.2 million ticks).
Calibration: January–February. Replay: March–June, 3,937 non-overlapping windows over 105 days.

## What is measured, what is assumed

| Quantity | Status |
|---|---|
| Volatility, quoted spread | measured on January–February |
| Price risk and spread paid by each schedule | observed on March–June quotes |
| **Market impact (temporary and permanent)** | **assumed, not estimated** |
| Risk aversion λ | a preference, reported as urgency κT |

The feed has no trades. Regressing mid changes on quoted size signed by the tick rule gives R² = 0.39, but **shuffling the sizes gives the same R² and slope**, and the sign alone gives 0.52. That regression cannot identify impact (notebook 1).

Impact therefore follows the rule of thumb of the numerical example in Almgren & Chriss (2001): trading at 1% of daily volume costs one spread; trading 10% moves the price by one spread. Accessible daily volume is assumed to be 100bn EUR and stress-tested from 10bn to 500bn.

## Out-of-sample results (March–June)

Urgency κT = 2 against TWAP:

| | TWAP | κT = 2 |
|---|---|---|
| Std of implementation shortfall (bps) | 4.35 | 3.70 |
| Spread paid (bps) | 0.163 | 0.164 |
| Expected cost, 1M EUR (bps, impact assumed) | 0.19 | 0.20 |
| Expected cost, 100M EUR (bps, impact assumed) | 2.98 | 3.51 |

* **Price risk falls by 14.8%** (95% interval 13.6–16.2%, bootstrap over days). With window starts shifted by 7, 15 or 22 minutes the reduction is about 20%.
* **Mean-variance utility improves by 4.9% for 100M EUR** (interval 3.2–6.5%) and by 0.7% for 1M EUR (0.2–1.2%). The model predicted 10.9% and 2.0%: realised TWAP risk was lower than predicted (4.35 vs 4.77 bps).
* The utility figure depends on λ and on the impact assumption. It is not a cost saving: front-loading **raises** expected cost.
* For 1M EUR, assumed impact is negligible next to price risk. The trade-off is material for orders of hundreds of millions.
* At low urgency (κT ≤ 1) the 1M EUR replay shows no gain over TWAP.

![Model](data/processed/fig_model.png)
![Out of sample](data/processed/fig_out_of_sample.png)

## Limitations

* Impact cannot be validated: the simulated orders are not in the historical quotes. Trade or fill data would be needed.
* Constant volatility, although risk varies strongly by session (TWAP std from 2.1 to 7.1 bps).
* The quoted spread was tighter in March–June than in the calibration period (0.33 vs 0.59 bps on average, sampled each minute), so assumed impact, which scales with the spread, may be conservative.
* One pair, one half-year, which includes the March 2023 banking stress.

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest -q
jupyter nbconvert --to notebook --execute --inplace notebooks/01_Quotes_and_Calibration.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_Model.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_Out_of_sample.ipynb
```

The first run downloads the ticks from Dukascopy into `data/raw/` (not versioned).

```
src/        data_loader, microstructure, calibration, almgren_chriss, backtest
notebooks/  1 quotes and calibration · 2 model · 3 out-of-sample replay
tests/      closed form vs numerical optimum, units, replay vs model moments
data/processed/  figures and result files written by the notebooks
```

## Reference

Almgren, R. and Chriss, N. (2001). Optimal execution of portfolio transactions. *Journal of Risk* 3(2), 5–39.
