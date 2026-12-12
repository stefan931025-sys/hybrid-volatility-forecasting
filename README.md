# Hybrid GARCH & Sequence Volatility-Regime Risk Framework

[![Hybrid Volatility Forecasting CI](https://img.shields.io/badge/CI-passing-brightgreen.svg)](https://github.com/stefan931025-sys/hybrid-volatility-forecasting/actions)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

A volatility-regime and risk-modeling framework in Python combining rolling GARCH(1,1) conditional variance estimation with sequence-based residual modeling (`model_v2.py`) and parametric Value-at-Risk / Kupiec backtesting (`backtest_engine.py`) for research and risk monitoring.

---

## Methodology Audit & Model Refinement

### 1. Look-Ahead Bias Controls (`model_main.py` -> `model_v2.py`)

* **Legacy Issue:** Fitting GARCH(1,1) parameters across the full sample prior to generating sequence model inputs risked leaking future variance information into earlier periods.
* **Refactored Approach:** Uses rolling-window estimation so GARCH parameters and volatility inputs at each step rely strictly on information available up to that point.

### 2. Data & Scaler Isolation

* **Legacy Issue:** Fitting `MinMaxScaler` across the combined dataset risked leaking out-of-sample scale boundaries into training sequences.
* **Refactored Approach:** Fits scaling parameters strictly on training data and applies a passive transform to out-of-sample evaluation windows.

### 3. Parametric Risk Backtesting (`backtest_engine.py`)

Evaluates volatility forecasts through risk boundaries and exception testing:

* **Parametric VaR:** Computes daily 95% and 99% parametric Value-at-Risk thresholds from forecasted conditional standard deviations ($\hat{\sigma}_{t+1}$).
* **Kupiec POF Backtest:** Evaluates exception frequency against theoretical tail probabilities to monitor model calibration during stress periods.

---

## Mathematical Specifications

### 1. Rolling GARCH(1,1) Conditional Variance

$$\sigma_t^2 = \omega + \alpha \varepsilon_{t-1}^2 + \beta \sigma_{t-1}^2, \quad \alpha + \beta < 1$$

### 2. Hybrid Sequence Volatility Forecast

$$\hat{\sigma}_{t+1} = \Phi_{\text{seq}}(\sigma_t^2, F_t, \dots, \theta)$$

### 3. Parametric Value-at-Risk (VaR) & Kupiec POF Test

$$\text{VaR}_{\alpha,t} = \mu_t + z_\alpha \hat{\sigma}_{t+1}$$

$$\text{LR}_{\text{POF}} = -2 \ln \left[ \frac{(1 - p)^{N - x} p^x}{(1 - \hat{p})^{N - x} \hat{p}^x} \right] \sim \chi^2(1)$$

Where $N$ is the total number of backtest observations, $x$ is the number of VaR exceptions, and $p$ is the expected tail failure probability ($1 - \text{confidence level}$).

---

## Repository Structure

```text
hybrid-volatility-forecasting/
├── .github/
│   └── workflows/
│       └── ci.yml                  # GitHub Actions automated test workflow
├── src/
│   └── black_litterman_optimizer.py # Portfolio weight & risk module
├── backtest_engine.py              # Parametric VaR & Kupiec POF backtester
├── generate_sample_data.py         # Synthetic sample series generator
├── master_pipeline.py              # End-to-end research pipeline
├── model_main.py                   # Legacy baseline model script
├── model_v2.py                     # Rolling-window hybrid volatility model
├── publish_linkedin.py             # Summary publishing helper
├── README.md                       # Research framework documentation
├── repo_auditor.py                 # Static AST analysis governance tool
├── requirements.txt                # Python dependencies
├── run_pipeline.py                 # Pipeline runner script
└── stress_test_simulation.py       # Scenario & stress-test simulation
