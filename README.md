# Karachi Weather and Air Quality Forecasting

An end-to-end, serverless machine-learning system that forecasts the next 24 hours of weather and air quality for **Karachi**: US AQI, temperature, precipitation (amount and chance of rain), humidity, UV index, and wind speed and direction. Data arrives every hour, models retrain automatically, four AI agents write forecasts, alerts and reports, and a live dashboard shows everything.

## Links

| | |
|---|---|
| Live dashboard | https://YOUR-APP.streamlit.app |
| Project report (PDF) | [`docs/Report.pdf`](docs/Report.pdf) |
| Repository | https://github.com/abeer-m-cs/AI-Weather-Air-Quality-Forecasting |

## Features

- **Hourly feature pipeline**: fetches, fuses and imputes weather and air-quality data, builds features and stores raw data and features in the Hopsworks Feature Store. A 3-year backfill provides history with targets shifted 24 hours ahead.
- **Training pipeline**: compares five models per target (naive 24 h baseline, SARIMAX, Ridge, Random Forest, LSTM) on a time-based split with RMSE, MAE and R<sup>2</sup>. The Model Registry only replaces a model when the new one is better. It runs daily and whenever drift is detected.
- **Four LangGraph agents** that share state in a Forecast Ledger: Forecast, Alert, Weather Report and Drift. A Groq LLM writes the wording, with automatic model fallback and templates as a last resort.
- **Full logging** in the Feature Store: forecast ledger, every LLM call, every failure and every drift check.
- **CI/CD with GitHub Actions**: hourly pipeline, daily and drift-triggered training, and tests on every push.
- **Streamlit dashboard** with the weather report, 24-hour forecasts, agent activity and alerts, exploratory analysis, SHAP and LIME explanations, drift events and failed agent calls.
- **Runs entirely on free tiers.**

## Architecture

![Architecture](docs/images/architecture.png)

GitHub Actions runs the hourly pipeline: Open-Meteo data is fused, imputed and turned into features in Hopsworks. The agent layer then forecasts, raises alerts, writes the report and checks for drift. When drift crosses a threshold, the Drift Agent starts the training workflow, which registers a better model if it finds one. The dashboard only reads from the Feature Store.

## Tech stack

| Area | Technology |
|---|---|
| Data | Open-Meteo (Historical Weather, Historical Forecast and Air Quality APIs), free, no key |
| Feature Store and Model Registry | Hopsworks (free plan) |
| Models | statsmodels (SARIMAX), scikit-learn (Ridge, Random Forest), PyTorch (LSTM) |
| Agents and LLM | LangGraph, Groq API |
| Explainability | SHAP, LIME |
| Automation | GitHub Actions |
| Dashboard | Streamlit, Plotly |

## Project structure

| Path | Purpose |
|---|---|
| `src/ingest` | Open-Meteo client (main source), optional OpenWeather and AQICN cross-checks, synthetic demo source |
| `src/features` | AQI calculation, fusion, imputation, feature engineering |
| `src/pipeline.py` | hourly run and backfill |
| `src/training` | baseline, SARIMAX, Ridge, Random Forest, LSTM, evaluation, registry logic |
| `src/agents` | LangGraph graph, the four agents, LLM wrapper with fallbacks, ledger |
| `src/logging_` | buffer for the call log, failure log, drift log and decisions |
| `src/deferred.py` | batches log-table writes to save Hopsworks compute |
| `src/explain` | SHAP and LIME |
| `scripts/` | entry points used by GitHub Actions, plus `report_stats.py` for report numbers |
| `dashboard/` | Streamlit app (`app.py`, `theme_ui.py`, `favicon.png`) |
| `notebooks/eda.ipynb` | exploratory data analysis |
| `tests/` | pytest suite (34 tests) |
| `.github/workflows` | hourly pipeline, training, tests |

## Getting started

### Try it without any accounts (demo mode)

Demo mode uses synthetic data and local files. It is for checking that everything runs, not for real results.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export DEMO_MODE=1 STORE_BACKEND=local     # Windows: set DEMO_MODE=1 and set STORE_BACKEND=local
python -m scripts.backfill --days 45
python -m scripts.train --reason first --lstm-epochs 15
python -m scripts.run_agents --trigger manual
streamlit run dashboard/app.py
```

### Real setup

1. Create free accounts at [Hopsworks](https://www.hopsworks.ai) (and a project) and [Groq](https://console.groq.com). Open-Meteo needs no account.
2. Copy `.env.example` to `.env` and fill in the values (see Configuration). Never commit `.env`; it is git-ignored.
3. Load three years of history (about ten Open-Meteo calls, safe to re-run):
   ```bash
   python -m scripts.backfill --days 1095
   ```
4. Train the first models:
   ```bash
   python -m scripts.train --reason first
   ```
5. Run one hourly cycle:
   ```bash
   python -m scripts.run_pipeline
   python -m scripts.run_agents
   ```
6. Automate it: add the secrets and variables below to your GitHub repository (Settings, Secrets and variables, Actions). The workflows then run on schedule.
7. Deploy `dashboard/app.py` on [Streamlit Community Cloud](https://share.streamlit.io) and add the dashboard secrets.

## Configuration

| Name | Where | Purpose |
|---|---|---|
| `CITY`, `LAT`, `LON`, `TIMEZONE` | `.env`, GitHub variables, Streamlit secrets | the forecast location (Karachi, 24.86, 67.00, Asia/Karachi) |
| `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT` | `.env`, GitHub secrets, Streamlit secrets | Feature Store and Model Registry |
| `GROQ_API_KEY` | `.env`, GitHub secrets | LLM for alert and report wording |
| `OPENWEATHER_API_KEY`, `AQICN_TOKEN` | optional | cross-check sources, stored in separate columns |
| `SLACK_WEBHOOK_URL` | optional | team notification when drift is found |
| `GH_DISPATCH_TOKEN` | optional | lets the Drift Agent start the training workflow |
| `DEFER_WRITES`, `DEFER_FLUSH_EVERY_H` | hourly workflow | batch log tables to save Hopsworks compute (default every 6 hours) |
| `STORE_BACKEND`, `DEMO_MODE` | optional | `local` store and synthetic data for testing |

## How it works

**Data and features.** Temperature, precipitation, humidity and wind come from the Open-Meteo Historical Weather API (ERA5) and, for the newest hours, the Historical Forecast API. UV index and precipitation probability come from the Historical Forecast API, and AQI (`us_aqi`) from the Air Quality API. Missing hours are imputed and flagged, and the models train only on rows whose inputs and target are real data. Features are lags (1, 3, 6, 24 h), rolling means and standard deviations, and calendar encodings. The target for the row at time *t* is the value at *t* + 24 h.

**Models.** Wind direction is predicted as sin and cos and converted back to degrees. Rain probability is a classifier on precipitation above 0.1 mm. Every target gets five models, and the lowest validation RMSE is registered.

**Agents.**

| Agent | Job |
|---|---|
| Forecast | loads the registered models and writes 24 hourly forecasts and the ledger |
| Alert | fixed rules detect hazards; the LLM words short alerts for the public, sensitive groups and outdoor workers; the same alert is not repeated within 12 hours |
| Weather Report | writes a plain-language summary of the next 24 hours |
| Drift | data drift (PSI above 0.25 confirmed by a KS test, against a same-season reference) and model drift (recent MAE above twice the validation MAE); starts retraining with a cooldown |

The LLM only words things. Hazard detection and all numbers come from rules and models. If an LLM call fails, the wrapper retries with another Groq model and finally uses a template. Every call and failure is logged.

## Results

Validation window: 10 June to 19 December 2026. Gain is the RMSE improvement over the naive 24 h baseline.

| Target | Best model | RMSE | Baseline RMSE | Gain |
|---|---|---|---|---|
| AQI | Ridge | 10.29 | 13.70 | 24.9% |
| Rain (classifier) | Random Forest | 0.140 | 0.194 | 27.8% |
| UV index | Random Forest | 0.43 | 0.53 | 18.1% |
| Humidity (%) | Random Forest | 9.50 | 10.61 | 10.4% |
| Wind speed | Random Forest | 0.76 | 0.84 | 10.1% |
| Wind direction (degrees) | sin/cos champions | 31.3 | 34.2 | 8.5% |
| Temperature (C) | Random Forest | 0.87 | 0.93 | 6.4% |
| Precipitation (mm) | Random Forest | 0.052 | 0.052 | 0.0% |

Alert precision measured from the logs is 95% (19 of 20 alerts confirmed). Details, charts and the agent and drift analysis are in the [report](docs/Report.pdf).

## Limitations and status

- All values are model-based (ERA5, the Open-Meteo forecast archive, CAMS air quality), not station measurements.
- Precipitation probability does not exist for Karachi before about April 2024. Those hours are imputed and excluded from training.
- Precipitation amount (mm) does not beat the naive baseline, because Karachi is dry for most of the year. The rain classifier does beat it.
- Realised error for temperature, humidity and AQI in the newest weeks is higher than on validation, which matches the drift flags. This is discussed in the report.
- The Hopsworks free plan has a small monthly compute budget, and every write to a feature group starts a Spark job. The project switches off Hopsworks statistics jobs and batches its log tables (`src/deferred.py`). If the budget runs out, Hopsworks freezes compute until it resets, and the dashboard shows the last stored data.

## Testing

```bash
python -m pytest -q
```

The suite has 34 tests covering the data sources, features and imputation, agents and the LLM fallback chain, the model registry rule, and the batching of Feature Store writes.
