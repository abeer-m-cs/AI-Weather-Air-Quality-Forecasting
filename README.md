# 24-hour weather and air-quality forecasting (AQI, temperature, precipitation, humidity, UV, wind)

End-to-end ML system: hourly ingestion from Open-Meteo (weather, UV, precipitation probability, US AQI; OpenWeather and AQICN optional as cross-checks), feature engineering, Hopsworks Feature Store and
Model Registry, daily training of four model families, a four-agent LangGraph layer (forecast, alert, weather report,
drift), GitHub Actions CI/CD and a Streamlit dashboard.

```
Open-Meteo (+ optional OpenWeather / AQICN) -> GitHub Actions (hourly) -> feature pipeline -> Hopsworks Feature Store
                                                     |                         ^   |
GitHub Actions (daily / on drift) -> training -> Model Registry                |   v
                                                         LangGraph: forecast -> alert -> report -> drift --(drift)--> repository_dispatch -> training
                                                                                  Streamlit dashboard reads the Feature Store
```

## Quick start (no API keys): demo mode
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export DEMO_MODE=1 STORE_BACKEND=local        # synthetic data, parquet files in data/
python -m scripts.backfill --days 45
python -m scripts.train --reason first --lstm-epochs 15
python -m scripts.run_agents --trigger manual
streamlit run dashboard/app.py
python -m pytest -q
```
Demo data is synthetic. Use it only to check the plumbing; never for your real results.

## Real setup
1. Copy `.env.example` to `.env`; set `CITY`, `LAT`, `LON`, `TIMEZONE` and the keys (Hopsworks, Groq). Open-Meteo needs no
   key; OpenWeather and AQICN keys are optional cross-checks.
2. `python -m scripts.backfill --days 1095` for 3 years (about 10 Open-Meteo calls, one year each; safe to re-run). Read the `coverage_pct` and `warnings` it prints: a column with little real data gets imputed.
3. `python -m scripts.train --reason first`
4. `python -m scripts.run_pipeline && python -m scripts.run_agents`
5. GitHub: Settings -> Secrets and variables -> Actions. Secrets: `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT`, `GROQ_API_KEY`, optional `OPENWEATHER_API_KEY`, `AQICN_TOKEN`, `SLACK_WEBHOOK_URL`, `GH_DISPATCH_TOKEN`.
   Variables: `CITY`, `LAT`, `LON`, `TIMEZONE`, optional `AQICN_STATION`.
6. Deploy the dashboard on Streamlit Community Cloud: main file `dashboard/app.py`, Secrets: `HOPSWORKS_API_KEY`,
   `HOPSWORKS_PROJECT`, `CITY`, `LAT`, `LON`, `TIMEZONE`.

## Data sources (all free, no key needed for the main ones)
Final approach, agreed with the mentor:

| Metric | History (3 years) | Hourly job |
|---|---|---|
| Temperature, precipitation (mm), humidity, wind speed, wind direction | Open-Meteo **Historical Weather API** (ERA5, about 5 days behind) | Open-Meteo **Historical Forecast API** |
| UV index, precipitation probability | Historical Weather API **if it returns them**; they are usually empty there, so they come from the **Historical Forecast API** (checked automatically on every backfill) | Historical Forecast API (same source as the history) |
| Last ~6 days of history (not yet in ERA5) | Historical Forecast API | |
| AQI (`us_aqi`) and pollutants | Open-Meteo **Air Quality API** | Open-Meteo Air Quality API |

If the Historical Forecast API has nothing for the newest hours, the Forecast API's `past_days` is used as a last
fallback. The `source_weather`, `source_uv_pp` (UV and precipitation probability) and `source_aqi` columns record the
source of every hour. OpenWeather (free plan) and AQICN are **optional**: if their keys are in `.env` their live values
are stored as `*_ow` / `aqi_aqicn` cross-check columns (and as a backup when Open-Meteo has a gap). One Call 3.0 is
paid and is not used. Open-Meteo is free for non-commercial use (under 10,000 calls/day, CC BY 4.0); its air quality
data comes from CAMS, so the dashboard credits both. `python -m scripts.report_stats` shows the share of hours per source
and how far Open-Meteo is from the optional cross-checks.

## Layout
| Path | Purpose |
|---|---|
| `src/ingest` | Open-Meteo client (main), optional OpenWeather and AQICN clients, synthetic demo source |
| `src/features` | AQI calculation, fusion, imputation, feature engineering |
| `src/pipeline.py` | hourly run and backfill |
| `src/training` | baseline, SARIMAX, Ridge/RF, LSTM, evaluation, registry logic |
| `src/agents` | LangGraph graph, four agents, LLM wrapper with fallbacks, ledger |
| `src/logging_` | log buffer for the call log, failure log, drift log, decisions |
| `src/explain` | SHAP and LIME |
| `scripts/` | entry points used by GitHub Actions; `report_stats.py` builds report numbers |
| `dashboard/app.py` | Streamlit app |
| `.github/workflows` | hourly pipeline, daily/drift training, tests |

## Feature groups (all in the Hopsworks Feature Store)
`raw_observations`, `features`, `forecasts`, `forecast_ledger`, `agent_state`, `alerts`, `reports`, `agent_call_log`,
`failure_log`, `drift_log`, `agent_decisions`, `model_metrics`, `explanations`, `training_reference`.
The Forecast Ledger is `forecast_ledger` (every forecast) plus `agent_state` (state shared between agent runs).

## Design decisions
* **24 hourly forecasts.** The newest 24 feature rows have no target; each row at time t forecasts t+24 h, so together
  they cover the next 24 hours. Targets are `value(t+24h)`.
* **Wind direction** is predicted as sin/cos and converted to degrees (angles break plain regression at 359 -> 0).
* **Rain probability** is a classifier on precipitation > 0.1 mm.
* **Model comparison** uses the same validation origins for every model; the naive baseline is "the value 24 h ago".
* **Registry rule:** a new model replaces the current one only if its validation RMSE is lower. (Validation windows
  move as data grows, so this compares scores from different windows; the report should mention it.)
* **LLM use is limited to wording.** Hazard detection is fixed rules; alert and report text fall back to the second
  Groq model, then to templates. Every call and every failure is logged.
* **Drift:** data drift = PSI > 0.25 confirmed by a KS test; model drift = recent MAE / validation MAE > 2. A crossing
  alerts the team (Slack) and sends `repository_dispatch` (12 h cooldown) to start the training workflow.

## Honest limitations
Hopsworks, Open-Meteo, OpenWeather, AQICN and Groq code paths were written against their public APIs but could not be run against
the live services when this repository was generated; the local store, synthetic data and mocked LLM paths are
covered by tests. Verify endpoint fields and your plan's quotas on first run.
