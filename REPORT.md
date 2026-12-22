# Project report: 24-hour weather and air-quality forecasting for <CITY>

> Fill the `TODO` parts as you build. Run `python -m scripts.report_stats --out stats.md` to generate the
> numbers for sections 4 and 5 from the real logs. Screenshots of the dashboard help in section 5.

## 1. Data sources
**Final approach (agreed with the mentor).** All seven metrics come from Open-Meteo, in history and in the hourly job:

| Metric | History | Hourly job |
|---|---|---|
| Temperature, precipitation (mm), humidity, wind speed, wind direction | Historical Weather API (`archive-api.open-meteo.com`, ERA5 reanalysis, about 5 days behind real time) | Historical Forecast API |
| UV index, precipitation probability | Historical Weather API only if it returns them; they were empty there, so both come from the Historical Forecast API (`source_uv_pp`) | Historical Forecast API (same source) |
| Newest ~6 days of history (not yet in ERA5) | Historical Forecast API | |
| AQI = `us_aqi`, plus pollutants | Air Quality API (`air-quality-api.open-meteo.com`, CAMS data) | Air Quality API |

TODO: state what the backfill actually reported: `sources_used` (share of hours per source) and `coverage_pct`.
**Optional cross-checks.** OpenWeather (free current-weather and air-pollution endpoints) and AQICN are fetched only when
their keys are set; their values are stored in separate `*_ow` / `aqi_aqicn` columns, are not used as model inputs, and
fill a gap only when Open-Meteo has none. TODO: paste the agreement table from `python -m scripts.report_stats`.
OpenWeather One Call 3.0 was not used because it is a paid subscription.

**Fusion.** One record per hour (`src/features/fuse.py`); the `source_weather`, `source_uv_pp` and `source_aqi` columns record
which API produced each hour. If `us_aqi` is missing but pollutants exist, the US AQI is computed from the pollutants
(`src/features/aqi.py`) and marked as such.
**Precipitation probability.** It is a forecast product, not an observation, so it is used as an input feature
(`precip_prob`). The rain-probability forecast is a classifier trained on observed rain (precipitation above 0.1 mm).
**Backfill.** `python -m scripts.backfill --days 1095` (3 years, requested one year per call). Result for Karachi: 26,281 hourly rows; temperature, humidity, wind, precipitation, UV, pollutants and AQI were 100% real data. The Historical Weather API had UV and precipitation probability empty, so both came from the Historical Forecast API (all 26,281 hours). **Precipitation probability** does not exist in the Historical Forecast API for Karachi before about 25 April 2024 (3,063 consecutive hours from 19 Dec 2023) and for about 68 hours in December 2024, i.e. 88.1% coverage. These hours are imputed so the series stays gap-free, but flagged, and training/validation use only rows whose last 24 h of inputs and whose target hour are real (`real_data_mask` in `src/training/train.py`), so the models never learn from filled-in values. About 2.6 years of data remain for training.
**Known limitations.** (1) History weather is ERA5 reanalysis (about 25 km grid) while the newest days and the hourly job use
archived high-resolution forecasts, so the two can differ slightly. (2) UV and precipitation probability are model values,
not measurements. (3) The air quality data is CAMS model output (a coarse global grid outside Europe), not station data.
(4) AQICN has no history, so it cannot be used for training. TODO: measure and discuss each.

## 2. Imputation
Strict hourly grid, then per column: gap <= 3 h forward-fill; <= 12 h linear interpolation; longer gaps use the median
of the same hour of day, then the global median. Special cases: UV always uses the hour-of-day median; precipitation
gaps become 0; wind direction is imputed via sin/cos. Every imputed row is flagged (`was_imputed`, `n_imputed`).
TODO: share of imputed hours, which columns had the most gaps (see `stats["by_column"]`), outages observed.

## 3. Exploratory analysis and model choices
TODO: findings from `notebooks/eda.ipynb` (daily cycle, skew of precipitation, AQI persistence, stationarity).

| Family | Model | Why |
|---|---|---|
| Baseline | naive 24 h (value at T-24h) | the bar every model must beat |
| Statistical | SARIMAX, AR(2) + 24 h seasonal AR | captures daily seasonality with few parameters |
| Classical ML | Ridge (logistic for rain), Random Forest | uses lags, rolling stats and time features |
| Deep learning | LSTM (PyTorch), 24 h window, one network for all targets | sequence model |

Targets: AQI, temp, humidity, UV, wind speed, precipitation (regression), rain probability (classifier on
precip > 0.1 mm), wind direction as sin/cos converted to degrees. Time-based split: last 20% validation, with the 24 rows
before it purged so no target overlaps. Production model per target = lowest validation RMSE; the registry is only
updated when a new model beats the current one. TODO: paste the validation table (RMSE, MAE, R2 vs naive) and comment on
which family won for which metric and why.

## 4. Issues and fixes
Keep a running log here as problems happen. Examples to fill in with your real experience:
| Issue | Cause | Fix |
|---|---|---|
| OpenWeather UV and weather history need the paid One Call plan | free plan limits | all metrics from Open-Meteo (free), as agreed with the mentor |
| UV index and precipitation probability empty in the Historical Weather API | ERA5 does not provide them | taken from the Historical Forecast API, same source in the hourly job |
| Hopsworks insert is asynchronous, so the next step read stale data | materialization job | `wait_for_job=True` for features and raw data |
| GitHub cron started late | shared runners (5-15 min lag) | pipeline is idempotent and imputes missed hours |
| TODO | | |

## 5. Agent performance
### Alert quality
TODO: precision per metric from `report_stats` (alert counted as confirmed if the threshold was actually crossed),
examples of good and bad alerts, LLM wording vs template.
### Drift detection
TODO: number of checks and threshold crossings, whether detected drift was real, retraining triggered and its effect.
Data drift = PSI (> 0.25) confirmed by a KS test (p < 0.01); model drift = recent MAE / validation MAE (> 2.0).
### LLM call failures
TODO: success rate, failure types, median/p95 latency, how often fallbacks (second model, template) were used; link
to the Failed agent calls panel of the dashboard.
