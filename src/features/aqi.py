"""US EPA AQI (0-500) from pollutant concentrations.

OpenWeather's Air Pollution API reports concentrations in ug/m3 and its own 1-5 index, so we compute
the standard 0-500 AQI ourselves to be comparable with AQICN. Breakpoints follow the EPA table
(PM2.5 uses the 2024 revision). Hourly values are used as an approximation for the 8-hour O3/CO
averages, which is a documented simplification.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

# pollutant -> (unit conversion factor from ug/m3, [(conc_lo, conc_hi, aqi_lo, aqi_hi), ...])
_MOLAR = {"o3": 48.00, "no2": 46.01, "so2": 64.07, "co": 28.01}  # g/mol, at 25 C and 1 atm (24.45 L/mol)
_BP = {
    "pm2_5": [(0, 9.0, 0, 50), (9.1, 35.4, 51, 100), (35.5, 55.4, 101, 150), (55.5, 125.4, 151, 200),
              (125.5, 225.4, 201, 300), (225.5, 325.4, 301, 500)],
    "pm10": [(0, 54, 0, 50), (55, 154, 51, 100), (155, 254, 101, 150), (255, 354, 151, 200),
             (355, 424, 201, 300), (425, 604, 301, 500)],
    "o3": [(0, 54, 0, 50), (55, 70, 51, 100), (71, 85, 101, 150), (86, 105, 151, 200), (106, 200, 201, 300)],  # ppb
    "no2": [(0, 53, 0, 50), (54, 100, 51, 100), (101, 360, 101, 150), (361, 649, 151, 200),
            (650, 1249, 201, 300), (1250, 2049, 301, 500)],  # ppb
    "so2": [(0, 35, 0, 50), (36, 75, 51, 100), (76, 185, 101, 150), (186, 304, 151, 200),
            (305, 604, 201, 300), (605, 1004, 301, 500)],  # ppb
    "co": [(0, 4.4, 0, 50), (4.5, 9.4, 51, 100), (9.5, 12.4, 101, 150), (12.5, 15.4, 151, 200),
           (15.5, 30.4, 201, 300), (30.5, 50.4, 301, 500)],  # ppm
}


def _to_regulatory_units(pollutant: str, ugm3):
    if pollutant in ("pm2_5", "pm10"):
        return ugm3
    ppb = ugm3 * 24.45 / _MOLAR[pollutant]
    return ppb / 1000.0 if pollutant == "co" else ppb


def _sub_index(pollutant: str, conc):
    bp = _BP[pollutant]
    xs, ys = [], []
    for lo, hi, ilo, ihi in bp:
        xs += [lo, hi]
        ys += [ilo, ihi]
    conc = np.asarray(conc, dtype=float)
    out = np.interp(conc, xs, ys)  # clamps to 0 / 500 outside the table
    return np.where(np.isnan(conc), np.nan, out)


def compute_us_aqi(**ugm3) -> float | pd.Series | np.ndarray:
    """AQI = max sub-index over the pollutants given (any of pm2_5, pm10, o3, no2, so2, co; ug/m3).

    Accepts scalars, arrays or Series. Returns NaN where every pollutant is missing."""
    subs = []
    index = None
    for name, val in ugm3.items():
        if name not in _BP or val is None:
            continue
        if isinstance(val, pd.Series):
            index = val.index
        subs.append(_sub_index(name, _to_regulatory_units(name, np.asarray(val, dtype=float))))
    if not subs:
        return np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns are expected
        res = np.nanmax(np.vstack([np.atleast_1d(s) for s in subs]), axis=0) if len(subs) > 1 else np.atleast_1d(subs[0])
    res = np.where(np.isnan(res), np.nan, res)
    if index is not None:
        return pd.Series(res, index=index)
    return float(res[0]) if res.size == 1 else res
