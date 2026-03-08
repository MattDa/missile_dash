"""
Data loading module for Iranian Missile Fire Count Dashboard.

============================================================
make sure each function returns a DataFrame with the
columns described in the docstrings.
============================================================
"""

import pandas as pd
import numpy as np

# ==============replace==============
# Seed for reproducible synthetic data
_RNG = np.random.default_rng(42)

# --- Configuration ---------------------------------------------------------
# Start date for the synthetic week of data.
# Change this or replace the functions entirely for real data.
DATA_START = pd.Timestamp("2026-02-28 00:00:00")
DATA_DAYS = 7  # one week of actuals
# ==============replace end==============


# --- Column name mapping ----------------------------------------------------
# Change these if your real data uses different column names.
COL_TIMESTAMP = "timestamp"   # hourly datetime column
COL_DATE = "date"             # daily date column
COL_COUNT = "count"           # missile count column
COL_MISSILE_TYPE = "missile_type"  # missile type column

# Missile types present in the data
MISSILE_TYPES = ["CRBM", "SRBM", "MRBM", "LRBM"]

# Average hourly rate per type (gives each type a distinct profile)
_TYPE_RATES = {"CRBM": 1.5, "SRBM": 2.5, "MRBM": 1.0, "LRBM": 0.5}


def load_hourly_data() -> pd.DataFrame:
    """
    Return hourly missile-fire counts broken out by missile type.

    Expected columns
    ----------------
    COL_TIMESTAMP   : datetime  – hour-level timestamps
    COL_COUNT       : int       – number of missiles fired that hour
    COL_MISSILE_TYPE: str       – missile type label
    """
    hours = pd.date_range(DATA_START, periods=DATA_DAYS * 24, freq="h")
    hour_of_day = hours.hour
    trend = np.linspace(0, 1.5, len(hours))

    frames = []
    for mtype, base in _TYPE_RATES.items():
        rate = base + base * 0.4 * np.sin(2 * np.pi * (hour_of_day - 2) / 24)
        rate = np.clip(rate + trend * (base / 4), 0.3, None)
        counts = _RNG.poisson(lam=rate)
        frames.append(pd.DataFrame({
            COL_TIMESTAMP: hours,
            COL_COUNT: counts,
            COL_MISSILE_TYPE: mtype,
        }))

    return pd.concat(frames, ignore_index=True)


def load_daily_data() -> pd.DataFrame:
    """
    Return daily missile-fire counts broken out by missile type.

    Expected columns
    ----------------
    COL_DATE        : datetime (date-level)
    COL_COUNT       : int – total missiles fired that day
    COL_MISSILE_TYPE: str – missile type label
    """
    hourly = load_hourly_data()
    daily = (
        hourly
        .assign(**{COL_DATE: hourly[COL_TIMESTAMP].dt.date})
        .groupby([COL_DATE, COL_MISSILE_TYPE], as_index=False)[COL_COUNT]
        .sum()
    )
    daily[COL_DATE] = pd.to_datetime(daily[COL_DATE])
    return daily
