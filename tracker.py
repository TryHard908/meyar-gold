"""
Real track record: every forecast the app makes is saved once per (data date, horizon),
and scored against the real price once its target date has passed. Unlike the backtest,
these are forecasts that were actually shown before the future was known.
"""
from __future__ import annotations

import pandas as pd

from forecast import DATA_DIR, Forecast

LOG_FILE = DATA_DIR / "forecast_log.csv"
COLUMNS = ["made_on", "horizon", "target_date", "start", "central", "lo80", "hi80"]


def load_log() -> pd.DataFrame:
    if not LOG_FILE.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(LOG_FILE, parse_dates=["made_on", "target_date"])
    return df[COLUMNS]


def record(prices: pd.Series, f: Forecast, h: int) -> bool:
    """Save today's forecast (USD/oz) if not saved yet. Returns True if a row was added."""
    made_on = prices.index[-1]
    log = load_log()
    if ((log["made_on"] == made_on) & (log["horizon"] == h)).any():
        return False
    row = pd.DataFrame([{
        "made_on": made_on, "horizon": h, "target_date": f.dates[-1],
        "start": float(prices.iloc[-1]), "central": float(f.central[-1]),
        "lo80": float(f.lo80[-1]), "hi80": float(f.hi80[-1]),
    }])
    DATA_DIR.mkdir(exist_ok=True)
    out = row if log.empty else pd.concat([log, row], ignore_index=True)
    out.to_csv(LOG_FILE, index=False, date_format="%Y-%m-%d")
    return True


def evaluate(prices: pd.Series, h: int | None = None) -> pd.DataFrame:
    """Rows whose target date has passed, with the real price and the error."""
    log = load_log()
    if h is not None:
        log = log[log["horizon"] == h]
    done = log[log["target_date"] <= prices.index[-1]].copy()
    if done.empty:
        return done.assign(actual=[], error_pct=[], in_band80=[])
    # price on the target date, or the last trading day before it
    done["actual"] = prices.reindex(done["target_date"], method="ffill").values
    done["error_pct"] = (done["central"] - done["actual"]).abs() / done["actual"] * 100
    done["naive_error_pct"] = (done["start"] - done["actual"]).abs() / done["actual"] * 100
    done["in_band80"] = (done["actual"] >= done["lo80"]) & (done["actual"] <= done["hi80"])
    return done.sort_values("made_on", ascending=False)
