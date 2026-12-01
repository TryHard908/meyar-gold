"""
Gold price data + 1-month forecast engine.

Data source: Yahoo Finance via yfinance
  - GC=F      : COMEX gold futures (front month), USD per troy ounce
  - USDxxx=X  : FX rates for converting to local currencies
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay,
                                    USMartinLutherKingJr, USMemorialDay, USPresidentsDay,
                                    USThanksgivingDay, nearest_workday, sunday_to_monday)
from pandas.tseries.offsets import CustomBusinessDay

warnings.filterwarnings("ignore")

GOLD_TICKER = "GC=F"
GRAMS_PER_OZ = 31.1034768
HORIZON = 22  # trading days ~ one calendar month
HORIZONS = {"أسبوع": 5, "شهر": 22, "3 أشهر": 66}
KARATS = {"24": 1.0, "22": 22 / 24, "21": 21 / 24, "18": 18 / 24}
# Official USD pegs (central banks of Saudi Arabia, UAE, Qatar, Jordan). Yahoo's quotes
# for SAR/QAR are often ~3% off the peg, so pegged currencies use the official rate.
PEGS = {"SAR": 3.75, "AED": 3.6725, "QAR": 3.64, "JOD": 0.709}


class _ExchangeHolidays(AbstractHolidayCalendar):
    """US exchange holidays with no COMEX settlement (Columbus/Veterans Day do trade)."""
    rules = [
        Holiday("NewYear", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("July4", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


TRADING_DAY = CustomBusinessDay(calendar=_ExchangeHolidays())


# ---------------------------------------------------------------- data
def load_gold(years: int = 10) -> pd.Series:
    df = yf.download(GOLD_TICKER, period=f"{years}y", interval="1d",
                     auto_adjust=False, progress=False)
    if df is None or df.empty:
        raise RuntimeError("تعذر تحميل بيانات الذهب من Yahoo Finance")
    close = df["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    s = close.dropna().astype(float)
    s.index = pd.to_datetime(s.index).tz_localize(None)
    # Yahoo includes the session still trading (it settles at 17:00 New York time);
    # keep only settled bars so "last close" is a real close.
    now_ny = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    s = s[s.index + pd.Timedelta(hours=17) <= now_ny]
    s.name = "gold_usd_oz"
    return s


DATA_DIR = Path(__file__).with_name("data")
CACHE_FILE = DATA_DIR / "gold_cache.csv"
SPOT_URL = "https://api.gold-api.com/price/XAU"


def save_gold(s: pd.Series) -> None:
    """Keep the last good download on disk, for when Yahoo can't be reached."""
    try:
        DATA_DIR.mkdir(exist_ok=True)
        s.to_csv(CACHE_FILE)
    except OSError:
        pass  # read-only disk: the app still works, just without the offline copy


def load_saved_gold() -> pd.Series:
    """The last good download saved on disk (raises if there is none)."""
    s = pd.read_csv(CACHE_FILE, index_col=0, parse_dates=True).iloc[:, 0].astype(float)
    s.name = "gold_usd_oz"
    return s


def load_gold_safe(years: int = 10) -> tuple[pd.Series, dict]:
    """Yahoo first; on failure fall back to the last good copy saved on disk."""
    try:
        s = load_gold(years)
        save_gold(s)
        return s, {"source": "live", "stale": False}
    except Exception as e:
        if CACHE_FILE.exists():
            return load_saved_gold(), {"source": "cache", "stale": True, "error": str(e)}
        raise


def load_spot() -> dict | None:
    """Live spot XAU/USD from gold-api.com (free, no key). None if unavailable."""
    try:
        r = requests.get(SPOT_URL, timeout=10, headers={"User-Agent": "gold-forecast-app"})
        r.raise_for_status()
        j = r.json()
        price = float(j["price"])
        if not 100 < price < 100_000:
            return None
        return {"price": price, "updated": pd.Timestamp(j.get("updatedAt")).tz_convert(None)
                if j.get("updatedAt") else None}
    except Exception:
        return None


FACTORS = {
    "DX-Y.NYB": ("مؤشر الدولار", "كلما قوي الدولار يميل الذهب للانخفاض"),
    "^TNX": ("عائد السندات الأمريكية 10 سنوات", "ارتفاع الفائدة يجعل الذهب (بلا عائد) أقل جاذبية"),
    "^VIX": ("مؤشر الخوف VIX", "القلق في الأسواق يدفع الناس للذهب كملاذ آمن"),
    "CL=F": ("النفط الخام", "ارتفاع النفط يرفع توقعات التضخم"),
    "SI=F": ("الفضة", "معدن ثمين يتحرك غالباً مع الذهب"),
}


def load_factors(years: int = 2) -> pd.DataFrame:
    df = yf.download(list(FACTORS), period=f"{years}y", interval="1d",
                     auto_adjust=False, progress=False)["Close"]
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df.dropna(how="all")


def factor_summary(prices: pd.Series, fac: pd.DataFrame) -> list[dict]:
    """Last value, 1-month change and 1-year daily-return correlation with gold, per factor."""
    gold_r = np.log(prices).diff()
    out = []
    for t, (name, why) in FACTORS.items():
        if t not in fac or fac[t].dropna().empty:
            continue
        s = fac[t].dropna()
        last = float(s.iloc[-1])
        m_ago = s[s.index <= s.index[-1] - pd.DateOffset(months=1)]
        ch = (last / float(m_ago.iloc[-1]) - 1) * 100 if len(m_ago) else 0.0
        joined = pd.concat([gold_r, np.log(s).diff()], axis=1, join="inner").dropna().tail(250)
        corr = float(joined.corr().iloc[0, 1]) if len(joined) > 30 else float("nan")
        out.append({"ticker": t, "name": name, "why": why, "last": last, "change_1m": ch, "corr": corr})
    return out


def load_fx_now(currencies: list[str]) -> dict[str, float]:
    """Latest units-per-USD for each currency (official pegs where they exist)."""
    out = {"USD": 1.0}
    out.update({c: PEGS[c] for c in currencies if c in PEGS})
    rest = [c for c in currencies if c not in out]
    if rest:
        df = yf.download([f"USD{c}=X" for c in rest], period="10d", interval="1d",
                         auto_adjust=False, progress=False)["Close"]
        if isinstance(df, pd.Series):
            df = df.to_frame(f"USD{rest[0]}=X")
        for c in rest:
            col = f"USD{c}=X"
            s = df[col].dropna() if col in df else pd.Series(dtype=float)
            if len(s):
                out[c] = float(s.iloc[-1])
    return out


def horizon_origins(h: int) -> int:
    """Backtest points per horizon: more for short horizons, at least 24."""
    return int(max(24, min(100, 500 // h)))


def load_fx(currency: str, dates: pd.DatetimeIndex) -> pd.Series:
    """Units of `currency` per 1 USD on each of `dates` (that day's rate)."""
    if currency == "USD":
        return pd.Series(1.0, index=dates)
    if currency in PEGS:
        return pd.Series(PEGS[currency], index=dates)
    df = yf.download(f"USD{currency}=X", start=dates[0] - pd.Timedelta(days=10),
                     interval="1d", auto_adjust=False, progress=False)
    if df is None or df.empty:
        raise RuntimeError(f"تعذر تحميل سعر صرف {currency}")
    close = df["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    fx = close.dropna().astype(float)
    fx.index = pd.to_datetime(fx.index).tz_localize(None)
    fx = fx[~fx.index.duplicated(keep="last")].sort_index()
    return fx.reindex(dates, method="ffill").bfill()


# ---------------------------------------------------------------- models
def _future_index(last: pd.Timestamp, h: int) -> pd.DatetimeIndex:
    return pd.date_range(last + pd.Timedelta(days=1), periods=h, freq=TRADING_DAY)


def model_naive(logp: np.ndarray, h: int) -> np.ndarray:
    return np.full(h, logp[-1])


def model_arima(logp: np.ndarray, h: int) -> np.ndarray:
    fit = ARIMA(logp, order=(1, 1, 1), trend="t").fit()
    return np.asarray(fit.forecast(h))


def model_ets(logp: np.ndarray, h: int) -> np.ndarray:
    fit = ExponentialSmoothing(logp, trend="add", damped_trend=True).fit()
    return np.asarray(fit.forecast(h))


MODELS = {"ARIMA": model_arima, "ETS": model_ets, "Random walk": model_naive}


def ewma_vol(logp: np.ndarray, lam: float = 0.94) -> float:
    """RiskMetrics EWMA daily volatility of log returns."""
    r = np.diff(logp)
    var = np.var(r[:60])
    for x in r[60:]:
        var = lam * var + (1 - lam) * x * x
    return float(np.sqrt(var))


def ensemble(logp: np.ndarray, h: int, failed: list | None = None) -> tuple[np.ndarray, dict]:
    parts = {}
    for name, fn in MODELS.items():
        try:
            parts[name] = fn(logp, h)
            if not np.all(np.isfinite(parts[name])):
                raise ValueError("non-finite forecast")
        except Exception:
            parts[name] = model_naive(logp, h)
            if failed is not None:
                failed.append(name)
    central = np.mean(list(parts.values()), axis=0)
    return central, parts


@dataclass
class Forecast:
    dates: pd.DatetimeIndex
    central: np.ndarray       # USD/oz
    lo80: np.ndarray
    hi80: np.ndarray
    lo95: np.ndarray
    hi95: np.ndarray
    parts: dict               # model name -> USD/oz path
    daily_vol: float
    failed: list              # models that errored and were replaced by the random walk


def make_forecast(prices: pd.Series, h: int = HORIZON, window: int = 750) -> Forecast:
    logp = np.log(prices.values[-window:])
    failed: list = []
    central, parts = ensemble(logp, h, failed)
    sigma = ewma_vol(logp)
    steps = np.sqrt(np.arange(1, h + 1)) * sigma
    return Forecast(
        dates=_future_index(prices.index[-1], h),
        central=np.exp(central),
        lo80=np.exp(central - 1.2816 * steps),
        hi80=np.exp(central + 1.2816 * steps),
        lo95=np.exp(central - 1.96 * steps),
        hi95=np.exp(central + 1.96 * steps),
        parts={k: np.exp(v) for k, v in parts.items()},
        daily_vol=sigma,
        failed=failed,
    )


# ---------------------------------------------------------------- backtest
def backtest(prices: pd.Series, h: int = HORIZON, n_origins: int = 24,
             window: int = 750) -> pd.DataFrame:
    """Rolling-origin test: forecast 1 month ahead from each of the last
    `n_origins` monthly points, compare with what actually happened."""
    logp_all = np.log(prices.values)
    n = len(logp_all)
    rows = []
    for k in range(n_origins, 0, -1):
        end = n - k * h
        if end < window:
            continue
        hist = logp_all[end - window:end]
        actual = float(np.exp(logp_all[end + h - 1]))
        start_price = float(np.exp(hist[-1]))
        central, parts = ensemble(hist, h)
        sigma = ewma_vol(hist)
        z = abs(np.log(actual) - central[-1]) / (sigma * np.sqrt(h))
        row = {
            "date": prices.index[end - 1],
            "target_date": prices.index[end + h - 1],
            "start": start_price,
            "actual": actual,
            "Ensemble": float(np.exp(central[-1])),
            "in_band80": z <= 1.2816,
            "in_band95": z <= 1.96,
        }
        for name, path in parts.items():
            row[name] = float(np.exp(path[-1]))
        rows.append(row)
    return pd.DataFrame(rows)


def backtest_summary(bt: pd.DataFrame) -> pd.DataFrame:
    out = []
    for m in ["Ensemble", "ARIMA", "ETS", "Random walk"]:
        err = (bt[m] - bt["actual"]).abs() / bt["actual"] * 100
        if m == "Random walk":
            direction = np.nan
        else:
            pred_up = bt[m] > bt["start"]
            real_up = bt["actual"] > bt["start"]
            direction = (pred_up == real_up).mean() * 100
        out.append({"model": m, "mape": err.mean(), "direction": direction})
    return pd.DataFrame(out)
