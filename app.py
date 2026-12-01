import os
import time
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import assistant
import forecast as fc
import tracker

ICON = Path(__file__).with_name("assets") / "icon.png"      # the ingot logo: tab icon + assistant avatar
st.set_page_config(page_title="معيار · توقع سعر الذهب", page_icon=str(ICON), layout="wide",
                   initial_sidebar_state="collapsed")

# ================================================================ brand
GOLD, GOLD_LIGHT, GOLD_DEEP = "#D4A93C", "#F1D58A", "#9C7A22"
INK, CARD, LINE, TEXT, MUTED = "#0E0D0B", "#1A1814", "#2C2820", "#EFE9DC", "#A39B8B"
UP, DOWN = "#6FCF97", "#EB7A6E"
WARN = "#E39A57"                         # amber edge for warnings: distinct from the brand gold

LOGO = f"""<svg width="46" height="46" viewBox="0 0 48 48" aria-hidden="true">
<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
<stop offset="0" stop-color="{GOLD_LIGHT}"/><stop offset="1" stop-color="{GOLD_DEEP}"/></linearGradient></defs>
<path d="M10 33 L16 17 H32 L38 33 Z" fill="url(#g)"/>
<path d="M16 17 H32 L30 21 H18 Z" fill="#fff" opacity=".25"/>
<path d="M6 41 H42" stroke="{GOLD}" stroke-width="2.5" stroke-linecap="round"/>
<circle cx="35" cy="11" r="2" fill="{GOLD_LIGHT}"/><circle cx="40" cy="16" r="1.2" fill="{GOLD_LIGHT}"/>
</svg>"""

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@300;400;500;600;700&display=swap');

/* ---------- design tokens
   Type: six sizes only (12 / 14 / 16 / 20 / 28 / 44 px).
   Gold: two roles only - the key numbers (forecast range, calculator total) and what is
   selected or interactive (pills, active tab, selected card, links). Everything else is neutral. */
:root {{ --fs-xs:.75rem; --fs-sm:.875rem; --fs-md:1rem; --fs-lg:1.25rem; --fs-xl:1.75rem; --fs-xxl:2.75rem; }}

html, body, [data-testid="stAppViewContainer"] *:not([data-testid="stIconMaterial"]):not(.material-symbols-rounded) {{
    font-family: 'IBM Plex Sans Arabic', 'Segoe UI', Tahoma, sans-serif;
}}
[data-testid="stAppViewContainer"] {{
    background: radial-gradient(1200px 500px at 85% -10%, rgba(212,169,60,.06), transparent 60%), {INK};
}}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stMainBlockContainer"] {{ direction: rtl; max-width: 1180px; padding-top: 1.4rem;
    font-variant-numeric: tabular-nums; }}                 /* digits line up in cards and tables */
[data-testid="stMainBlockContainer"] p, [data-testid="stMainBlockContainer"] li {{ text-align: right; }}
/* Streamlit forces text-align:left on markdown blocks; "start" follows the RTL direction */
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] * {{ text-align: start; }}
[data-testid="stHeaderActionElements"] {{ display: none; }}
/* dropdown menus render in a portal outside the main block */
[data-testid="stSelectboxVirtualDropdown"], [data-testid="stSelectboxVirtualDropdown"] * {{ direction: rtl; text-align: right; }}
[data-testid="stTooltipContent"] {{ direction: rtl; text-align: right; }}
.js-plotly-plot, [data-testid="stDataFrame"] {{ direction: ltr; }}
[data-testid="stWidgetLabel"] p {{ color:{MUTED}; font-size:var(--fs-sm); }}
[data-testid="stTabs"] button p {{ font-size:var(--fs-sm); }}
[data-testid="stTabs"] [aria-selected="true"] p {{ color:{GOLD_LIGHT}; font-weight:600; }}
.stButton button {{ border-radius:12px; }}
.stButton button p {{ white-space:normal; line-height:1.4; }}
/* the "?" help icons are 16px: give them a 28px tap area without moving anything */
[data-testid="stTooltipIcon"] button {{ padding:6px; margin:-6px; box-sizing:content-box; }}
[data-testid="stNumberInput"] input {{ direction:ltr; text-align:right; }}

/* ---------- header: brand and controls in one compact row */
.brand {{ display:flex; align-items:center; gap:.7rem; }}
.brand svg {{ flex-shrink:0; width:40px; height:40px; }}
.brand .title {{ font-size:var(--fs-xl); font-weight:700; line-height:1.1; color:{GOLD_LIGHT}; }}
.brand .tag {{ color:{MUTED}; font-size:var(--fs-xs); margin-top:.15rem; }}

/* ---------- option pills (segmented controls; Streamlit's joined style breaks in RTL) */
[data-testid="stButtonGroup"] [role="radiogroup"] {{ display:flex; flex-wrap:wrap; gap:.4rem; }}
[data-testid="stButtonGroup"] button[role="radio"] {{
    margin:0 !important; border-radius:999px !important; border:1px solid {LINE} !important;
    background:{CARD} !important; color:{TEXT} !important; padding:.3rem .9rem !important;
    min-height:2.2rem; transition: border-color .15s, background .15s; }}
[data-testid="stButtonGroup"] button[role="radio"] p {{ font-size:var(--fs-sm); }}
[data-testid="stButtonGroup"] button[role="radio"]:hover {{ border-color:{GOLD_DEEP} !important; }}
[data-testid="stButtonGroup"] button[aria-checked="true"] {{
    background:rgba(212,169,60,.14) !important; border-color:{GOLD} !important; }}
[data-testid="stButtonGroup"] button[aria-checked="true"] p {{ color:{GOLD_LIGHT} !important; font-weight:600; }}
[data-testid="stPopoverButton"] {{ min-height:2.4rem; }}

/* ---------- hero: two cards (Streamlit containers, so the horizon pills sit inside the forecast card) */
.st-key-now_card, .st-key-fc_card {{ background:{CARD}; border:1px solid {LINE}; border-radius:18px;
    padding:1.25rem 1.4rem; height:100%; gap:.4rem; }}
.st-key-hero [data-testid="stColumn"] > div {{ height:100%; }}
.eyebrow {{ color:{MUTED}; font-size:var(--fs-sm); margin-bottom:.35rem; }}
.big {{ font-size:clamp(var(--fs-xl), 9vw, var(--fs-xxl)); font-weight:700; color:{TEXT}; line-height:1.05; }}
.big small {{ font-size:var(--fs-md); color:{MUTED}; font-weight:500; margin-inline-start:.35rem; }}
.range-num {{ font-size:clamp(var(--fs-lg), 5.5vw, var(--fs-xl)); font-weight:700; color:{GOLD_LIGHT}; line-height:1.15; }}
.range-num small {{ font-size:var(--fs-md); color:{MUTED}; font-weight:500; }}
.chip {{ display:inline-block; padding:.15rem .6rem; border-radius:999px; font-size:var(--fs-xs);
    font-weight:600; margin-top:.6rem; }}
.chip.up {{ background:rgba(111,207,151,.12); color:{UP}; }}
.chip.down {{ background:rgba(235,122,110,.12); color:{DOWN}; }}
.chip.flat {{ background:rgba(255,255,255,.06); color:{MUTED}; }}
.sub {{ color:{MUTED}; font-size:var(--fs-sm); margin-top:.5rem; }}
.stats {{ display:grid; grid-template-columns:1fr 1fr; gap:.6rem 1rem; margin-top:1rem; padding-top:.85rem;
    border-top:1px solid {LINE}; }}
.stats div {{ display:flex; flex-direction:column; gap:.1rem; }}
.stats span {{ color:{MUTED}; font-size:var(--fs-xs); }}
.stats b {{ color:{TEXT}; font-size:var(--fs-sm); font-weight:600; }}

/* range bar: 80% in gold (the key range), 95% neutral */
.rb {{ position:relative; height:12px; margin:1.7rem 0 .5rem; direction:ltr; }}
.rb .t95 {{ position:absolute; inset:0; border-radius:999px; background:rgba(239,233,220,.10); }}
.rb .t80 {{ position:absolute; top:0; bottom:0; border-radius:999px;
    background: linear-gradient(90deg, {GOLD_DEEP}, {GOLD}, {GOLD_DEEP}); }}
.rb .mk {{ position:absolute; top:-7px; width:3px; height:26px; border-radius:2px; background:{TEXT}; }}
.rb .mk span {{ position:absolute; top:-22px; left:50%; transform:translateX(-50%); white-space:nowrap;
    font-size:var(--fs-xs); color:{TEXT}; }}
.rb-legend {{ display:flex; justify-content:space-between; color:{MUTED}; font-size:var(--fs-xs); direction:ltr; }}

/* ---------- neutral boxes */
.guide {{ border:1px solid {LINE}; background:rgba(255,255,255,.02); border-radius:14px;
    padding:.9rem 1.2rem; margin:1rem 0 .4rem; }}
.guide b {{ color:{TEXT}; }}
.guide ul {{ margin:.4rem 0 0; padding-right:1.1rem; }}
.guide li {{ margin:.2rem 0; color:{MUTED}; font-size:var(--fs-sm); }}
.guide li b {{ color:{TEXT}; }}
/* notices: one quiet card style; only the edge colour says what kind (info neutral, warning amber, error red)
   - replaces Streamlit's blue/yellow/red boxes, which clash with the palette */
[data-testid="stAlertContainer"], .banner {{ background:{CARD} !important; color:{TEXT} !important;
    border:1px solid {LINE}; border-inline-start:3px solid {MUTED}; border-radius:12px; padding:.75rem 1rem; }}
[data-testid="stAlertContainer"] p, [data-testid="stAlertContainer"] li {{ color:{TEXT}; font-size:var(--fs-sm); }}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]), .banner {{
    border-inline-start-color:{WARN}; background:rgba(227,154,87,.07) !important; }}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {{
    border-inline-start-color:{DOWN}; background:rgba(235,122,110,.08) !important; }}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {{ border-inline-start-color:{UP}; }}
.banner {{ margin:.4rem 0 .8rem; font-size:var(--fs-sm); }}

/* ---------- sections */
.section {{ font-size:var(--fs-lg); font-weight:700; color:{TEXT}; margin:1.6rem 0 .15rem; }}
.section.first {{ margin-top:.5rem; }}
.section-sub {{ color:{MUTED}; font-size:var(--fs-sm); margin-bottom:.6rem; }}
.foot {{ color:{MUTED}; font-size:var(--fs-xs); border-top:1px solid {LINE}; margin-top:2rem; padding-top:.9rem; }}
.foot a {{ color:{GOLD_LIGHT}; }}

/* ---------- cards in tabs: as many columns as fit (4 on desktop, 2 on most phones, 1 on the smallest) */
.grid {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap:.8rem; }}
.mini {{ background:{CARD}; border:1px solid {LINE}; border-radius:14px; padding:1rem 1.1rem; }}
.mini.sel {{ border-color:{GOLD}; }}
.mini .k {{ color:{TEXT}; font-weight:600; font-size:var(--fs-sm); }}
.mini .v {{ font-size:clamp(var(--fs-lg), 3.6vw, var(--fs-xl)); font-weight:700; color:{TEXT}; margin:.2rem 0; }}
.mini .r {{ color:{MUTED}; font-size:var(--fs-xs); }}
.f-card .v {{ font-size:var(--fs-lg); }}
.calc {{ background:{CARD}; border:1px solid {LINE}; border-radius:16px; padding:1.1rem 1.3rem; }}
.calc .total {{ font-size:var(--fs-xl); font-weight:700; color:{GOLD_LIGHT}; margin:.2rem 0 .6rem; }}
.calc .total small {{ font-size:var(--fs-md); color:{MUTED}; font-weight:500; margin-inline-start:.2rem; }}
.calc tr.sum td {{ font-weight:700; }}
.calc table {{ width:100%; border-collapse:collapse; font-size:var(--fs-sm); margin:0; }}
/* a bill: horizontal rules only (Streamlit draws a full grid around markdown table cells) */
.calc td {{ padding:.4rem 0; border:none; border-bottom:1px solid {LINE}; color:{TEXT}; }}
.calc td:last-child {{ text-align:left; direction:ltr; font-weight:600; padding-right:.75rem; }}
.calc .note {{ color:{MUTED}; font-size:var(--fs-xs); margin-top:.7rem; }}

/* ---------- assistant */
.chat-intro {{ display:flex; gap:.9rem; align-items:flex-start; background:{CARD}; border:1px solid {LINE};
    border-radius:16px; padding:1rem 1.2rem; margin:.3rem 0 1rem; }}
.chat-intro svg {{ flex-shrink:0; width:40px; height:40px; }}
.chat-intro .ttl {{ font-size:var(--fs-lg); font-weight:700; color:{TEXT}; }}
.chat-intro .txt {{ color:{MUTED}; font-size:var(--fs-sm); margin-top:.2rem; }}
.badge {{ display:inline-block; font-size:var(--fs-xs); padding:.05rem .55rem; border-radius:999px;
    background:rgba(255,255,255,.06); color:{MUTED}; margin-inline-start:.4rem; vertical-align:middle; }}
[data-testid="stChatMessage"] {{ direction:rtl; border-radius:16px; padding:.75rem 1rem; margin-bottom:.6rem; }}
/* the visitor's question: a compact bubble (its icon avatar is "Custom");
   the assistant's answer: plain text beside the logo (an "Image" avatar) - long answers read better unboxed */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarCustom"]) {{
    background:#25211B; border:1px solid {LINE}; margin-inline-end:14%; }}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarImage"]) {{
    background:transparent; border:none; }}
[data-testid="stChatInput"] textarea {{ direction:rtl; text-align:right; }}
/* suggested questions: small wrapping chips instead of a grid of big buttons */
.st-key-samples {{ flex-direction:row !important; flex-wrap:wrap !important; gap:.45rem !important; }}
.st-key-samples > div {{ width:auto !important; flex:0 0 auto !important; }}
.st-key-samples button {{ border-radius:999px !important; padding:.25rem .9rem !important; min-height:2.1rem;
    background:transparent !important; border:1px solid {LINE} !important; }}
.st-key-samples button:hover {{ border-color:{GOLD_DEEP} !important; }}
.st-key-samples button p {{ font-size:var(--fs-sm); color:{TEXT}; }}

/* ---------- small screens */
@media (max-width: 640px) {{
    /* brand, currency and karat on their own rows; unit + options side by side */
    .st-key-controls [data-testid="stColumn"]:nth-child(n+4) {{
        flex:1 1 calc(50% - .5rem) !important; min-width:calc(50% - .5rem) !important;
        width:calc(50% - .5rem) !important; }}
    .st-key-now_card, .st-key-fc_card {{ padding:1.1rem 1.15rem; }}
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarCustom"]) {{ margin-inline-end:6%; }}
    /* all five tabs visible on a phone, no sideways scrolling */
    [data-testid="stTabs"] [role="tablist"] {{ gap:.75rem; }}
}}
@media (max-width: 340px) {{ [data-testid="stTabs"] [role="tablist"] {{ gap:.35rem; }} }}   /* the smallest phones */
@media (max-width: 400px) {{
    [data-testid="stButtonGroup"] [role="radiogroup"] {{ gap:.3rem; }}
    [data-testid="stButtonGroup"] button[role="radio"] {{ padding:.3rem .62rem !important; }}
}}
</style>
""", unsafe_allow_html=True)

CURRENCIES = {
    "JOD": ("دينار أردني", "د.أ"), "USD": ("دولار أمريكي", "$"), "SAR": ("ريال سعودي", "ر.س"),
    "AED": ("درهم إماراتي", "د.إ"), "KWD": ("دينار كويتي", "د.ك"), "QAR": ("ريال قطري", "ر.ق"),
    "EGP": ("جنيه مصري", "ج.م"), "TRY": ("ليرة تركية", "₺"), "EUR": ("يورو", "€"),
}
PERIODS = {"3 أشهر": 3, "6 أشهر": 6, "سنة": 12, "3 سنوات": 36, "5 سنوات": 60}
AFTER = {"أسبوع": "بعد أسبوع", "شهر": "بعد شهر", "3 أشهر": "بعد 3 أشهر"}
PLOT_FONT = dict(family="IBM Plex Sans Arabic, Segoe UI, sans-serif", color=TEXT, size=12)


ar_date = assistant.ar_date


def money(x: float) -> str:
    return f"{x:,.2f}" if abs(x) < 100_000 else f"{x:,.0f}"


def round_money(x: float, digits: int = 2) -> float:
    """Round half-up, as people do by hand, so the lines of a bill add up to the total shown."""
    return float(Decimal(repr(x)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def qty(x: float) -> str:
    """A weight without needless zeros: 10 not 10.00, 2.5 not 2.50."""
    return f"{x:,.2f}".rstrip("0").rstrip(".")


def rng(a: float, b: float) -> str:
    """Numeric range that always reads low – high, even inside RTL text."""
    return f'<bdi dir="ltr" style="white-space:nowrap">{money(a)} – {money(b)}</bdi>'


def pct(x: float, digits: int = 2) -> str:
    return f'<bdi dir="ltr">{x:+.{digits}f}%</bdi>'


def rtl(t: str) -> str:
    """Wrap Arabic text with embedding marks so Plotly keeps '%' on the right side."""
    return "‫" + t + "‬"


def arabic_month_ticks(fig: go.Figure) -> None:
    """Date labels in Arabic that fit side by side even on a 320 px phone:
    months ("نوفمبر") for short ranges, "نوفمبر 26" across a new year (3 at most), years beyond 18 months."""
    xs = [pd.to_datetime(np.asarray(t.x)) for t in fig.data if t.x is not None and len(t.x)]
    if not xs:
        return
    lo, hi = min(x.min() for x in xs), max(x.max() for x in xs)
    months = pd.date_range(lo.to_period("M").to_timestamp(), hi, freq="MS")
    months = months[months >= lo] if len(months[months >= lo]) >= 2 else months
    if len(months) > 18:                                   # long ranges: one label per year
        years = months[months.month == 1]
        ticks = years[::max(1, int(np.ceil(len(years) / 4)))]
        text = [str(d.year) for d in ticks]
    else:
        two_years = lo.year != hi.year
        ticks = months[::max(1, int(np.ceil(len(months) / (3 if two_years else 4))))]
        text = [assistant.AR_MONTHS[d.month - 1] + (f" {d.year % 100:02d}" if two_years else "") for d in ticks]
    fig.update_xaxes(tickmode="array", tickvals=list(ticks), ticktext=text)


def style_fig(fig: go.Figure, height: int, ytitle: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=30, b=8), hovermode="x unified",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=PLOT_FONT,
        # legend under the chart: on narrow screens a top legend wraps over the lines
        legend=dict(orientation="h", yanchor="top", y=-0.1, x=0.5, xanchor="center", font=dict(color=MUTED)),
        hoverlabel=dict(bgcolor=CARD, bordercolor=LINE, font=dict(color=TEXT)),
        xaxis=dict(gridcolor="rgba(255,255,255,.05)", zeroline=False, tickangle=0, hoverformat="%d/%m/%Y"),
        yaxis=dict(gridcolor="rgba(255,255,255,.06)", zeroline=False, side="right", title=ytitle),
    )
    arabic_month_ticks(fig)
    return fig


# ================================================================ cached data
# Only successful downloads are cached (Streamlit never caches an exception). After a
# failure we wait RETRY_AFTER seconds before asking that source again, so an outage
# doesn't slow every click, and a short hiccup doesn't stick for the whole cache period.
RETRY_AFTER = 120


@st.cache_resource(show_spinner=False)
def _failed_at() -> dict:
    """When each live source last failed (shared by all visitors)."""
    return {}


def _may_try(source: str) -> bool:
    return time.time() - _failed_at().get(source, 0.0) > RETRY_AFTER


def _succeeded(source: str, value):
    """Forget an earlier failure (and any partial result) once a source works again."""
    _failed_at().pop(source, None)
    _partial().pop(source, None)
    return value


@st.cache_data(ttl=3600, show_spinner="جاري تحميل أسعار الذهب...")
def get_live_prices():
    s = fc.load_gold(10)
    fc.save_gold(s)
    return s


def get_prices() -> tuple[pd.Series, dict]:
    """Live prices from Yahoo; if it can't be reached, the copy saved on disk."""
    if _may_try("yahoo"):
        try:
            return _succeeded("yahoo", get_live_prices()), {"stale": False}
        except Exception:
            _failed_at()["yahoo"] = time.time()
    return fc.load_saved_gold(), {"stale": True}


@st.cache_data(ttl=600, show_spinner=False)
def get_live_spot() -> dict:
    spot = fc.load_spot()
    if spot is None:
        raise RuntimeError("spot price unavailable")   # raise, so the failure isn't cached
    return spot


def get_spot() -> dict | None:
    """Live spot price (cached 10 minutes); None while gold-api can't be reached."""
    if _may_try("spot"):
        try:
            return _succeeded("spot", get_live_spot())
        except Exception:
            _failed_at()["spot"] = time.time()
    return None

@st.cache_data(ttl=3600, show_spinner=False)
def get_fx(cur, prices):
    return fc.load_fx(cur, prices.index)

@st.cache_data(ttl=3600, show_spinner="جاري حساب التوقع...")
def get_forecast(prices, h):
    return fc.make_forecast(prices, h)

@st.cache_data(ttl=6 * 3600, show_spinner="جاري اختبار دقة التوقع على البيانات السابقة...")
def get_backtest(prices, h):
    bt = fc.backtest(prices, h, fc.horizon_origins(h))
    return bt, fc.backtest_summary(bt)

class PartialData(Exception):
    """A download that came back incomplete: shown now, but not cached for an hour."""

    def __init__(self, data, missing):
        super().__init__(f"incomplete: {missing}")
        self.data = data


@st.cache_resource(show_spinner=False)
def _partial() -> dict:
    """The last incomplete result per source, used until the next retry."""
    return {}


def _fetch(source: str, cached_fn, fallback):
    """A complete result (cached); else whatever arrived, retrying the source in 2 minutes."""
    if _may_try(source):
        try:
            return _succeeded(source, cached_fn())
        except PartialData as e:
            _partial()[source] = e.data
        except Exception:
            pass
        _failed_at()[source] = time.time()
    return _partial().get(source, fallback)


@st.cache_data(ttl=3600, show_spinner=False)
def get_live_fx_now() -> dict:
    fx = fc.load_fx_now(list(CURRENCIES))
    missing = [c for c in CURRENCIES if c not in fx]
    if missing:
        raise PartialData(fx, missing)
    return fx


def get_fx_now() -> dict:
    """Today's rate for each currency (at least the official pegs)."""
    return _fetch("fx", get_live_fx_now, {"USD": 1.0, **fc.PEGS})


@st.cache_data(ttl=3600, show_spinner=False)
def get_live_factors() -> pd.DataFrame:
    fac = fc.load_factors(2)
    missing = [t for t in fc.FACTORS if t not in fac or fac[t].dropna().empty]
    if missing:
        raise PartialData(fac, missing)
    return fac


def get_factors() -> pd.DataFrame:
    """Market factors (any that arrived); raises only when none could be loaded."""
    fac = _fetch("factors", get_live_factors, None)
    if fac is None:
        raise RuntimeError("مصدر البيانات غير متاح مؤقتاً")
    return fac

@st.cache_data(ttl=3600, show_spinner=False)
def record_forecasts(prices):
    """Save today's forecast for every horizon once (feeds the real track record)."""
    added = 0
    for h in fc.HORIZONS.values():
        try:
            added += tracker.record(prices, get_forecast(prices, h), h)
        except OSError:
            pass  # read-only disk (e.g. some hosts): the app still works without the log
    return added


# ================================================================ header + controls (one compact row)
# Labels are hidden visually (the pills say what they are) but kept for screen readers.
controls = st.container(key="controls")          # the key lets the CSS pair unit + options on phones
c_brand, c_cur, c_kar, c_unit, c_more = controls.columns([1.8, 1.3, 3.0, 1.25, .95], vertical_alignment="center")
c_brand.markdown(f"""<div class="brand">{LOGO}<div><div class="title">معيار</div>
<div class="tag">توقع أسعار الذهب</div></div></div>""", unsafe_allow_html=True)
cur = c_cur.selectbox("العملة", list(CURRENCIES), format_func=lambda c: CURRENCIES[c][0],
                      label_visibility="collapsed")
karat = c_kar.segmented_control("العيار", list(fc.KARATS), default="21", label_visibility="collapsed",
                                format_func=lambda k: f"عيار {k}") or "21"
unit = c_unit.segmented_control("الوحدة", ["غرام", "أونصة"], default="غرام",
                                label_visibility="collapsed") or "غرام"
with c_more.popover("خيارات", icon=":material/tune:", width="stretch"):
    basis = st.radio("نوع السعر", ["فوري (مثل المحلات)", "عقود آجلة COMEX"], index=0,
                     help="السعر الفوري هو ما تتبعه محلات الذهب. العقود الآجلة أعلى منه عادةً بأقل من 1%.")
    if st.button("تحديث البيانات الآن", icon=":material/refresh:", width="stretch"):
        st.cache_data.clear()
        _failed_at().clear()                # retry every source now, not in 2 minutes
        st.rerun()

notices = st.container()                          # data warnings show here, above the cards
hero = st.container(key="hero")
c_now, c_fc = hero.columns([1, 1.25], gap="medium")
now_card = c_now.container(key="now_card")
fc_card = c_fc.container(key="fc_card")
# the horizon lives inside the card it changes
hname = fc_card.segmented_control("مدة التوقع", list(fc.HORIZONS), default="شهر",
                                  label_visibility="collapsed") or "شهر"
h = fc.HORIZONS[hname]

# ================================================================ load
try:
    prices, info = get_prices()
    fx = get_fx(cur, prices)
except Exception as e:
    notices.error(f"تعذّر تحميل البيانات: {e}\n\nتأكد من اتصالك بالإنترنت ثم اضغط «تحديث البيانات الآن» من زر «خيارات».")
    st.stop()

if info.get("stale"):
    notices.markdown(f'<div class="banner">تعذّر الاتصال بمصدر الأسعار الآن، لذلك نعرض آخر نسخة محفوظة '
                     f'(إغلاق {ar_date(prices.index[-1])}). اضغط «تحديث» من زر «خيارات» لاحقاً.</div>',
                     unsafe_allow_html=True)

f = get_forecast(prices, h)
bt, summ = get_backtest(prices, h)
record_forecasts(prices)

# spot vs futures: scale the whole futures history by today's live spot/futures ratio
spot = get_spot() if basis.startswith("فوري") else None
ratio = spot["price"] / float(prices.iloc[-1]) if spot else 1.0
use_spot = spot is not None and 0.9 < ratio < 1.1
if not use_spot:
    ratio = 1.0
basis_label = "السعر الفوري (مقدّر)" if use_spot else "عقود COMEX الآجلة"
if basis.startswith("فوري") and not use_spot:
    notices.caption("تعذّر جلب السعر الفوري الآن، فالأرقام بسعر العقود الآجلة.")

cur_name, sym = CURRENCIES[cur]
in_cur = "بال" + " ال".join(cur_name.split())   # «بالدينار الأردني», «باليورو»
rate = float(fx.iloc[-1])
per_unit_usd = (1 / fc.GRAMS_PER_OZ if unit == "غرام" else 1.0) * fc.KARATS[karat] * ratio
per_unit = per_unit_usd * rate
conv = lambda x: np.asarray(x) * per_unit          # forecast: today's FX rate
local = prices * fx * per_unit_usd                  # history: each day's own FX rate
unit_label = f"{cur} / {unit} عيار {karat}"
gram24 = lambda usd_oz: usd_oz / fc.GRAMS_PER_OZ * ratio * rate   # 24k gram in local currency

last_date = prices.index[-1]
now = float(local.iloc[-1])
wk_hist = local[local.index <= last_date - pd.Timedelta(days=7)]   # same day last week
week_ago = float(wk_hist.iloc[-1]) if len(wk_hist) else now
end_c, end_lo, end_hi = (float(conv(v[-1])) for v in (f.central, f.lo80, f.hi80))
end_lo95, end_hi95 = float(conv(f.lo95[-1])), float(conv(f.hi95[-1]))
wk = (now / week_ago - 1) * 100
chg = (end_c / now - 1) * 100
year = local[local.index >= last_date - pd.DateOffset(years=1)]
hi52, lo52 = float(year.max()), float(year.min())


def chip(p: float, suffix: str) -> str:
    cls = "up" if p > 0.05 else "down" if p < -0.05 else "flat"
    arrow = "▲" if cls == "up" else "▼" if cls == "down" else "■"
    return f'<span class="chip {cls}">{arrow} {abs(p):.2f}% {suffix}</span>'


def pos(x: float) -> float:
    return float(np.clip((x - end_lo95) / (end_hi95 - end_lo95) * 100, 0, 100))


# ================================================================ hero
now_card.markdown(f"""
<div class="eyebrow">سعر {unit} عيار {karat} اليوم · {cur_name}</div>
<div class="big">{money(now)}<small>{sym}</small></div>
{chip(wk, "خلال أسبوع")}
<div class="stats">
  <div><span>آخر إغلاق</span><b>{ar_date(last_date)}</b></div>
  <div><span>عن أعلى سعر خلال سنة</span><b>{pct(-(1 - now / hi52) * 100, 1)}</b></div>
  <div><span>أعلى سعر خلال سنة</span><b>{money(hi52)}</b></div>
  <div><span>أدنى سعر خلال سنة</span><b>{money(lo52)}</b></div>
</div>""", unsafe_allow_html=True)

fc_card.markdown(f"""
<div class="eyebrow">{AFTER[hname]} ({ar_date(f.dates[-1])}) نتوقع أن يكون السعر بين</div>
<div class="range-num">{rng(end_lo, end_hi)} <small>{sym}</small></div>
<div class="rb">
  <div class="t95"></div>
  <div class="t80" style="left:{pos(end_lo):.1f}%; right:{100 - pos(end_hi):.1f}%"></div>
  <div class="mk" style="left:calc({pos(now):.1f}% - 1.5px)"><span>اليوم</span></div>
</div>
<div class="rb-legend"><span>{money(end_lo95)}</span><span dir="rtl">نطاق 95%</span><span>{money(end_hi95)}</span></div>
<div class="sub">احتمال 80% أن يقع السعر في هذا النطاق · القيمة الوسطى {money(end_c)} ({pct(chg)})</div>""",
                 unsafe_allow_html=True)

if f.failed:
    st.warning("تعذّر تشغيل النموذج: " + "، ".join(f.failed) + ". استُبدل بافتراض بقاء السعر كما هو.")

mape = summ.set_index("model")["mape"]
beats = mape["Ensemble"] < mape["Random walk"]
cov80 = bt["in_band80"].mean() * 100
fx_note = ("<li>التوقع يفترض بقاء سعر صرف العملة ثابتاً خلال المدة.</li>"
           if cur != "USD" and cur not in fc.PEGS else "")
weak = (f"<li>انتبه: لمدة {hname} وقع السعر داخل نطاق الـ80% في {cov80:.0f}% فقط من المرات، "
        "فالنطاق الحقيقي قد يكون أوسع.</li>" if cov80 < 72 else "")
st.markdown(f"""
<div class="guide"><b>كيف تقرأ التوقع؟</b>
<ul>
<li>الأهم هو <b>النطاق</b> لا الرقم الوسطي: في الاختبار على {len(bt)} حالة سابقة لمدة {hname}، وقع السعر الفعلي داخل نطاق الـ80% في {cov80:.0f}% من المرات.</li>
<li>{"الرقم الوسطي كان أدق قليلاً من افتراض بقاء السعر كما هو" if beats else "الرقم الوسطي لم يكن أدق من افتراض بقاء السعر كما هو"} (متوسط الخطأ {mape['Ensemble']:.1f}% مقابل {mape['Random walk']:.1f}%)، فلا تعتبر اتجاهه إشارة شراء أو بيع.</li>
{weak}{fx_note}<li>هذه قيمة المعدن الخام؛ استخدم «حاسبة الذهب» لإضافة أجرة الصياغة. ليست نصيحة استثمارية.</li>
</ul></div>
""", unsafe_allow_html=True)

# ================================================================ chart
st.markdown(f'<div class="section">حركة السعر والتوقع</div><div class="section-sub">سعر {unit} عيار {karat} '
            f'{in_cur} · المنطقة المظللة هي التوقع</div>', unsafe_allow_html=True)
# 6 months by default: with a year of history the forecast took only ~8% of the width
period = st.segmented_control("الفترة", list(PERIODS), default="6 أشهر", label_visibility="collapsed") or "6 أشهر"
hist = local[local.index >= last_date - pd.DateOffset(months=PERIODS[period])]

BAND95, BAND80 = "rgba(239,233,220,0.10)", "rgba(212,169,60,0.38)"   # neutral vs gold, easy to tell apart
fig = go.Figure()
fig.add_vrect(x0=last_date, x1=f.dates[-1], fillcolor="rgba(212,169,60,0.05)", line_width=0, layer="below")
fig.add_trace(go.Scatter(x=f.dates, y=conv(f.hi95), line=dict(width=0), showlegend=False, hoverinfo="skip"))
fig.add_trace(go.Scatter(x=f.dates, y=conv(f.lo95), fill="tonexty", line=dict(width=0), legendrank=4,
                         fillcolor=BAND95, name=rtl("نطاق 95%"), hoverinfo="skip"))
fig.add_trace(go.Scatter(x=f.dates, y=conv(f.hi80), line=dict(width=0), showlegend=False,
                         hovertemplate="أعلى 80%: %{y:,.2f}<extra></extra>"))
fig.add_trace(go.Scatter(x=f.dates, y=conv(f.lo80), fill="tonexty", line=dict(width=0), legendrank=3,
                         fillcolor=BAND80, name=rtl("نطاق 80%"),
                         hovertemplate="أدنى 80%: %{y:,.2f}<extra></extra>"))
fig.add_trace(go.Scatter(x=hist.index, y=hist.values, name="السعر الفعلي", legendrank=1,
                         line=dict(color=TEXT, width=1.8), hovertemplate="%{y:,.2f}<extra>السعر</extra>"))
fig.add_trace(go.Scatter(x=[last_date, *f.dates], y=[now, *conv(f.central)], name="القيمة الوسطى",
                         legendrank=2, line=dict(color=GOLD_LIGHT, width=2.4, dash="dot"),
                         hovertemplate="%{y:,.2f}<extra>متوقع</extra>"))
fig.add_shape(type="line", x0=last_date, x1=last_date, yref="paper", y0=0, y1=1,
              line=dict(color=MUTED, width=1, dash="dot"))
fig.add_annotation(x=last_date, yref="paper", y=1.0, yanchor="bottom", text="اليوم", showarrow=False,
                   xanchor="right", font=dict(color=MUTED, size=12))
fig.add_annotation(x=f.dates[len(f.dates) // 2], yref="paper", y=1.0, yanchor="bottom", text="التوقع",
                   showarrow=False, font=dict(color=GOLD_LIGHT, size=12))
style_fig(fig, 440)
span = float(max(hist.max(), conv(f.hi95).max()) - min(hist.min(), conv(f.lo95).min()))
fig.update_yaxes(tickformat=",.0f" if span >= 10 else ",.1f")       # no ".00" on round axis labels
st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

# ================================================================ AI assistant setup
def setting(name: str, default=None):
    """Read from Streamlit secrets (.streamlit/secrets.toml, or the cloud app's Secrets), then env."""
    try:
        value = st.secrets.get(name)
    except Exception:  # no secrets file at all
        value = None
    if value in (None, ""):
        value = os.environ.get(name, default)
    return value


# Which assistant answers: a free Gemini key wins, then a paid Claude key, else the built-in one.
GEMINI_KEY = setting("GEMINI_API_KEY") or setting("GOOGLE_API_KEY")
CLAUDE_KEY = setting("ANTHROPIC_API_KEY")
PROVIDER = (setting("CHAT_PROVIDER") or ("gemini" if GEMINI_KEY else "claude" if CLAUDE_KEY else "builtin")).lower()
if not {"gemini": GEMINI_KEY, "claude": CLAUDE_KEY, "builtin": True}.get(PROVIDER):
    PROVIDER = "builtin"
CHAT_MODEL = (setting("GEMINI_MODEL", assistant.GEMINI_DEFAULT_MODEL) if PROVIDER == "gemini"
              else setting("CLAUDE_MODEL", assistant.CLAUDE_DEFAULT_MODEL))
CLAUDE_EFFORT = setting("CLAUDE_EFFORT", assistant.CLAUDE_DEFAULT_EFFORT)
# AI questions only (the built-in assistant is unlimited). Gemini's own free quota is the real cap;
# for paid Claude these limits protect the bill.
SESSION_LIMIT = int(setting("CHAT_SESSION_LIMIT", 30 if PROVIDER == "gemini" else 15))
DAILY_LIMIT = int(setting("CHAT_DAILY_LIMIT", 1000 if PROVIDER == "gemini" else 100))
PROVIDER_INFO = {
    "builtin": ("مساعد مدمج · مجاني",
                "المساعد المدمج يجاوب من أرقام التطبيق مباشرة، وما بيرسل أسئلتك لأي جهة."),
    "gemini": ("ذكاء اصطناعي · Gemini مجاني",
               "الأسئلة تُرسل إلى Google Gemini (الخطة المجانية، وقد يستخدمها Google لتحسين منتجاته)، "
               "فلا تكتب معلومات شخصية."),
    "claude": ("ذكاء اصطناعي · Claude",
               "الأسئلة تُرسل إلى Claude من Anthropic لتوليد الإجابة، فلا تكتب معلومات شخصية."),
}
AVATARS = {"user": ":material/person:", "assistant": str(ICON)}   # one icon family + the brand logo


@st.cache_resource(show_spinner=False)
def get_ai_client(provider: str, api_key: str):
    return assistant.make_client(provider, api_key)   # with time limits, so a stall can't hang the chat


def chat_snapshot() -> assistant.Snapshot:
    """Live data for the assistant, built from the same cached numbers the page shows."""
    forecasts = {n: get_forecast(prices, hh) for n, hh in fc.HORIZONS.items()}
    accuracy = {n: assistant.accuracy_summary(*get_backtest(prices, hh)) for n, hh in fc.HORIZONS.items()}
    try:
        fac = get_factors()
        factors = fc.factor_summary(prices, fac)
        silver = float(fac["SI=F"].dropna().iloc[-1]) if "SI=F" in fac else None
    except Exception:
        factors, silver = [], None
    try:
        fx_now = dict(get_fx_now())
    except Exception:
        fx_now = {"USD": 1.0}
    fx_now[cur] = rate                      # exactly the rate the page uses
    track = {n: assistant.track_summary(tracker.evaluate(prices, hh)) for n, hh in fc.HORIZONS.items()}
    return assistant.make_snapshot(
        today=date.today(), prices=prices, ratio=ratio, spot_used=use_spot, fx_now=fx_now,
        currencies=CURRENCIES, view_cur=cur, view_karat=karat, view_unit=unit, forecasts=forecasts,
        accuracy=accuracy, factors=factors, silver_usd_oz=silver, track=track)


def typing_indicator(chunks, placeholder):
    """Show «يفكّر...» until the first piece of the answer arrives."""
    waiting = True
    for chunk in chunks:
        if waiting:
            placeholder.empty()
            waiting = False
        yield chunk
    if waiting:
        placeholder.empty()


# ================================================================ tabs
# five tabs, grouped by what a visitor came to do: ask, calculate, look up prices, dig deeper, check sources
t_chat, t_calc, t_prices, t_analysis, t_about = st.tabs(
    ["اسأل معيار", "حاسبة الذهب", "الأسعار", "التحليل", "عن البيانات"])
ANALYSIS_VIEWS = ["عوامل السوق", "دقة التوقع", "سجل التوقعات"]
FACTOR_SHORT = {"DX-Y.NYB": "الدولار", "^TNX": "عائد السندات", "^VIX": "مؤشر الخوف", "CL=F": "النفط",
                "SI=F": "الفضة"}

# ---------------------------------------------------------------- AI assistant
with t_chat:
    badge, privacy = PROVIDER_INFO[PROVIDER]
    st.markdown(f"""<div class="chat-intro">{LOGO}<div><div class="ttl">اسأل معيار
<span class="badge">{badge}</span></div>
<div class="txt">اسأل أي شي عن الذهب: السعر بأي عملة وعيار، قيمة ذهبك مع الصياغة، كم غرام بتجيب ميزانيتك،
التوقعات وقديش بتصيب، ليش السعر عم يتحرك، زكاة الذهب، والفرق بين العيارات. الإجابات مبنية على أرقام التطبيق الحية.</div></div></div>""",
                unsafe_allow_html=True)
    if PROVIDER == "builtin":
        with st.expander("بدك إجابات أذكى لأي سؤال؟ فعّل الذكاء الاصطناعي المجاني (اختياري)",
                         icon=":material/auto_awesome:"):
            st.markdown("""المساعد المدمج بيجاوب الأسئلة الشائعة. لإجابات مفتوحة على أي سؤال، فعّل **Google Gemini** مجاناً:
1. افتح [aistudio.google.com/apikey](https://aistudio.google.com/apikey) وسجّل دخول بحساب Gmail.
2. اضغط **Create API key** وانسخ المفتاح.
3. **على جهازك:** انسخ الملف `.streamlit/secrets.toml.example` باسم `secrets.toml` بنفس المجلد، وحط المفتاح بعد `GEMINI_API_KEY =`، وأعد تشغيل التطبيق.
4. **على Streamlit Cloud:** من إعدادات التطبيق ← Secrets الصق: `GEMINI_API_KEY = "مفتاحك"`

الخطة المجانية إلها حد يومي من الأسئلة، ولما يخلص بيرجع المساعد المدمج يجاوب تلقائياً. بالخطة المجانية ممكن Google يستخدم الأسئلة لتحسين منتجاته.""")
    if PROVIDER == "gemini":   # open the connection now, so it's ready by the time a question is typed
        assistant.keep_warm(get_ai_client("gemini", GEMINI_KEY), CHAT_MODEL)
    ss = st.session_state
    ss.setdefault("chat", [])
    ss.setdefault("asked", 0)
    box = st.container()
    with box:
        for m in ss.chat:
            with st.chat_message(m["role"], avatar=AVATARS[m["role"]]):
                st.markdown(m["content"])
    suggestions = st.empty()
    clicked = None
    if not ss.chat:
        with suggestions.container():
            st.caption("جرّب سؤالاً من هذه:")
            chips = st.container(key="samples")      # small wrapping chips
            samples = [f"كم سعر غرام عيار {karat} اليوم؟",
                       f"كم ثمن 20 غرام عيار {karat} إذا أجرة الصياغة 3 للغرام؟",
                       "ليش سعر الذهب تغيّر هالشهر؟", "شو الفرق بين عيار 21 وعيار 18؟",
                       "كيف أحسب زكاة الذهب؟", "قديش توقعاتكم دقيقة؟"]
            for i, s in enumerate(samples):
                if chips.button(s, key=f"sample_{i}"):
                    clicked = s
    is_ai = PROVIDER != "builtin"
    typed = st.chat_input("اكتب سؤالك عن الذهب...", max_chars=assistant.MAX_QUESTION_CHARS)
    question = (typed or clicked or "").strip()
    if question:
        suggestions.empty()
        with box:
            with st.chat_message("user", avatar=AVATARS["user"]):
                st.markdown(question)
            with st.chat_message("assistant", avatar=AVATARS["assistant"]):
                provider, note = PROVIDER, ""
                if is_ai and ss.asked >= SESSION_LIMIT:
                    provider, note = "builtin", "وصلت لحد الأسئلة الذكية بهالجلسة، فهذه إجابة المساعد المدمج"
                elif is_ai and not assistant.try_consume(DAILY_LIMIT):
                    provider, note = "builtin", "وصل المساعد الذكي لحده اليومي، فهذه إجابة المساعد المدمج"
                elif is_ai:
                    ss.asked += 1
                with st.spinner("لحظة، عم جهّز أرقام اليوم..."):
                    snap = chat_snapshot()
                result: dict = {}
                if provider == "builtin":
                    st.markdown("".join(assistant.answer("builtin", snap, [], question, result, note=note)))
                else:
                    thinking = st.empty()
                    thinking.caption(":material/hourglass_top: عم يفكّر... (إذا الاتصال بطيء وطوّل، بيجاوبك المساعد المدمج تلقائياً)")
                    client = get_ai_client(provider, GEMINI_KEY if provider == "gemini" else CLAUDE_KEY)
                    st.write_stream(typing_indicator(assistant.answer(
                        provider, snap, assistant.api_history(ss.chat), question, result,
                        client=client, model=CHAT_MODEL, effort=CLAUDE_EFFORT), thinking))
        ss.chat += [{"role": "user", "content": question},
                    {"role": "assistant", "content": result.get("text", "")}]
    c_info, c_new = st.columns([3, 1], vertical_alignment="center")
    left_txt = f"باقي لك {max(0, SESSION_LIMIT - ss.asked)} سؤال ذكي بهالجلسة. " if is_ai else ""
    c_info.caption(f"{left_txt}{privacy} الإجابات للمعلومة وليست نصيحة استثمارية.")
    if ss.chat and c_new.button("محادثة جديدة", icon=":material/add_comment:", width="stretch"):
        ss.chat = []
        st.rerun()

# ---------------------------------------------------------------- calculator
with t_calc:
    mode = st.segmented_control("ماذا تريد أن تحسب؟", ["قيمة ذهب عندي", "كم غراماً تشتري ميزانيتي"],
                                default="قيمة ذهب عندي") or "قيمة ذهب عندي"
    a, b, c, d = st.columns(4)
    ck = a.selectbox("العيار", list(fc.KARATS), index=list(fc.KARATS).index(karat),
                     format_func=lambda k: f"عيار {k}", key="calc_karat")
    making = c.number_input(f"أجرة الصياغة للغرام ({sym})", min_value=0.0, value=0.0, step=0.5,
                            help="المبلغ الذي يضيفه المحل على كل غرام. اسأل المحل عنه، ويختلف حسب القطعة.")
    tax = d.number_input("ضريبة / رسوم %", min_value=0.0, max_value=50.0, value=0.0, step=0.5,
                         help="إن وُجدت ضريبة على الصياغة أو المبيعات في بلدك.")
    g_now = gram24(float(prices.iloc[-1])) * fc.KARATS[ck]
    g_lo, g_hi = gram24(f.lo80[-1]) * fc.KARATS[ck], gram24(f.hi80[-1]) * fc.KARATS[ck]

    if mode == "قيمة ذهب عندي":
        grams = b.number_input("الوزن (غرام)", min_value=0.0, value=10.0, step=1.0)
        # one precision for the whole bill (whole units once it's big, like money()), and the total is
        # the sum of the rounded lines, so what's shown adds up exactly
        dp = 0 if grams * (g_now + making * (1 + tax / 100)) >= 100_000 else 2
        cash = lambda v: f"{v:,.{dp}f}"
        metal, mk = round_money(grams * g_now, dp), round_money(grams * making, dp)
        tx = round_money(mk * tax / 100, dp)
        buy = metal + mk + tx
        later = (f"<tr><td>القيمة الخام {AFTER[hname]} (نطاق 80%)</td>"
                 f"<td>{rng(grams * g_lo, grams * g_hi)}</td></tr>")
        if making > 0:   # what the visitor actually pays at the shop is the headline
            head, total = f"سعر شراء {qty(grams)} غرام عيار {ck} من المحل تقريباً", buy
            rows = (f"<tr><td>قيمة الذهب الخام</td><td>{cash(metal)}</td></tr>"
                    f"<tr><td>أجرة الصياغة</td><td>{cash(mk)}</td></tr>"
                    + (f"<tr><td>الضريبة على الصياغة</td><td>{cash(tx)}</td></tr>" if tax > 0 else "")
                    + f'<tr class="sum"><td>المجموع</td><td>{cash(buy)}</td></tr>' + later)
            note = ("عند البيع يدفع المحل عادةً قيمة الذهب الخام فقط "
                    f"({cash(metal)} {sym} تقريباً، وقد يخصم نسبة بسيطة)، ولا تُسترد أجرة الصياغة.")
        else:
            head, total = f"قيمة {qty(grams)} غرام عيار {ck} اليوم (ذهب خام)", metal
            rows = later
            note = ("هذا تقريباً ما يدفعه المحل عند البيع. لتعرف سعر الشراء من المحل، "
                    "أضف أجرة الصياغة التي يطلبها للغرام.")
        st.markdown(f"""<div class="calc"><div class="eyebrow">{head}</div>
<div class="total">{cash(total)} <small>{sym}</small></div>
<table>{rows}</table>
<div class="note">{note}</div></div>""", unsafe_allow_html=True)
    else:
        budget = b.number_input(f"الميزانية ({sym})", min_value=0.0, value=500.0, step=50.0)
        g_raw, g_tax = round_money(g_now), round_money(making * tax / 100)
        per_g = g_raw + round_money(making) + g_tax          # the sum of the lines shown
        grams = budget / per_g if per_g > 0 else 0.0
        rows = f"<tr><td>سعر الغرام الخام</td><td>{money(g_raw)}</td></tr>"
        if making > 0:
            rows += (f"<tr><td>أجرة الصياغة للغرام</td><td>{money(making)}</td></tr>"
                     + (f"<tr><td>الضريبة على الصياغة للغرام</td><td>{money(g_tax)}</td></tr>" if tax > 0 else "")
                     + f'<tr class="sum"><td>التكلفة الكاملة للغرام</td><td>{money(per_g)}</td></tr>')
        st.markdown(f"""<div class="calc"><div class="eyebrow">بميزانية {money(budget)} {sym} تشتري تقريباً</div>
<div class="total">{grams:,.2f} <small>غرام عيار {ck}</small></div>
<table>{rows}
<tr><td>قيمة ما تشتريه خاماً {AFTER[hname]} (نطاق 80%)</td><td>{rng(grams * g_lo, grams * g_hi)}</td></tr></table>
<div class="note">الأرقام تقديرية حسب {basis_label}. السعر النهائي يحدده المحل.</div></div>""",
                    unsafe_allow_html=True)

# ---------------------------------------------------------------- prices: all karats, then day by day
with t_prices:
    st.markdown(f'<div class="section first">كل العيارات</div><div class="section-sub">سعر ال{unit} اليوم '
                f'{in_cur}، والنطاق المتوقع {AFTER[hname]}.</div>', unsafe_allow_html=True)
    g = (1 / fc.GRAMS_PER_OZ if unit == "غرام" else 1.0) * rate * ratio
    cards = []
    for k, purity in fc.KARATS.items():
        p_now = prices.iloc[-1] * g * purity
        lo, hi = f.lo80[-1] * g * purity, f.hi80[-1] * g * purity
        cards.append(f"""<div class="mini{' sel' if k == karat else ''}"><div class="k">عيار {k}</div>
<div class="v">{money(p_now)} <span style="font-size:.85rem;color:{MUTED}">{sym}</span></div>
<div class="r">{AFTER[hname]}: {rng(lo, hi)}</div></div>""")
    st.markdown(f'<div class="grid">{"".join(cards)}</div>', unsafe_allow_html=True)
    st.caption(f"الأسعار حسب {basis_label}، وهي قيمة المعدن الخام دون أجرة الصياغة أو الضريبة.")

    st.markdown(f'<div class="section">التوقع يوماً بيوم</div><div class="section-sub">سعر ال{unit} عيار {karat} '
                f'{in_cur} لكل يوم تداول خلال مدة التوقع ({hname}).</div>', unsafe_allow_html=True)
    tbl = pd.DataFrame({
        "التاريخ": f.dates.strftime("%Y-%m-%d"),
        "القيمة الوسطى": conv(f.central),
        "أدنى (80%)": conv(f.lo80), "أعلى (80%)": conv(f.hi80),
        "أدنى (95%)": conv(f.lo95), "أعلى (95%)": conv(f.hi95),
    })
    st.dataframe(tbl[tbl.columns[::-1]].style.format({c: "{:,.2f}" for c in tbl.columns[1:]}),
                 hide_index=True, width="stretch", height=min(420, 38 + 35 * len(tbl)))
    st.download_button("تحميل الجدول (CSV)", data=tbl.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"gold_forecast_{cur}_{'g' if unit == 'غرام' else 'oz'}_{karat}k_{h}d.csv",
                       mime="text/csv", icon=":material/download:")
    st.caption("أيام التداول فقط، دون العطل الأسبوعية وعطل البورصة.")

# ---------------------------------------------------------------- analysis: three views behind one set of pills
def show_factors():
    st.write("هذه العوامل تساعد على **فهم** حركة الذهب، لكنها لا تدخل في حساب التوقع: "
             "تجربتها لا تجعل توقع الشهر أدق بشكل يُعتمد عليه.")
    try:
        fac = get_factors()
        cards = []
        for x in fc.factor_summary(prices, fac):
            name, why, last, ch, corr = x["name"], x["why"], x["last"], x["change_1m"], x["corr"]
            rel = ("يتحرك عكس الذهب غالباً" if corr < -0.2 else "يتحرك مع الذهب غالباً" if corr > 0.2
                   else "علاقته بالذهب ضعيفة حالياً")
            cards.append(f"""<div class="mini f-card"><div class="k">{name}</div>
<div class="v">{last:,.2f} {chip(ch, "خلال شهر")}</div>
<div class="r">{why}.<br>آخر سنة: {rel} (الارتباط <bdi dir="ltr">{corr:+.2f}</bdi>)</div></div>""")
        st.markdown(f'<div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(185px,1fr))">'
                    f'{"".join(cards)}</div>', unsafe_allow_html=True)

        # gold against ONE factor at a time, in brand colours: six overlapping lines in six hues were
        # unreadable (and failed a colour-blindness check); gold is the accent, the factor is neutral
        start = last_date - pd.DateOffset(months=6)
        series = {}
        for t in fc.FACTORS:
            if t in fac:
                s6 = fac[t].dropna()
                s6 = s6[s6.index >= start]
                if len(s6) > 5:
                    series[t] = s6
        if series:
            st.markdown('<div class="section">الذهب مقابل عامل واحد</div><div class="section-sub">'
                        'آخر 6 أشهر. اختر عاملاً لتقارن حركته بحركة الذهب (نقطة البداية = 100 للاثنين).</div>',
                        unsafe_allow_html=True)
            first = next(iter(series))
            pick = st.segmented_control("قارن الذهب مع", list(series), default=first,
                                        format_func=lambda t: FACTOR_SHORT.get(t, fc.FACTORS[t][0]),
                                        label_visibility="collapsed") or first
            g6 = prices[prices.index >= start]
            gi, fi = g6 / g6.iloc[0] * 100, series[pick] / series[pick].iloc[0] * 100
            fname = FACTOR_SHORT.get(pick, fc.FACTORS[pick][0])   # the pill's name; no Latin mixed into the label
            ffig = go.Figure()
            ffig.add_hline(y=100, line=dict(color=LINE, width=1, dash="dot"))
            # each legend entry carries the change over the period (labels at the line ends covered
            # the latest prices on phones); the sign stays left of the number, like pct()
            change = lambda s, name: rtl(f"{name} ‪{s.iloc[-1] - 100:+.1f}%‬")
            ffig.add_trace(go.Scatter(x=fi.index, y=fi, name=change(fi, fname), legendrank=2,
                                      line=dict(color=MUTED, width=1.8),
                                      hovertemplate=f"%{{y:.1f}}<extra>{fname}</extra>"))
            ffig.add_trace(go.Scatter(x=gi.index, y=gi, name=change(gi, "الذهب"), legendrank=1,
                                      line=dict(color=GOLD_LIGHT, width=2.4),
                                      hovertemplate="%{y:.1f}<extra>الذهب</extra>"))
            style_fig(ffig, 340)
            ffig.update_layout(legend_traceorder="reversed")      # right to left: gold first, on the right
            ffig.update_yaxes(tickformat=",.0f")
            st.plotly_chart(ffig, width="stretch", config={"displayModeBar": False})
        st.caption("الارتباط من -1 (عكس الذهب تماماً) إلى +1 (مع الذهب تماماً)، محسوب على التغيرات اليومية لآخر سنة. "
                   "المصدر: Yahoo Finance.")
    except Exception as e:
        st.info(f"تعذّر تحميل عوامل السوق الآن ({e}).")

def show_record():
    st.write("كل يوم يفتح فيه التطبيق يحفظ توقعه، ثم يقارنه بالسعر الحقيقي عند وصول تاريخه. "
             "هذا سجل حقيقي لتوقعات عُرضت قبل معرفة المستقبل، وليس اختباراً على الماضي.")
    ev = tracker.evaluate(prices, h)
    log = tracker.load_log()
    pending = log[(log["horizon"] == h) & (log["target_date"] > last_date)]
    if ev.empty:
        nxt = pending["target_date"].min() if not pending.empty else None
        st.info(f"لا توجد نتائج بعد لمدة {hname}: أول توقع محفوظ سيُقيَّم بتاريخ "
                f"{ar_date(nxt) if nxt is not None else '—'}. "
                f"عدد التوقعات المحفوظة بانتظار النتيجة: {len(pending)}.")
    else:
        st.markdown(f"""<div class="grid">
<div class="mini"><div class="r">توقعات تم تقييمها</div><div class="v">{len(ev)}</div><div class="r">لمدة {hname}</div></div>
<div class="mini"><div class="r">داخل نطاق 80%</div><div class="v">{ev['in_band80'].mean() * 100:.0f}%</div><div class="r">المثالي قرابة 80%</div></div>
<div class="mini"><div class="r">متوسط الخطأ</div><div class="v">{ev['error_pct'].mean():.1f}%</div><div class="r">للقيمة الوسطى</div></div>
<div class="mini"><div class="r">خطأ «السعر يبقى كما هو»</div><div class="v">{ev['naive_error_pct'].mean():.1f}%</div><div class="r">للمقارنة</div></div>
</div>""", unsafe_allow_html=True)
        show = pd.DataFrame({
            "تاريخ التوقع": ev["made_on"].dt.strftime("%Y-%m-%d"),
            "التاريخ المستهدف": ev["target_date"].dt.strftime("%Y-%m-%d"),
            "المتوقع (دولار/أونصة)": ev["central"], "الفعلي": ev["actual"],
            "الخطأ %": ev["error_pct"], "داخل النطاق": ev["in_band80"].map({True: "✓", False: "✗"}),
        })
        st.dataframe(show[show.columns[::-1]].style.format(
            {"المتوقع (دولار/أونصة)": "{:,.1f}", "الفعلي": "{:,.1f}", "الخطأ %": "{:.2f}"}),
            hide_index=True, width="stretch")
    st.caption(f"السجل محفوظ في الملف data/forecast_log.csv بجانب التطبيق. عدد كل التوقعات المحفوظة: {len(log)}.")

def show_accuracy():
    cov95 = bt["in_band95"].mean() * 100
    up_pred = (bt["Ensemble"] > bt["start"]).mean() * 100
    up_real = (bt["actual"] > bt["start"]).mean() * 100
    st.markdown(f"""<div class="grid">
<div class="mini"><div class="r">داخل نطاق 80%</div><div class="v">{cov80:.0f}%</div><div class="r">المثالي قرابة 80%</div></div>
<div class="mini"><div class="r">داخل نطاق 95%</div><div class="v">{cov95:.0f}%</div><div class="r">المثالي قرابة 95%</div></div>
<div class="mini"><div class="r">متوسط خطأ التوقع</div><div class="v">{mape['Ensemble']:.1f}%</div><div class="r">{AFTER[hname]} من التوقع</div></div>
<div class="mini"><div class="r">خطأ «السعر يبقى كما هو»</div><div class="v">{mape['Random walk']:.1f}%</div><div class="r">خط الأساس للمقارنة</div></div>
</div>""", unsafe_allow_html=True)
    st.write("")
    st.write(f"من {len(bt)} نقطة في الماضي توقعنا السعر {AFTER[hname]} دون أن يرى النموذج المستقبل، "
             f"ثم قارنّا بما حصل فعلاً. توقّع النموذج الصعود في {up_pred:.0f}% من الحالات، "
             f"وصعد السعر فعلاً في {up_real:.0f}% منها. عدد الحالات محدود، فالنسب تقريبية.")
    bfig = go.Figure()
    bfig.add_trace(go.Scatter(x=bt["target_date"], y=bt["actual"], name="السعر الفعلي", mode="lines+markers",
                              line=dict(color=TEXT, width=1.6), marker=dict(size=5)))
    bfig.add_trace(go.Scatter(x=bt["target_date"], y=bt["Ensemble"], name="ما توقعناه مسبقاً",
                              mode="lines+markers", line=dict(color=GOLD_LIGHT, dash="dot", width=2),
                              marker=dict(size=5)))
    style_fig(bfig, 340, "USD / أونصة")
    st.plotly_chart(bfig, width="stretch", config={"displayModeBar": False})
    with st.expander("تفاصيل كل نموذج"):
        names = {"Ensemble": "النموذج المدمج (المستخدم)", "ARIMA": "ARIMA",
                 "ETS": "التمهيد الأسي ETS", "Random walk": "خط الأساس: سعر اليوم كما هو"}
        s = summ.assign(model=summ["model"].map(names)).rename(columns={
            "model": "النموذج", "mape": "متوسط الخطأ %", "direction": "دقة الاتجاه %"})
        st.dataframe(s[s.columns[::-1]].style.format({"متوسط الخطأ %": "{:.2f}", "دقة الاتجاه %": "{:.0f}"},
                                                     na_rep="—"),
                     hide_index=True, width="stretch")

with t_analysis:
    view = st.segmented_control("القسم", ANALYSIS_VIEWS, default=ANALYSIS_VIEWS[0], key="analysis_view",
                                label_visibility="collapsed") or ANALYSIS_VIEWS[0]
    {"عوامل السوق": show_factors, "دقة التوقع": show_accuracy, "سجل التوقعات": show_record}[view]()

# ---------------------------------------------------------------- sources and method
with t_about:
    st.markdown("""
**مصادر البيانات**
- سعر الذهب: عقود الذهب الآجلة في بورصة COMEX التابعة لمجموعة CME (الرمز `GC=F`، [مواصفات العقد](https://www.cmegroup.com/markets/metals/precious/gold.contractSpecs.html)) بالدولار للأونصة، إغلاق يومي (تسوية مكتملة فقط) لآخر 10 سنوات، عبر [Yahoo Finance](https://finance.yahoo.com/quote/GC=F/history/).
- السعر الفوري (Spot) الذي تتبعه محلات الذهب: السعر اللحظي من [gold-api.com](https://gold-api.com). نحسب نسبته إلى آخر سعر للعقود الآجلة (عادةً أقل بأقل من 1%) ونطبّقها على التاريخ والتوقع، لذلك هو **تقدير** قريب جداً من الفوري وليس سجلاً فورياً رسمياً. السعر المرجعي العالمي هو [LBMA Gold Price](https://www.lbma.org.uk/prices-and-data/precious-metal-prices).
- عند تعذّر الاتصال بـ Yahoo يعرض التطبيق آخر نسخة ناجحة محفوظة على الجهاز، مع تنبيه واضح.
- أسعار الصرف: الريال السعودي 3.75 والدرهم الإماراتي 3.6725 والريال القطري 3.64 والدينار الأردني 0.709 لكل دولار، وهي أسعار الربط الرسمية للبنوك المركزية. باقي العملات من أزواج `USDxxx=X` في Yahoo Finance: الأسعار التاريخية محوّلة بسعر صرف يومها، والتوقع بآخر سعر صرف (لا نتوقع حركة العملة).
- عوامل السوق: مؤشر الدولار `DX-Y.NYB`، عائد السندات الأمريكية `^TNX`، مؤشر التقلب `^VIX`، النفط `CL=F`، الفضة `SI=F`، كلها من Yahoo Finance.
- الأونصة = 31.1034768 غرام. العيار 21 = 87.5% ذهب، 18 = 75%، 22 = 91.67%.

**النماذج**
1. **ARIMA(1,1,1) مع اتجاه**: نموذج إحصائي كلاسيكي للسلاسل الزمنية، يُطبَّق على لوغاريتم السعر.
2. **التمهيد الأسي (Holt) مع اتجاه مخمّد**: يلتقط الاتجاه الحديث ويخففه مع الوقت.
3. **المشي العشوائي**: يفترض أن أفضل تقدير هو سعر اليوم، ويعمل كصمام أمان ضد المبالغة.

التوقع النهائي هو متوسط النماذج الثلاثة، مدرّبة على آخر ~3 سنوات (750 يوم تداول). مدد التوقع: أسبوع = 5 أيام تداول، شهر = 22، 3 أشهر = 66.

**نطاق الثقة**: من التقلب الحالي بطريقة EWMA (طريقة RiskMetrics، λ = 0.94؛ J.P. Morgan/Reuters, *RiskMetrics Technical Document*, 1996)، ويتسع مع الجذر التربيعي للزمن.

**المراجع**: Hyndman & Athanasopoulos, *[Forecasting: Principles and Practice](https://otexts.com/fpp3/)* (ARIMA، التمهيد الأسي، اختبار الدقة بالأصل المتحرك)، والتنفيذ بمكتبة [statsmodels](https://www.statsmodels.org/).

**أيام التداول**: تُستبعد العطل الأسبوعية وعطل البورصة الأمريكية (مثل عيد الشكر وعيد الميلاد).

**حدود التوقع**
- النموذج يعتمد على حركة السعر نفسها فقط، ولا يعرف الأخبار أو قرارات الفائدة أو الحروب أو مشتريات البنوك المركزية.
- كلما طالت المدة ضعفت الدقة؛ لمدة 3 أشهر يكون النطاق أقل موثوقية.
- الأحداث المفاجئة قد تُخرج السعر من النطاق.
- هذه أداة تحليلية تعليمية، وليست نصيحة استثمارية.
""")

rate_txt = (f" · سعر الصرف: 1 دولار = {rate:,.4f} {cur}" + (" (ربط رسمي)" if cur in fc.PEGS else "")
            if cur != "USD" else "")
spot_txt = (f" · السعر الفوري الآن {spot['price']:,.1f} دولار للأونصة" if use_spot else "")
st.markdown(f"""<div class="foot">المصدر: {basis_label} · عقود COMEX (GC=F) عبر
<a href="https://finance.yahoo.com/quote/GC=F/history/" target="_blank">Yahoo Finance</a>{spot_txt}
· آخر إغلاق {ar_date(last_date)}{rate_txt} · أداة تحليلية، ليست نصيحة استثمارية.</div>""",
            unsafe_allow_html=True)
