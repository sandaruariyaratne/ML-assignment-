"""Pola: next-month food price forecasts for Sri Lankan markets.

Run from the project root:
    streamlit run app/streamlit_app.py
"""

import hashlib
import html
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import features as F  # noqa: E402
import forecast  # noqa: E402

# Streamlit Cloud reruns updated code without restarting the server: imported modules and cached
# objects stay in memory and can outlive the code that made them. CACHE_KEY fingerprints this app,
# the forecasting code, the models and the data. When it changes, the forecasting code is reloaded
# and the caches below rebuild, so a redeploy never mixes old and new code.
CACHE_KEY = hashlib.md5(b"".join(
    p.read_bytes() for p in [Path(__file__), ROOT / "src" / "forecast.py", ROOT / "src" / "features.py",
                             ROOT / "models" / "model_meta.json", ROOT / "data" / "processed" / "sl_food_prices.csv"]
)).hexdigest()
if getattr(forecast, "loaded_for", None) != CACHE_KEY:
    F = importlib.reload(F)
    forecast = importlib.reload(forecast)
    forecast.loaded_for = CACHE_KEY
Forecaster = forecast.Forecaster

REPO_URL = "https://github.com/sandaruariyaratne/ML-assignment-"
LEAF, PAPER, TURMERIC, CHILLI, LAGOON, INK, MUTED, LINE = (
    "#12372A", "#EEF2EA", "#E9A400", "#B3261E", "#1F6F8B", "#1B1F1C", "#55645A", "#C9D5C4")
UNITS = {"KG": "per kg", "Unit": "each", "L": "per litre", "750 ML": "per 750 ml bottle"}
UNIT_AXIS = {"KG": "Rs per kg", "Unit": "Rs each", "L": "Rs per litre", "750 ML": "Rs per 750 ml"}
# Since 2023 the "miscellaneous food" group holds only dried chilli
GROUP_NAMES = {"miscellaneous food": "dried chilli"}

st.set_page_config(page_title="Pola: food price forecasts for Sri Lanka", page_icon="🏷️", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:ital,wght@0,400;0,700;1,400&family=Big+Shoulders+Display:wght@600;700;800&family=Noto+Sans+Sinhala:wght@500&family=Noto+Sans+Tamil:wght@500&display=swap');

:root {
  --leaf: #12372A; --paper: #EEF2EA; --turmeric: #E9A400; --chilli: #B3261E;
  --lagoon: #1F6F8B; --ink: #1B1F1C; --muted: #55645A; --line: #C9D5C4;
}
.stApp { font-family: 'Atkinson Hyperlegible', sans-serif; color: var(--ink); }
[data-testid="stMainBlockContainer"] { max-width: 1120px; padding-top: 2.2rem; padding-bottom: 4rem; }
header[data-testid="stHeader"] { background: transparent; }

/* brand line */
.brand { display: flex; align-items: baseline; flex-wrap: wrap; gap: .4rem .9rem;
         color: var(--leaf); padding-bottom: .9rem; border-bottom: 2px solid var(--leaf); margin-bottom: 2rem; }
.brand-name { font-family: 'Big Shoulders Display', sans-serif; font-weight: 800; font-size: 1.75rem; line-height: 1; }
.brand-local { font-size: 1rem; color: var(--muted); }
.brand-local[lang="si"] { font-family: 'Noto Sans Sinhala', sans-serif; }
.brand-local[lang="ta"] { font-family: 'Noto Sans Tamil', sans-serif; }
.brand-note { margin-left: auto; color: var(--muted); font-size: .95rem; }

/* the question headline */
.stMarkdown h1.ask, h1.ask {
  font-family: 'Big Shoulders Display', sans-serif; font-weight: 700; color: var(--leaf);
  font-size: clamp(2.3rem, 5.2vw, 3.9rem); line-height: 1.02; letter-spacing: -.005em;
  max-width: 20ch; margin: 0 0 1.6rem; padding: 0;
}

/* inputs */
[data-testid="stSelectbox"] label p, [data-testid="stNumberInput"] label p { font-weight: 700; color: var(--leaf); font-size: 1rem; }
[data-testid="stNumberInput"] input { background: #fff; font-size: 1.05rem; }
.cond-head { margin: 1.1rem 0 .1rem; color: var(--muted); font-size: .92rem; max-width: 75ch; }
.cond-head b { color: var(--leaf); }
[data-testid="stSelectbox"] [data-baseweb="select"] > div { background: #fff; border-color: var(--line); min-height: 3rem; font-size: 1.05rem; }

/* price tag: the one animated moment, replayed whenever the forecast changes */
.tag-wrap { position: relative; padding-top: 48px; display: flex; justify-content: center; margin: .5rem 0 1rem; }
.tag-wrap::before { content: ""; position: absolute; top: 0; left: 50%; width: 12px; height: 12px;
                    margin-left: -6px; border-radius: 50%; background: var(--leaf); z-index: 2; }
.tag { position: relative; width: min(100%, 350px); background: var(--turmeric); color: var(--ink);
       border-radius: 16px 16px 20px 20px; padding: 2.6rem 1.7rem 1.5rem;
       outline: 2px dashed rgba(27,31,28,.22); outline-offset: -11px;
       box-shadow: 0 22px 30px -20px rgba(18,55,42,.65);
       transform-origin: 50% -42px; animation: swing-a 1.9s cubic-bezier(.3,.7,.35,1) both; }
.tag.v-b { animation-name: swing-b; }
.tag::before { content: ""; position: absolute; top: -48px; left: 50%; width: 2px; height: 68px;
               margin-left: -1px; background: var(--leaf); }
.tag::after { content: ""; position: absolute; top: 13px; left: 50%; width: 15px; height: 15px; margin-left: -7.5px;
              border-radius: 50%; background: var(--paper); box-shadow: inset 0 1px 3px rgba(0,0,0,.3); }
.tag-for { font-weight: 700; font-size: .95rem; }
.tag-item { font-size: 1.05rem; margin-top: .15rem; }
.tag-price { font-family: 'Big Shoulders Display', sans-serif; font-weight: 800; color: var(--ink);
             font-size: clamp(3.6rem, 9vw, 5.2rem); line-height: 1; margin: .7rem 0 .4rem;
             display: flex; align-items: flex-start; font-variant-numeric: tabular-nums; }
.tag-cur { font-size: .42em; margin: .18em .25em 0 0; }
.tag-unit { font-size: .98rem; }
.odo { display: inline-block; height: 1em; overflow: hidden; }
.odo-strip { display: flex; flex-direction: column; transform: translateY(calc(var(--d) * -1em));
             animation: roll-a 1.35s cubic-bezier(.15,.85,.25,1) both; animation-delay: calc(.45s + var(--i) * 90ms); }
.v-b .odo-strip { animation-name: roll-b; }
.odo-strip span { display: block; height: 1em; line-height: 1em; }
.sep { display: inline-block; line-height: 1em; }
/* Two identical copies of each animation: switching the name restarts it, because
   Streamlit updates the existing element instead of creating a new one. */
@keyframes swing-a {
  0%   { opacity: 0; transform: translateY(-22px) rotate(-16deg); }
  22%  { opacity: 1; transform: translateY(0) rotate(10deg); }
  42%  { transform: rotate(-6deg); }
  62%  { transform: rotate(3deg); }
  80%  { transform: rotate(-1.2deg); }
  100% { transform: rotate(0); }
}
@keyframes swing-b {
  0%   { opacity: 0; transform: translateY(-22px) rotate(-16deg); }
  22%  { opacity: 1; transform: translateY(0) rotate(10deg); }
  42%  { transform: rotate(-6deg); }
  62%  { transform: rotate(3deg); }
  80%  { transform: rotate(-1.2deg); }
  100% { transform: rotate(0); }
}
@keyframes roll-a { from { transform: translateY(0); } }
@keyframes roll-b { from { transform: translateY(0); } }
@media (prefers-reduced-motion: reduce) { .tag, .odo-strip { animation: none !important; } }

/* facts next to the tag */
dl.facts { margin: .4rem 0 0; }
.fact { display: flex; justify-content: space-between; align-items: baseline; gap: 1.2rem;
        padding: .95rem 0; border-bottom: 1px solid var(--line); }
.fact dt { color: var(--muted); }
.fact dd { margin: 0; font-weight: 700; text-align: right; font-size: 1.1rem; }
.fact dd small { display: block; font-weight: 400; font-size: .85rem; color: var(--muted); }
.up { color: var(--chilli); } .down { color: var(--lagoon); } .flat { color: var(--leaf); }
.note { color: var(--muted); font-size: .92rem; margin-top: .9rem; max-width: 60ch; }

/* tabs and footer */
[data-testid="stTabs"] button p { font-size: 1.02rem; font-weight: 700; }
.foot { margin-top: 3rem; padding-top: 1rem; border-top: 1px solid var(--line); color: var(--muted); font-size: .88rem; }
.foot a, .note a { color: var(--leaf); }
/* why this forecast */
.why-lead { max-width: 62ch; margin: .3rem 0 1.1rem; }
.why-row { display: grid; grid-template-columns: minmax(12rem, 1.2fr) minmax(10rem, 1fr) 4.6rem; gap: .4rem 1.4rem;
           align-items: center; padding: .7rem 0; border-bottom: 1px solid var(--line); }
.why-name { font-weight: 700; color: var(--leaf); }
.why-detail { display: block; color: var(--muted); font-size: .88rem; font-weight: 400; margin-top: .1rem; }
.why-track { position: relative; height: 14px; }
.why-track::before { content: ""; position: absolute; left: 50%; top: -6px; bottom: -6px; width: 1px; background: #8A9A8E; }
.why-bar { position: absolute; top: 0; height: 14px; border-radius: 3px; animation: grow-a .9s cubic-bezier(.2,.8,.3,1) both .25s; }
.why.v-b .why-bar { animation-name: grow-b; }
.why-bar.up { background: var(--chilli); left: 50%; transform-origin: left center; }
.why-bar.down { background: var(--lagoon); right: 50%; transform-origin: right center; }
.why-val { text-align: right; font-weight: 700; font-variant-numeric: tabular-nums; }
.why-val.up { color: var(--chilli); } .why-val.down { color: var(--lagoon); } .why-val.flat { color: var(--muted); }
.why-total { border-bottom: 2px solid var(--leaf); }
@keyframes grow-a { from { transform: scaleX(0); } }
@keyframes grow-b { from { transform: scaleX(0); } }
@media (prefers-reduced-motion: reduce) { .why-bar { animation: none !important; } }
@media (max-width: 640px) { .why-row { grid-template-columns: 1fr 4.6rem; } .why-track { grid-column: 1 / -1; grid-row: 2; } }
.about h3 { font-family: 'Big Shoulders Display', sans-serif; font-weight: 700; color: var(--leaf); font-size: 1.7rem; margin-top: 1.4rem; }
.about p, .about li { max-width: 68ch; line-height: 1.55; }
@media (max-width: 640px) { .brand-note { margin-left: 0; flex-basis: 100%; } }
</style>
"""


# ---------------------------------------------------------------- data
@st.cache_resource(show_spinner=False)
def get_forecaster(cache_key: str) -> Forecaster:
    return Forecaster()


@st.cache_data(show_spinner="Preparing forecasts")
def get_data(cache_key: str):
    df = F.load()
    fc = get_forecaster(cache_key)
    nxt = fc.next_month_rows(df)
    nxt = nxt.join(fc.explain(nxt).add_prefix("why_"))
    return df, nxt, fc.test_predictions(df), fc.category_error(), fc.results


def clean_market(name: str) -> str:
    return name.replace("(DEC}", "(DEC)").strip()


def fmt_price(x: float) -> str:
    return f"{x:,.2f}" if x < 100 else f"{x:,.0f}"


def rupees(x: float) -> str:
    return f"Rs {fmt_price(x)}"


def odometer(text: str) -> str:
    parts, i = [], 0
    for ch in text:
        if ch.isdigit():
            strip = "".join(f"<span>{n}</span>" for n in range(10))
            parts.append(f'<span class="odo"><span class="odo-strip" style="--d:{ch};--i:{i}">{strip}</span></span>')
            i += 1
        else:
            parts.append(f'<span class="sep">{html.escape(ch)}</span>')
    return "".join(parts)


def item_phrase(item: str) -> str:
    return item[0].lower() + item[1:]


def sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


def pct_text(v: float) -> str:
    return "0%" if abs(v) < 0.05 else f"{'+' if v > 0 else '−'}{abs(v):.1f}%"


def why_html(row, item, market_name, change, latest, target, anim_class) -> str:
    """Rows of reasons with bars, from the forecast's SHAP values (see Forecaster.explain)."""
    m1, m2, mt = latest.strftime("%B"), (latest - pd.DateOffset(months=1)).strftime("%B"), target.strftime("%B")

    def moved(new, old):
        if pd.isna(new) or pd.isna(old) or old <= 0:
            return None
        return (new / old - 1) * 100

    nat = moved(row["national_median_prev_month"], row["national_median_2m_ago"])
    here = moved(row["price_prev_month"], row["price_2m_ago"])
    gap = moved(row["price_prev_month"], row["national_median_prev_month"])
    def word(v):
        return "about the same" if abs(v) < 0.5 else f"{'up' if v > 0 else 'down'} {abs(v):.0f}%"
    market_bits = []
    if here is not None:
        market_bits.append(f"{word(here)} from {m2} to {m1}")
    if gap is not None:
        market_bits.append("close to the national price" if abs(gap) < 2 else
                           f"{abs(gap):.0f}% {'above' if gap > 0 else 'below'} the national price")
    if pd.isna(row["price_prev_month"]):
        market_bits = [f"no price recorded here in {m1}"]
    reasons = {
        "national": ("Nationwide price trend", f"National median {word(nat)} from {m2} to {m1}" if nat is not None
                     else "Recent national prices for this item"),
        "market": ("This market's recent prices", sentence("; ".join(market_bits)) or "Recent prices in this market"),
        "season": ("Time of year", f"How prices of {item_phrase(item)} usually move in {mt}"),
        "weather": ("Rainfall and temperature", f"{mt} rain {row['rain_mm']:.0f} mm (usual {row['rain_normal_mm']:.0f} mm), "
                    f"{row['temp_mean_c']:.1f} °C (usual {row['temp_normal_c']:.1f} °C); {m1} had {row['rain_prev_month_mm']:.0f} mm rain"),
        "item": ("The item and the market", f"What is typical for {item_phrase(item)} in {market_name}"),
        "base": ("Starting point", "The average monthly change across all items"),
    }
    total = row["why_total"]
    # scale so the reasons add up to the expected change shown above (the explanation is in log units and
    # the change in rupees, so the raw values differ from it by a fraction of a percent)
    scale = change / (total * 100) if abs(total) > 0.005 else 1.0
    vals = {k: row[f"why_{k}"] * 100 * scale for k in reasons}
    order = sorted((k for k in reasons if k != "base"), key=lambda k: -abs(vals[k])) + ["base"]
    biggest = max([abs(v) for v in vals.values()] + [abs(change)]) or 1.0  # the total is drawn too

    def line(name, detail, v, extra=""):
        cls = "flat" if abs(v) < 0.05 else ("up" if v > 0 else "down")
        bar = "" if cls == "flat" else f'<span class="why-bar {cls}" style="width:{abs(v) / biggest * 50:.1f}%"></span>'
        return (f'<div class="why-row {extra}"><div class="why-name">{html.escape(name)}'
                f'<span class="why-detail">{html.escape(detail)}</span></div>'
                f'<div class="why-track" aria-hidden="true">{bar}</div>'
                f'<div class="why-val {cls}">{pct_text(v)}</div></div>')

    top = order[0]
    lead = (f"The model expects {html.escape(item_phrase(item))} in {html.escape(market_name)} to be "
            f"<b>{pct_text(change)}</b> compared with {m1}. The biggest reason: "
            f"<b>{html.escape(reasons[top][0].lower())}</b> ({pct_text(vals[top])}). "
            "Red pushes the price up, blue pulls it down.")
    body = "".join(line(*reasons[k], vals[k]) for k in order)
    body += line("Expected change", f"{m1} price to the {mt} forecast", change, "why-total")
    return f'<div class="why {anim_class}"><p class="why-lead">{lead}</p>{body}</div>'


# ---------------------------------------------------------------- charts
def base_layout(fig: go.Figure, height: int, y_title: str = "") -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Atkinson Hyperlegible, sans-serif", color=INK, size=14),
        hoverlabel=dict(font_family="Atkinson Hyperlegible, sans-serif", bgcolor="white"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
    )
    fig.update_xaxes(showgrid=False, linecolor=LINE)
    fig.update_yaxes(gridcolor="#DCE4D8", zeroline=False, title=y_title, tickprefix="Rs ")
    return fig


def history_chart(df, track, row, item, market_name):
    start = pd.Timestamp(F.FULL_PANEL_START)
    hist = df[(df["commodity"] == item) & (df["market"] == row["market"]) & (df["date"] >= start)].sort_values("date")
    nat = df[(df["commodity"] == item) & (df["date"] >= start)].groupby("date")["price_lkr"].median()
    past = track[(track["commodity"] == item) & (track["market"] == row["market"])].sort_values("date")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=nat.index, y=nat.values, name="National median", mode="lines",
                             line=dict(color="#8A9A8E", width=2, dash="dot"),
                             hovertemplate="National median: Rs %{y:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=hist["date"], y=hist["price_lkr"], name=f"Price in {market_name}",
                             mode="lines+markers", line=dict(color=LEAF, width=3), marker=dict(size=5),
                             hovertemplate=f"{market_name}: Rs %{{y:,.2f}}<extra></extra>"))
    if len(past):
        fig.add_trace(go.Scatter(x=past["date"], y=past["forecast_lkr"], name="Model's forecast at the time",
                                 mode="markers", marker=dict(color="rgba(0,0,0,0)", size=10,
                                                             line=dict(color="#B07C00", width=2.5)),
                                 hovertemplate="Forecast: Rs %{y:,.2f}<extra></extra>"))
    if len(hist):
        last = hist.iloc[-1]
        fig.add_trace(go.Scatter(x=[last["date"], row["date"]], y=[last["price_lkr"], row["forecast_lkr"]],
                                 mode="lines", line=dict(color=TURMERIC, width=2.5, dash="dash"),
                                 showlegend=False, hoverinfo="skip"))
    err = row["err"]
    fig.add_trace(go.Scatter(
        x=[row["date"]], y=[row["forecast_lkr"]], name="Next month's forecast", mode="markers",
        marker=dict(color=TURMERIC, size=17, symbol="diamond", line=dict(color=INK, width=1.5)),
        error_y=dict(type="data", array=[row["forecast_lkr"] * err], color=TURMERIC, thickness=2, width=8),
        hovertemplate="Forecast: Rs %{y:,.2f}<extra></extra>"))
    base_layout(fig, 400, UNIT_AXIS.get(row["unit"], "Rs"))
    fig.update_layout(hovermode="x unified")
    return fig


def compare_chart(rows, market):
    """Dot plot: small price differences between markets stay visible, cheapest at the top."""
    r = rows.sort_values("forecast_lkr")
    sel = r["market"] == market
    median = r["forecast_lkr"].median()
    fig = go.Figure()
    fig.add_vline(x=median, line=dict(color="#8A9A8E", width=1.5, dash="dot"),
                  annotation_text="Median of all markets", annotation_position="top",
                  annotation_font=dict(color=MUTED, size=12))
    fig.add_trace(go.Scatter(
        x=r["forecast_lkr"], y=r["market_name"], mode="markers",
        marker=dict(size=np.where(sel, 15, 10), color=np.where(sel, TURMERIC, LEAF),
                    line=dict(color=np.where(sel, INK, LEAF), width=1.5)),
        hovertemplate="%{y}: Rs %{x:,.2f}<extra></extra>", showlegend=False))
    base_layout(fig, max(340, 22 * len(r) + 60))
    fig.update_xaxes(tickprefix="Rs ", gridcolor="#DCE4D8", showgrid=True)
    fig.update_yaxes(tickprefix="", showgrid=True, gridcolor="#E4EBE1", automargin=True,
                     autorange="reversed", categoryorder="array", categoryarray=list(r["market_name"]))
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10))
    return fig


def compare_map(rows, market):
    fig = go.Figure(go.Scattermap(
        lat=rows["latitude"], lon=rows["longitude"], mode="markers",
        marker=dict(size=[19 if m == market else 13 for m in rows["market"]], color=rows["forecast_lkr"],
                    colorscale=[[0, LAGOON], [0.5, TURMERIC], [1, CHILLI]], showscale=True,
                    colorbar=dict(title="Rs", thickness=12, len=.6, tickprefix="Rs ")),
        text=rows["market_name"], customdata=rows["forecast_lkr"],
        hovertemplate="%{text}: Rs %{customdata:,.2f}<extra></extra>"))
    fig.update_layout(map=dict(style="carto-positron", center=dict(lat=7.85, lon=80.75), zoom=6.2),
                      height=560, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Atkinson Hyperlegible, sans-serif"))
    return fig


# ---------------------------------------------------------------- page
st.markdown(CSS, unsafe_allow_html=True)
df, nxt, track, cat_err, results = get_data(CACHE_KEY)
# Validation and test periods, for the text (from the split in features.py)
VALID_FROM, TEST_FROM = pd.Timestamp(F.VALID_START), pd.Timestamp(F.TEST_START)
VALID_TO, TEST_TO = TEST_FROM - pd.DateOffset(months=1), df["date"].max()
nxt = nxt.assign(market_name=nxt["market"].map(clean_market))
target = nxt["date"].iloc[0]
latest = df["date"].max()
month_name = target.strftime("%B %Y")

st.markdown(
    f"""<div class="brand"><span class="brand-name">Pola</span>
    <span class="brand-local" lang="si">පොළ</span><span class="brand-local" lang="ta">சந்தை</span>
    <span class="brand-note">Food price forecasts for {nxt['market'].nunique()} Sri Lankan markets</span></div>""",
    unsafe_allow_html=True)

items = sorted(nxt["commodity"].unique())
head = st.empty()
c1, c2 = st.columns(2, gap="medium")
with c1:
    default_item = items.index("Rice (white)") if "Rice (white)" in items else 0
    item = st.selectbox("Food item", items, index=default_item, key="item")
item_rows = nxt[nxt["commodity"] == item]
markets = sorted(item_rows["market"].unique(), key=clean_market)
prev_market = st.session_state.get("market")
default_market = (markets.index(prev_market) if prev_market in markets
                  else markets.index("Colombo City") if "Colombo City" in markets else 0)
with c2:
    market = st.selectbox("Market", markets, index=default_market, format_func=clean_market, key="market")

# ---- the forecast month's weather: pre-filled with normal, changeable by the user
fc = get_forecaster(CACHE_KEY)
WHY_COLS = [c for c in nxt.columns if c.startswith("why_")]
base = item_rows[item_rows["market"] == market].drop(columns=WHY_COLS)
b = base.iloc[0]
month = target.strftime("%B")
limits = fc.input_limits(b)
defaults = {f"rain_{b['market_id']}": round(float(b["rain_normal_mm"])),
            f"temp_{b['market_id']}": round(float(b["temp_normal_c"]), 1)}
for key, value in defaults.items():
    st.session_state.setdefault(key, value)


def reset_conditions(values=defaults):
    for key, value in values.items():
        st.session_state[key] = value


st.markdown(f'<p class="cond-head"><b>{month} weather in {html.escape(clean_market(market))}.</b> Pre-filled with '
            f'the usual {month} weather there. Change it if you expect a wetter, drier, hotter or cooler month.</p>',
            unsafe_allow_html=True)
k2, k3, k4, _ = st.columns([4, 4, 2, 4], gap="medium", vertical_alignment="bottom")
lo, hi = limits["rain_mm"]
with k2:
    rain = st.number_input("Rainfall (mm)", min_value=float(round(lo)), max_value=float(round(hi)),
                           step=10.0, format="%.0f", key=f"rain_{b['market_id']}",
                           help=f"Usual {month} rainfall here: {b['rain_normal_mm']:.0f} mm. "
                                f"Limited to {lo:.0f}–{hi:.0f} mm, the range the model was trained on.")
lo, hi = limits["temp_mean_c"]
with k3:
    temp = st.number_input("Temperature (°C)", min_value=round(lo, 1), max_value=round(hi, 1), step=0.1,
                           format="%.1f", key=f"temp_{b['market_id']}",
                           help=f"Usual {month} average here: {b['temp_normal_c']:.1f} °C. "
                                f"Limited to {lo:.1f}–{hi:.1f} °C, the range the model was trained on.")
with k4:
    st.button("Use usual", on_click=reset_conditions, use_container_width=True,
              help="Go back to this market's usual weather for the month")
custom = any(abs(st.session_state[k] - v) > 1e-6 for k, v in defaults.items())

cond = fc.with_conditions(base, rain_mm=rain, temp_mean_c=temp)
cond = cond.join(fc.explain(cond).add_prefix("why_"))
row = cond.iloc[0].copy()
# Compare markets: other markets keep their usual weather; this one uses the values above
item_rows = item_rows.copy()
item_rows.loc[item_rows["market"] == market, "forecast_lkr"] = row["forecast_lkr"]

if st.session_state.get("last_pick") != (item, market, round(float(row["forecast_lkr"]), 2)):
    st.session_state["last_pick"] = (item, market, round(float(row["forecast_lkr"]), 2))
    st.session_state["anim"] = "b" if st.session_state.get("anim") == "a" else "a"
anim_class = f"v-{st.session_state['anim']}"
market_name = clean_market(market)
row["err"] = cat_err.get(row["category"], 11.0) / 100
head.markdown(f'<h1 class="ask">What will {html.escape(item_phrase(item))} cost in '
              f'{html.escape(market_name)} in {target.strftime("%B")}?</h1>', unsafe_allow_html=True)

# ---- forecast: tag + facts
forecast = float(row["forecast_lkr"])
unit = UNITS.get(row["unit"], row["unit"])
left, right = st.columns([5, 6], gap="large")
with left:
    st.markdown(
        f"""<div class="tag-wrap" role="img" aria-label="Forecast {rupees(forecast)} {unit}">
          <div class="tag {anim_class}">
            <div class="tag-for">{month_name} forecast</div>
            <div class="tag-item">{html.escape(item)}</div>
            <div class="tag-price" aria-hidden="true"><span class="tag-cur">Rs</span>{odometer(fmt_price(forecast))}</div>
            <div class="tag-unit">{unit} in {html.escape(market_name)}</div>
          </div></div>""",
        unsafe_allow_html=True)

with right:
    last = row["price_prev_month"]
    national = row["national_median_prev_month"]
    base = last if pd.notna(last) else national
    change = (forecast / base - 1) * 100
    if abs(change) < 1:
        change_html = '<span class="flat">About the same</span>'
    elif change > 0:
        change_html = f'<span class="up">▲ {change:.1f}% higher</span>'
    else:
        change_html = f'<span class="down">▼ {abs(change):.1f}% lower</span>'
    low, high = forecast * (1 - row["err"]), forecast * (1 + row["err"])
    last_html = (rupees(last) if pd.notna(last)
                 else '<span style="font-weight:400">Not recorded</span>')
    premium = ""
    if pd.notna(last) and pd.notna(national) and national > 0:
        gap = (last / national - 1) * 100
        if abs(gap) >= 2:
            premium = (f"<small>{abs(gap):.0f}% {'above' if gap > 0 else 'below'} the national median</small>")
        else:
            premium = "<small>Close to the national median</small>"
    missing = ("" if pd.notna(last) else
               "No price was recorded in this market last month, so the forecast starts from the national median. ")
    conditions = (f"It uses your {month} weather: {rain:.0f} mm of rain and {temp:.1f} °C."
                  if custom else
                  f"{month}'s weather isn't known yet, so it uses this market's usual {month} weather.")
    note = f"Based on WFP market prices up to {latest.strftime('%B %Y')}. {missing}{conditions}"
    facts = "".join([
        f'<div class="fact"><dt>{latest.strftime("%B")} price here</dt><dd>{last_html}{premium}</dd></div>',
        f'<div class="fact"><dt>{latest.strftime("%B")} national median</dt><dd>{rupees(national)}</dd></div>',
        f'<div class="fact"><dt>Expected change</dt><dd>{change_html}</dd></div>',
        f'<div class="fact"><dt>Likely range</dt><dd>{rupees(low)} to {rupees(high)}'
        f'<small>±{row["err"] * 100:.0f}%, the model\'s typical error for {html.escape(GROUP_NAMES.get(row["category"], row["category"]))}</small></dd></div>',
    ])
    st.markdown(f'<dl class="facts">{facts}</dl><p class="note">{note}</p>', unsafe_allow_html=True)

# ---- tabs
tab_why, tab_hist, tab_cmp, tab_about = st.tabs(
    ["Why this forecast?", "Price history", "Compare markets", "About the model"])

with tab_why:
    st.markdown(why_html(row, item, market_name, change, latest, target, anim_class), unsafe_allow_html=True)
    st.caption("Each reason's share is worked out with SHAP values from the model and scaled to add up to the "
               "expected change. Reasons overlap: for example, the time of year and the item act together.")

with tab_hist:
    st.plotly_chart(history_chart(df, track, row, item, market_name), use_container_width=True,
                    config={"displayModeBar": False})
    st.caption(f"Hollow circles show what the model forecast for each test month ({TEST_FROM:%B} to "
               f"{TEST_TO:%B %Y}), before the real price was known. The bar on the diamond is the likely range.")

with tab_cmp:
    cheapest = item_rows.sort_values("forecast_lkr").iloc[0]
    dearest = item_rows.sort_values("forecast_lkr").iloc[-1]
    st.markdown(
        f"<p class='note' style='margin-top:.2rem'>{html.escape(item)} in {month_name}: cheapest in "
        f"<b>{html.escape(clean_market(cheapest['market']))}</b> ({rupees(cheapest['forecast_lkr'])}), most expensive in "
        f"<b>{html.escape(clean_market(dearest['market']))}</b> ({rupees(dearest['forecast_lkr'])}). "
        f"{html.escape(market_name)} is highlighted.</p>", unsafe_allow_html=True)
    cl, cr = st.columns([7, 5], gap="large")
    with cl:
        st.plotly_chart(compare_chart(item_rows.assign(market_name=item_rows["market"].map(clean_market)), market),
                        use_container_width=True, config={"displayModeBar": False})
    with cr:
        st.plotly_chart(compare_map(item_rows.assign(market_name=item_rows["market"].map(clean_market)), market),
                        use_container_width=True, config={"displayModeBar": False, "scrollZoom": False})

with tab_about:
    test = results.get("test", {})
    def m(name, key):
        return test.get(name, {}).get(key, float("nan"))
    final = fc.final_key
    FINAL_TEXT = {
        "CatBoost": "CatBoost did better on those months, so the app uses CatBoost.",
        "LightGBM": "LightGBM did better on those months, so the app uses LightGBM.",
    }.get(final, "Averaging the two did better on those months, so the app shows their average.")
    cat_rows = "".join(f"<li>{html.escape(GROUP_NAMES.get(k, k).capitalize())}: ±{v:.1f}%</li>"
                       for k, v in sorted(cat_err.items(), key=lambda kv: kv[1]))
    st.markdown(f"""<div class="about">
<h3>How the forecast works</h3>
<p>For every item and market, the model starts from last month's price and predicts how much it will change.
It looks at recent price trends in that market and across the country, how far the market sits from the
national price, the time of year, and how the month's rainfall and temperature differ from normal.</p>
<p>You enter rainfall and temperature as ordinary numbers. The model sees them as the difference from this
market's 2004–2022 average for the month. Tree models can't extrapolate beyond the values they were trained on,
so the input boxes only accept values inside that range.</p>
<p>The exchange rate isn't used. It is one value for the whole country each month, and with about two years of
data the model could not learn a reliable effect from it.</p>
<p>The "Why this forecast?" tab splits each forecast into these reasons using SHAP values, a standard way
to show how much each input moved a tree model's prediction.</p>
<p>Two gradient-boosting models, CatBoost and LightGBM, were trained on data up to
{VALID_FROM - pd.DateOffset(months=1):%B %Y} and tuned on {VALID_FROM:%B} to {VALID_TO:%B %Y}. {html.escape(FINAL_TEXT)} It was then tested on {TEST_FROM:%B} to {TEST_TO:%B %Y},
months it had never seen.</p>
<h3>How accurate it is</h3>
<p>On the test months the forecast was off by {m(final, 'MAPE_%'):.1f}% on average
(Rs {m(final, 'MAE_LKR'):.0f}). Simply repeating last month's price was off by {m('Naive (last month)', 'MAPE_%'):.1f}%,
and a linear regression model by {m('Linear Regression', 'MAPE_%'):.1f}%. Typical error by item group:</p>
<ul>{cat_rows}</ul>
<h3>What it can't know</h3>
<ul>
<li>Sudden shocks such as floods, import bans or tax changes.</li>
<li>Next month's actual weather: it uses each market's usual weather for that month.</li>
<li>Prices further ahead than one month.</li>
</ul>
<h3>Data</h3>
<p>Retail prices from the World Food Programme on the Humanitarian Data Exchange (CC BY-IGO), compiled from
the Department of Census and Statistics, HARTI and FAO. Weather from Open-Meteo.com (CC BY 4.0).
Code, dataset and full results are on <a href="{REPO_URL}">GitHub</a>.</p>
</div>""", unsafe_allow_html=True)

st.markdown(
    f"""<div class="foot">Prices: World Food Programme via HDX (CC BY-IGO). Weather: Open-Meteo.com (CC BY 4.0).
    Forecasts are estimates, not quotes. <a href="{REPO_URL}">Source code and data</a></div>""",
    unsafe_allow_html=True)
