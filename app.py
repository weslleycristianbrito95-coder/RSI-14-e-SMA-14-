"""
Painel unificado: Viés Macro 15M (RSI vs SMA, RSS, VWAP, EMA, Z-Score) + GEX (Call Wall / Put Wall)
Pronto para deploy via GitHub (Streamlit Community Cloud): arquivo principal = app.py
"""

from dataclasses import dataclass
from datetime import datetime, time
import time as _time
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pytz
import streamlit as st
import yfinance as yf
from scipy.stats import norm

st.set_page_config(
    page_title="Viés Macro 15M + GEX",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    [data-testid="stMetricValue"] { font-size: 1.35rem !important; }
    [data-testid="stMetricLabel"] { font-size: 0.82rem !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================================
# PARTE 1 — VIÉS MACRO 15M
# ============================================================================

TICKER_GROUPS: Dict[str, list] = {
    "Índices & ETFs": [
        "^GSPC", "^DJI", "^RUT", "^NDX",
        "SPY", "QQQ", "SMH", "IGV", "XLK", "XLC", "XLY",
        "HYG", "IEF", "SHY",
    ],
    "Bancos & Financeiro": ["KBE", "KRE", "KBWB", "XLF"],
    "Ações": ["AAPL", "NVDA", "MSFT", "AMZN", "MU", "AMD", "TSLA"],
    "Forex": [
        "EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X", "NZDUSD=X",
        "AUDJPY=X", "NZDJPY=X", "USDCHF=X", "MXNUSD=X",
    ],
    "Cripto": ["BTC-USD", "ETH-USD", "SOL-USD", "ICP-USD", "RENDER-USD", "FET-USD", "NEAR-USD"],
    "Volatilidade & Macro": ["^VIX", "DX-Y.NYB"],
}
TICKERS = [t for group in TICKER_GROUPS.values() for t in group]
GROUP_OF = {t: g for g, ts in TICKER_GROUPS.items() for t in ts}

# Ativos com volume centralizado/confiável para VWAP intraday (exclui Forex, índices e vol)
VWAP_ELIGIBLE_TICKERS = {
    "SPY", "QQQ", "SMH", "IGV", "XLK", "XLC", "XLY", "XLF", "KBE", "KRE", "KBWB",
    "HYG", "IEF", "SHY",
    "AAPL", "NVDA", "MSFT", "AMZN", "MU", "AMD", "TSLA",
}

# Ativos lidos de forma invertida (queda do ativo = viés de alta para risco)
INVERTED_TICKERS = {"^VIX", "DX-Y.NYB", "IEF", "SHY"}
LABELS = {
    "^GSPC": "US500",
    "^DJI": "US30",
    "^RUT": "US2000",
    "^NDX": "USTECH100",
    "^VIX": "VIX (inv)",
    "DX-Y.NYB": "DXY (inv)",
    "IEF": "IEF (inv)",
    "SHY": "SHY (inv)",
}

# Pesos padrão w_i para o Risk Sentiment Score (RSS_t); demais ativos recebem 1.0
DEFAULT_RSS_WEIGHTS: Dict[str, float] = {
    "^GSPC": 1.50,
    "^NDX": 1.50,
    "^VIX": 1.50,
    "DX-Y.NYB": 1.25,
    "SPY": 1.25,
    "QQQ": 1.25,
    "HYG": 1.25,
    "XLF": 1.25,
}

RSI_PERIOD = 14
RSI_MA_PERIOD = 20
EMA_30M_PERIOD = 8
Z_WINDOW = 20
RTH_OPEN_ET = time(9, 30)
RTH_CLOSE_ET = time(16, 0)

TIMEZONE_BRT = pytz.timezone("America/Sao_Paulo")
TIMEZONE_NY = pytz.timezone("America/New_York")

UP, DOWN, AMBER = "#10b981", "#ef4444", "#f59e0b"


def label(ticker: str) -> str:
    return LABELS.get(ticker, ticker.replace("=X", ""))


def stretch(fn, *args, **kwargs):
    """Compatível com versões novas (width='stretch') e antigas (use_container_width)."""
    try:
        return fn(*args, width="stretch", **kwargs)
    except TypeError:
        return fn(*args, use_container_width=True, **kwargs)


def _style_map(styler, func, subset):
    """Compatível com pandas >= 2.1 (Styler.map) e antigos (Styler.applymap)."""
    fn = getattr(styler, "map", None) or styler.applymap
    return fn(func, subset=subset)


# ----------------------------------------------------------------------------
# Cálculos
# ----------------------------------------------------------------------------
def calculate_rsi_wilder(series: pd.Series, period: int = 14) -> pd.Series:
    """RSI de Wilder. Mantém NaN no aquecimento; RSI=100 se não há perdas; 50 se não há movimento."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    with np.errstate(divide="ignore", invalid="ignore"):
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))

    flat = (avg_gain == 0) & (avg_loss == 0)
    return rsi.where(~flat, 50.0)


def zscore_last(series: pd.Series, window: int = Z_WINDOW) -> float:
    """Z-score da última observação contra as `window` observações ANTERIORES (sem incluí-la)."""
    s = series.replace([np.inf, -np.inf], np.nan).dropna()
    if len(s) < window + 1:
        return np.nan
    base = s.iloc[-(window + 1):-1]
    sd = base.std(ddof=1)
    if not np.isfinite(sd) or sd <= 0:
        return np.nan
    return float((s.iloc[-1] - base.mean()) / sd)


def log_range_return(high: pd.Series, low: pd.Series) -> pd.Series:
    """Retorno logarítmico da amplitude: log(rng_t / rng_{t-1}), rng = High - Low."""
    rng = (high - low).where(lambda s: s > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(rng / rng.shift(1))


def _rss_regime(rss: float) -> Tuple[str, str]:
    """Classifica o RSS em regime/cor (mesmos limiares para a versão ponderada e a sem ponderação)."""
    if not np.isfinite(rss):
        return "SEM DADOS", "#888888"
    if rss > 1.0:
        return "RISK-ON FORTE", UP
    if rss >= 0.5:
        return "RISK-ON MODERADO", UP
    if rss > -0.5:
        return "NEUTRO / MISTO", AMBER
    if rss >= -1.0:
        return "RISK-OFF MODERADO", DOWN
    return "RISK-OFF FORTE", DOWN


def calculate_risk_sentiment_score(
    contributions: List[Tuple[str, float, float, float]],
) -> Tuple[float, str, str, pd.DataFrame]:
    """Calcula RSS_t = sum(w_i * (s_i * Z_i)) / sum(w_i).
    Cada tupla em `contributions` é (ativo_label, z_raw, s_i, w_i).
    """
    valid = [
        (asset, float(z_raw), float(s_i), float(w_i))
        for asset, z_raw, s_i, w_i in contributions
        if np.isfinite(z_raw) and np.isfinite(s_i) and np.isfinite(w_i) and w_i > 0
    ]
    if not valid:
        return np.nan, "SEM DADOS", "#888888", pd.DataFrame()

    weights = np.array([item[3] for item in valid], dtype=float)
    signs = np.array([item[2] for item in valid], dtype=float)
    z_raw_arr = np.array([item[1] for item in valid], dtype=float)
    z_dir_arr = signs * z_raw_arr
    total_w = float(weights.sum())
    rss = float((weights * z_dir_arr).sum() / total_w)

    regime, color = _rss_regime(rss)
    n_valid = len(valid)

    detail_df = pd.DataFrame([
        {
            "Ativo": item[0],
            "s_i": int(item[2]),
            "w_i": item[3],
            "Z_raw": item[1],
            "s_i * Z_i": item[2] * item[1],
            "Contrib. Pond.": (item[3] * item[2] * item[1]) / total_w,
            "Contrib. s/ Pond.": (item[2] * item[1]) / n_valid,
        }
        for item in valid
    ]).sort_values("Contrib. Pond.", ascending=False)

    return rss, regime, color, detail_df


def calculate_unweighted_rss(detail_df: pd.DataFrame) -> Tuple[float, str, str]:
    """RSS sem ponderação: média simples de s_i * Z_i sobre os mesmos ativos do RSS ponderado."""
    if detail_df.empty:
        return np.nan, "SEM DADOS", "#888888"
    rss_eq = float(detail_df["s_i * Z_i"].mean())
    regime, color = _rss_regime(rss_eq)
    return rss_eq, regime, color


def build_rss_contribution_figure(
    detail_df: pd.DataFrame, value_col: str = "Contrib. Pond."
) -> go.Figure:
    """Gráfico horizontal com TODOS os ativos do RSS_t, ordenados por contribuição."""
    ordered = detail_df.sort_values(value_col, ascending=True)
    n_assets = len(ordered)
    axis_title = (
        "Contribuição Ponderada para RSS_t"
        if value_col == "Contrib. Pond."
        else "Contribuição sem Ponderação para RSS_t"
    )

    colors = [UP if v >= 0 else DOWN for v in ordered[value_col]]
    fig = go.Figure(
        go.Bar(
            x=ordered[value_col],
            y=ordered["Ativo"],
            orientation="h",
            marker=dict(color=colors),
            text=[
                f"{c:+.4f}  ·  Z {z:+.2f}"
                for c, z in zip(ordered[value_col], ordered["s_i * Z_i"])
            ],
            textposition="outside",
            cliponaxis=False,
            customdata=np.column_stack([
                ordered["s_i * Z_i"], ordered["Z_raw"], ordered["w_i"],
            ]),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Contribuição RSS: %{x:+.4f}<br>"
                "Z direcional (s_i·Z): %{customdata[0]:+.2f}<br>"
                "Z bruto: %{customdata[1]:+.2f}<br>"
                "Peso w_i: %{customdata[2]:.2f}<extra></extra>"
            ),
        )
    )
    fig.add_vline(x=0, line_width=1, line_dash="dash", line_color="rgba(255,255,255,0.25)")
    fig.update_layout(
        height=max(320, 22 * n_assets + 70),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.02)",
        margin=dict(l=10, r=120, t=24, b=10),
        xaxis=dict(title=axis_title, gridcolor="rgba(255,255,255,0.06)"),
        yaxis=dict(
            title="",
            type="category",
            categoryorder="array",
            categoryarray=list(ordered["Ativo"]),
            tickmode="array",
            tickvals=list(ordered["Ativo"]),
            ticktext=list(ordered["Ativo"]),
            tickfont=dict(size=10),
        ),
        font=dict(size=11),
    )
    return fig


def _is_ny_rth_open(now_ny: pd.Timestamp) -> bool:
    if now_ny.weekday() >= 5:
        return False
    return RTH_OPEN_ET <= now_ny.time() < RTH_CLOSE_ET


def calculate_rth_anchored_vwap(
    ticker: str,
    df_1m: pd.DataFrame,
    now_ny: pd.Timestamp,
    closed_only: bool,
    is_inverted: bool,
) -> Tuple[float, object]:
    """VWAP ancorada no candle de 1 minuto de abertura da sessão RTH (09:30 ET),
    apenas para ativos com volume confiável."""
    if ticker not in VWAP_ELIGIBLE_TICKERS:
        return np.nan, np.nan

    required_cols = {"High", "Low", "Close", "Volume"}
    if df_1m.empty or not required_cols.issubset(df_1m.columns):
        return np.nan, np.nan

    d = df_1m.dropna(subset=["High", "Low", "Close", "Volume"]).copy()
    if d.empty:
        return np.nan, np.nan

    if d.index.tz is None:
        d.index = d.index.tz_localize("UTC").tz_convert(TIMEZONE_NY)
    else:
        d.index = d.index.tz_convert(TIMEZONE_NY)

    if closed_only and _is_ny_rth_open(now_ny):
        d = d[d.index < now_ny.floor("min")]

    if d.empty:
        return np.nan, np.nan

    rth_all = d[(d.index.time >= RTH_OPEN_ET) & (d.index.time < RTH_CLOSE_ET)]
    if rth_all.empty:
        return np.nan, np.nan

    latest_session_date = rth_all.index[-1].date()
    session_df = rth_all[rth_all.index.date == latest_session_date].copy()
    session_df = session_df[session_df["Volume"] > 0]
    if session_df.empty:
        return np.nan, np.nan

    vol = session_df["Volume"].astype(float)
    cum_vol = vol.sum()
    if not np.isfinite(cum_vol) or cum_vol <= 0:
        return np.nan, np.nan

    tp = (
        session_df["High"].astype(float)
        + session_df["Low"].astype(float)
        + session_df["Close"].astype(float)
    ) / 3.0

    vwap_val = float((tp * vol).sum() / cum_vol)
    last_close = float(session_df["Close"].iloc[-1])

    if not np.isfinite(vwap_val) or not np.isfinite(last_close):
        return np.nan, np.nan

    raw_above = bool(last_close > vwap_val)
    above_vwap = (not raw_above) if is_inverted else raw_above
    return vwap_val, above_vwap


def _extract_ticker_df(raw_data: pd.DataFrame, ticker: str, total_tickers: int) -> pd.DataFrame:
    if raw_data is None or raw_data.empty:
        return pd.DataFrame()
    if total_tickers == 1 and not isinstance(raw_data.columns, pd.MultiIndex):
        return raw_data.copy()
    if isinstance(raw_data.columns, pd.MultiIndex):
        if ticker in raw_data.columns.get_level_values(0):
            out = raw_data[ticker].copy()
            return out.droplevel(0, axis=1) if isinstance(out.columns, pd.MultiIndex) else out
        if ticker in raw_data.columns.get_level_values(-1):
            out = raw_data.xs(ticker, axis=1, level=-1).copy()
            return out.droplevel(-1, axis=1) if isinstance(out.columns, pd.MultiIndex) else out
    return pd.DataFrame()


def _normalize_tz(df: pd.DataFrame, tz=TIMEZONE_BRT) -> pd.DataFrame:
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(tz)
    else:
        df.index = df.index.tz_convert(tz)
    return df


@st.cache_data(ttl=25, show_spinner=False)
def fetch_and_process_data(
    tickers: Tuple[str, ...],
    rsi_len: int,
    ma_len: int,
    include_extended: bool,
    closed_only: bool,
) -> Dict[str, pd.DataFrame]:
    vwap_tickers = [t for t in tickers if t in VWAP_ELIGIBLE_TICKERS]
    try:
        raw_daily = yf.download(
            tickers=list(tickers), period="60d", interval="1d",
            group_by="ticker", threads=True, progress=False, auto_adjust=False,
        )
        raw_intraday_15m = yf.download(
            tickers=list(tickers), period="10d", interval="15m",
            group_by="ticker", prepost=include_extended, threads=True, progress=False, auto_adjust=False,
        )
        raw_intraday_30m = yf.download(
            tickers=list(tickers), period="10d", interval="30m",
            group_by="ticker", prepost=include_extended, threads=True, progress=False, auto_adjust=False,
        )
        raw_intraday_1m = (
            yf.download(
                tickers=vwap_tickers, period="2d", interval="1m",
                group_by="ticker", prepost=False, threads=True, progress=False, auto_adjust=False,
            )
            if vwap_tickers
            else pd.DataFrame()
        )
    except Exception as exc:
        raise RuntimeError("Falha ao baixar dados do Yahoo Finance") from exc

    processed: Dict[str, pd.DataFrame] = {}
    now_brt = pd.Timestamp.now(tz=TIMEZONE_BRT)
    now_ny = pd.Timestamp.now(tz=TIMEZONE_NY)

    for ticker in tickers:
        try:
            is_inverted = ticker in INVERTED_TICKERS
            sign = -1.0 if is_inverted else 1.0

            daily_change_pct = np.nan
            z_raw, z_ret, z_amp = np.nan, np.nan, np.nan
            df_d = _extract_ticker_df(raw_daily, ticker, len(tickers))
            if not df_d.empty and "Close" in df_d.columns:
                df_d = df_d.dropna(subset=["Close"]).copy()
                pct_live = df_d["Close"].pct_change() * 100.0
                if len(pct_live.dropna()) >= 1:
                    daily_change_pct = float(pct_live.dropna().iloc[-1])

                df_z = df_d
                if closed_only:
                    idx = df_d.index
                    if idx.tz is not None:
                        idx = idx.tz_convert(TIMEZONE_NY)
                    session_dates = idx.tz_localize(None).normalize()
                    today_ny = now_ny.tz_localize(None).normalize()
                    df_z = df_d[session_dates < today_ny]

                pct_z = df_z["Close"].pct_change() * 100.0
                z_raw = zscore_last(pct_z)
                z_ret = zscore_last(pct_z * sign)
                if {"High", "Low"}.issubset(df_z.columns):
                    z_amp = zscore_last(log_range_return(df_z["High"], df_z["Low"]), Z_WINDOW)

            above_ema8_30m = np.nan
            df_30m = _extract_ticker_df(raw_intraday_30m, ticker, len(tickers))
            if not df_30m.empty and "Close" in df_30m.columns:
                df_30m = df_30m.dropna(subset=["Close"]).copy()
                if not df_30m.empty:
                    df_30m = _normalize_tz(df_30m, TIMEZONE_BRT)
                    if closed_only:
                        df_30m = df_30m[df_30m.index < now_brt.floor("30min")]
                    if len(df_30m) >= EMA_30M_PERIOD:
                        ema8_30m = (
                            df_30m["Close"]
                            .ewm(span=EMA_30M_PERIOD, adjust=False, min_periods=EMA_30M_PERIOD)
                            .mean()
                            .iloc[-1]
                        )
                        last_close_30m = df_30m["Close"].iloc[-1]
                        if pd.notna(ema8_30m) and pd.notna(last_close_30m):
                            raw_above = bool(last_close_30m > ema8_30m)
                            above_ema8_30m = (not raw_above) if is_inverted else raw_above

            df_1m = _extract_ticker_df(raw_intraday_1m, ticker, len(vwap_tickers))
            vwap_rth, above_vwap_rth = calculate_rth_anchored_vwap(
                ticker, df_1m, now_ny=now_ny, closed_only=closed_only, is_inverted=is_inverted
            )

            df = _extract_ticker_df(raw_intraday_15m, ticker, len(tickers))
            if df.empty or "Close" not in df.columns:
                continue
            df = df.dropna(subset=["Close"]).copy()
            if df.empty:
                continue

            df = _normalize_tz(df, TIMEZONE_BRT)

            if closed_only:
                df = df[df.index < now_brt.floor("15min")]

            rsi = calculate_rsi_wilder(df["Close"], period=rsi_len)
            if sign < 0:
                rsi = 100.0 - rsi

            df["RSI"] = rsi
            df["RSI_MA"] = rsi.rolling(window=ma_len).mean()
            df = df.dropna(subset=["RSI", "RSI_MA"])
            if len(df) < 2:
                continue

            df["Spread"] = df["RSI"] - df["RSI_MA"]
            df["Acima_Media"] = df["RSI"] > df["RSI_MA"]
            df["Daily_Change_Pct"] = daily_change_pct
            df["Above_EMA8_30m"] = above_ema8_30m
            df["VWAP_RTH"] = vwap_rth
            df["Above_VWAP_RTH"] = above_vwap_rth
            df["Z_Raw_20d"] = z_raw
            df["Z_Score_20d"] = z_ret
            df["Z_Score_Amp_20d"] = z_amp
            processed[ticker] = df
        except Exception:
            continue

    if not processed:
        raise RuntimeError("Yahoo Finance retornou dados vazios")
    return processed


# ----------------------------------------------------------------------------
# Painel de resumo (termômetro + RSS + cards de amplitude)
# ----------------------------------------------------------------------------
SUMMARY_CSS = """
<style>
.vm-hero{border:1px solid rgba(255,255,255,.10);border-radius:14px;padding:16px 20px;
  background:linear-gradient(135deg,rgba(255,255,255,.04),rgba(255,255,255,.01));margin-bottom:12px}
.vm-hero-top{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px}
.vm-kicker{font-size:.72rem;letter-spacing:.08em;text-transform:uppercase;opacity:.6}
.vm-verdict{font-size:1.7rem;font-weight:800;line-height:1.1}
.vm-score{font-size:2.2rem;font-weight:800;line-height:1}
.vm-score small{font-size:.9rem;font-weight:500;opacity:.6}
.vm-gauge{position:relative;height:12px;border-radius:8px;margin:14px 0 4px;
  background:linear-gradient(90deg,#ef4444 0%,#f59e0b 50%,#10b981 100%)}
.vm-marker{position:absolute;top:-5px;width:4px;height:22px;background:#fff;border-radius:2px;
  box-shadow:0 0 0 2px rgba(0,0,0,.45);transform:translateX(-50%)}
.vm-scale{display:flex;justify-content:space-between;font-size:.68rem;opacity:.5}
.vm-card{border:1px solid rgba(255,255,255,.10);border-radius:12px;padding:12px 14px;
  background:rgba(255,255,255,.025);height:100%}
.vm-card-title{font-size:.78rem;font-weight:600;opacity:.85}
.vm-card-sub{font-size:.66rem;opacity:.5;margin-bottom:6px}
.vm-pct{font-size:1.9rem;font-weight:800;line-height:1.1}
.vm-count{font-size:.75rem;opacity:.7;margin-left:6px;font-weight:500}
.vm-bar{display:flex;height:8px;border-radius:6px;overflow:hidden;margin:8px 0 4px;background:rgba(255,255,255,.08)}
.vm-legend{display:flex;justify-content:space-between;font-size:.68rem;opacity:.75}
</style>
"""


def _tone(pct: float) -> str:
    if pct is None or not np.isfinite(pct):
        return "#888888"
    if pct >= 60:
        return UP
    if pct <= 40:
        return DOWN
    return AMBER


def _verdict(score: float):
    if score >= 70:
        return "RISK-ON FORTE", UP
    if score >= 55:
        return "RISK-ON", UP
    if score > 45:
        return "NEUTRO / DIVIDIDO", AMBER
    if score > 30:
        return "RISK-OFF", DOWN
    return "RISK-OFF FORTE", DOWN


def _breadth_card(title: str, subtitle: str, up: int, down: int, up_lbl="Acima", down_lbl="Abaixo") -> str:
    total = up + down
    if total == 0:
        return (
            f'<div class="vm-card"><div class="vm-card-title">{title}</div>'
            f'<div class="vm-card-sub">{subtitle}</div><div class="vm-pct">–</div></div>'
        )
    pct = up / total * 100.0
    color = _tone(pct)
    return (
        f'<div class="vm-card"><div class="vm-card-title">{title}</div>'
        f'<div class="vm-card-sub">{subtitle}</div>'
        f'<div><span class="vm-pct" style="color:{color}">{pct:.0f}%</span>'
        f'<span class="vm-count">{up} de {total}</span></div>'
        f'<div class="vm-bar"><div style="width:{pct:.1f}%;background:{UP}"></div>'
        f'<div style="width:{100 - pct:.1f}%;background:{DOWN}"></div></div>'
        f'<div class="vm-legend"><span style="color:{UP}">▲ {up_lbl} {up}</span>'
        f'<span style="color:{DOWN}">▼ {down_lbl} {down}</span></div></div>'
    )


def render_summary_panel(
    acima_15m: int, total_15m: int,
    ema30_up: int, ema30_down: int,
    vwap_up: int, vwap_down: int,
    z_pos: int, z_neg: int,
    rss_value: float, rss_regime: str, rss_color: str,
    rss_eq_value: float, rss_eq_regime: str, rss_eq_color: str,
) -> None:
    st.markdown(SUMMARY_CSS, unsafe_allow_html=True)

    pcts = []
    if total_15m:
        pcts.append(acima_15m / total_15m * 100.0)
    if ema30_up + ema30_down:
        pcts.append(ema30_up / (ema30_up + ema30_down) * 100.0)
    if vwap_up + vwap_down:
        pcts.append(vwap_up / (vwap_up + vwap_down) * 100.0)
    if z_pos + z_neg:
        pcts.append(z_pos / (z_pos + z_neg) * 100.0)

    score = float(np.mean(pcts)) if pcts else 50.0
    verdict, vcolor = _verdict(score)
    now = datetime.now(TIMEZONE_BRT).strftime("%H:%M:%S")
    rss_txt = f"{rss_value:+.2f}" if np.isfinite(rss_value) else "–"
    rss_eq_txt = f"{rss_eq_value:+.2f}" if np.isfinite(rss_eq_value) else "–"

    hero = (
        '<div class="vm-hero"><div class="vm-hero-top">'
        '<div><div class="vm-kicker">Viés agregado do mercado</div>'
        f'<div class="vm-verdict" style="color:{vcolor}">{verdict}</div></div>'
        f'<div style="text-align:center"><div class="vm-kicker">RSS ponderado</div>'
        f'<div class="vm-score" style="color:{rss_color}">{rss_txt}'
        f'<small style="display:block;font-size:.72rem;letter-spacing:.05em">{rss_regime}</small></div></div>'
        f'<div style="text-align:center"><div class="vm-kicker">RSS sem ponderação</div>'
        f'<div class="vm-score" style="color:{rss_eq_color}">{rss_eq_txt}'
        f'<small style="display:block;font-size:.72rem;letter-spacing:.05em">{rss_eq_regime}</small></div></div>'
        f'<div style="text-align:right"><div class="vm-kicker">Placar · atualizado {now} BRT</div>'
        f'<div class="vm-score" style="color:{vcolor}">{score:.0f}<small> / 100</small></div></div></div>'
        f'<div class="vm-gauge"><div class="vm-marker" style="left:{score:.1f}%"></div></div>'
        '<div class="vm-scale"><span>Risk-off</span><span>Neutro</span><span>Risk-on</span></div></div>'
    )
    st.markdown(hero, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(
        _breadth_card("RSI vs Média · 15m", "RSI acima da sua média", acima_15m, total_15m - acima_15m),
        unsafe_allow_html=True,
    )
    c2.markdown(
        _breadth_card("Preço vs EMA 8 · 30m", "Fechamento acima da EMA", ema30_up, ema30_down),
        unsafe_allow_html=True,
    )
    c3.markdown(
        _breadth_card("Preço vs VWAP RTH · 1m", "Ancorada 09:30 ET (ETFs/ações)", vwap_up, vwap_down),
        unsafe_allow_html=True,
    )
    c4.markdown(
        _breadth_card("Z-Score retorno · 20d", "Ativos com z > 0 vs z < 0", z_pos, z_neg, "Positivos", "Negativos"),
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------------
# Gráficos (RSI)
# ----------------------------------------------------------------------------
def fmt_price(ticker: str, price: float) -> str:
    if pd.isna(price):
        return "-"
    if ticker.endswith("=X") or ticker == "DX-Y.NYB":
        return f"{price:.{3 if 'JPY' in ticker else 4}f}"
    if ticker.startswith("^"):
        return f"{price:,.2f}"
    return f"${price:.4f}" if price < 1 else f"${price:,.2f}"


def chart_title(ticker: str, df: pd.DataFrame) -> str:
    last = df.iloc[-1]
    above = bool(last["Acima_Media"])
    color = UP if above else DOWN
    status = "▲ ACIMA" if above else "▼ ABAIXO"
    z_amp = last["Z_Score_Amp_20d"]
    z_txt = f"{z_amp:+.1f}" if pd.notna(z_amp) else "–"
    return (
        f"<b>{label(ticker)}</b>  <span style=\"color:{color}\">{status}</span>"
        f" · RSI {last['RSI']:.0f} · ZAmp {z_txt}"
    )


def tick_config(x_labels: np.ndarray, n_ticks: int = 5):
    idx = np.unique(np.linspace(0, len(x_labels) - 1, n_ticks).round().astype(int))
    vals, texts, prev_day = [], [], None
    for i in idx:
        day, hm = x_labels[i].split(" ")
        texts.append(f"{day}<br>{hm}" if day != prev_day else hm)
        vals.append(x_labels[i])
        prev_day = day
    return vals, texts


def build_group_figure(tickers, data_map, candles: int, ncols: int) -> go.Figure:
    n = len(tickers)
    nrows = int(np.ceil(n / ncols))
    v_spacing = 0.12 if nrows == 1 else min(0.08, 0.7 / (nrows - 1))
    fig = make_subplots(
        rows=nrows, cols=ncols,
        subplot_titles=[chart_title(t, data_map[t]) for t in tickers],
        vertical_spacing=v_spacing, horizontal_spacing=0.05,
    )

    for idx, ticker in enumerate(tickers):
        row, col = idx // ncols + 1, idx % ncols + 1
        d = data_map[ticker].tail(candles)
        x = np.array(d.index.strftime("%d/%m %H:%M"))
        rsi, ma = d["RSI"].to_numpy(), d["RSI_MA"].to_numpy()
        above = rsi > ma
        color = UP if above[-1] else DOWN

        fig.add_hrect(y0=70, y1=100, fillcolor="rgba(239,68,68,0.07)", line_width=0, layer="below", row=row, col=col)
        fig.add_hrect(y0=0, y1=30, fillcolor="rgba(16,185,129,0.07)", line_width=0, layer="below", row=row, col=col)
        for lvl, dash in ((70, "dash"), (30, "dash"), (50, "dot")):
            fig.add_hline(y=lvl, line_dash=dash, line_width=1, line_color="rgba(255,255,255,0.18)", row=row, col=col)

        fig.add_trace(go.Scatter(
            x=x, y=ma, mode="lines", name="SMA",
            line=dict(color=AMBER, width=1.4, dash="dot"),
            hovertemplate="SMA %{y:.1f}<extra></extra>"), row=row, col=col)
        fig.add_trace(go.Scatter(
            x=x, y=np.where(above, rsi, ma), mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor="rgba(16,185,129,0.28)", hoverinfo="skip"), row=row, col=col)
        fig.add_trace(go.Scatter(
            x=x, y=ma, mode="lines", line=dict(width=0), hoverinfo="skip"), row=row, col=col)
        fig.add_trace(go.Scatter(
            x=x, y=np.where(above, ma, rsi), mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor="rgba(239,68,68,0.28)", hoverinfo="skip"), row=row, col=col)

        for state, seg_color in ((True, UP), (False, DOWN)):
            seg = above[1:] == state
            k = int(seg.sum())
            if k == 0:
                continue
            xs = np.empty(3 * k, dtype=object)
            ys = np.full(3 * k, np.nan)
            xs[0::3], xs[1::3], xs[2::3] = x[:-1][seg], x[1:][seg], x[1:][seg]
            ys[0::3], ys[1::3] = rsi[:-1][seg], rsi[1:][seg]
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines", connectgaps=False,
                line=dict(color=seg_color, width=2), hoverinfo="skip"), row=row, col=col)

        fig.add_trace(go.Scatter(
            x=x, y=rsi, mode="markers", name="RSI",
            marker=dict(size=1, opacity=0),
            hovertemplate="RSI %{y:.1f}<extra></extra>"), row=row, col=col)

        fig.add_trace(go.Scatter(
            x=[x[-1]], y=[rsi[-1]], mode="markers", hoverinfo="skip",
            marker=dict(size=8, color=color, line=dict(color="#fff", width=1.2))), row=row, col=col)

        vals, texts = tick_config(x)
        fig.update_xaxes(
            type="category", categoryorder="array", categoryarray=list(x),
            tickmode="array", tickvals=vals, ticktext=texts,
            tickfont=dict(size=10), showgrid=False, row=row, col=col)
        fig.update_yaxes(
            range=[0, 100], tickvals=[30, 50, 70], tickfont=dict(size=10),
            gridcolor="rgba(255,255,255,0.05)", zeroline=False, row=row, col=col)

    fig.update_layout(
        height=275 * nrows,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.02)",
        margin=dict(l=10, r=10, t=45, b=10),
        hovermode="x unified",
        showlegend=False,
        font=dict(size=11),
    )
    fig.update_annotations(font_size=12)
    return fig


# ----------------------------------------------------------------------------
# Dashboard Macro
# ----------------------------------------------------------------------------
def render_dashboard(
    rsi_len: int,
    ma_len: int,
    include_extended: bool,
    closed_only: bool,
    candles_chart: int,
    ncols: int,
    rss_weights: Dict[str, float],
) -> None:
    try:
        with st.spinner("Atualizando cotações..."):
            data_map = fetch_and_process_data(
                tuple(TICKERS), int(rsi_len), int(ma_len), include_extended, closed_only
            )
    except RuntimeError:
        st.error("Não foi possível obter dados do Yahoo Finance no momento. Tente novamente em instantes.")
        return

    rows = []
    rss_inputs = []
    acima_count = 0
    ema30m_above_count = 0
    ema30m_below_count = 0
    vwap_above_count = 0
    vwap_below_count = 0
    z_pos, z_neg = 0, 0
    rsi_col, ma_col = f"RSI ({rsi_len})", f"Média RSI ({ma_len})"

    for ticker in TICKERS:
        df = data_map.get(ticker)
        if df is None:
            continue
        last, prev = df.iloc[-1], df.iloc[-2]
        is_above, was_above = bool(last["Acima_Media"]), bool(prev["Acima_Media"])
        acima_count += is_above

        above_30m = last["Above_EMA8_30m"]
        if pd.notna(above_30m):
            if bool(above_30m):
                ema30m_above_count += 1
                ema30m_status = "ACIMA"
            else:
                ema30m_below_count += 1
                ema30m_status = "ABAIXO"
        else:
            ema30m_status = "-"

        vwap_val = float(last["VWAP_RTH"]) if pd.notna(last["VWAP_RTH"]) else np.nan
        above_vwap = last["Above_VWAP_RTH"]
        if pd.notna(above_vwap):
            if bool(above_vwap):
                vwap_above_count += 1
                vwap_status = "ACIMA"
            else:
                vwap_below_count += 1
                vwap_status = "ABAIXO"
        else:
            vwap_status = "-"

        daily_chg = float(last["Daily_Change_Pct"]) if pd.notna(last["Daily_Change_Pct"]) else np.nan

        z_val = float(last["Z_Score_20d"]) if pd.notna(last["Z_Score_20d"]) else np.nan
        z_raw_val = float(last["Z_Raw_20d"]) if pd.notna(last["Z_Raw_20d"]) else np.nan
        if pd.notna(z_val):
            z_pos += z_val > 0
            z_neg += z_val < 0
        if pd.notna(z_raw_val):
            s_i = -1.0 if ticker in INVERTED_TICKERS else 1.0
            w_i = float(rss_weights.get(ticker, 1.0))
            rss_inputs.append((label(ticker), z_raw_val, s_i, w_i))
        z_amp = float(last["Z_Score_Amp_20d"]) if pd.notna(last["Z_Score_Amp_20d"]) else np.nan

        if is_above and not was_above:
            evento = "CRUZOU PARA CIMA"
        elif not is_above and was_above:
            evento = "CRUZOU PARA BAIXO"
        else:
            evento = "Mantendo tendência"

        rows.append({
            "Grupo": GROUP_OF[ticker],
            "Ativo": label(ticker),
            "Último Candle (BRT)": df.index[-1].strftime("%d/%m %H:%M"),
            "Preço": fmt_price(ticker, float(last["Close"])),
            "VWAP RTH (1m)": fmt_price(ticker, vwap_val),
            "Status VWAP": vwap_status,
            "Var. Dia (%)": daily_chg,
            rsi_col: float(last["RSI"]),
            ma_col: float(last["RSI_MA"]),
            "Spread (RSI - MA)": float(last["Spread"]),
            "EMA 8 (30m)": ema30m_status,
            "Z-Score (20d)": z_val,
            "Z-Score Amp (20d)": z_amp,
            "Status 15m": "ACIMA DA MÉDIA" if is_above else "ABAIXO DA MÉDIA",
            "Sinal Último Candle": evento,
        })

    summary_df = pd.DataFrame(rows)
    total = len(summary_df)
    rss_val, rss_regime, rss_color, rss_detail_df = calculate_risk_sentiment_score(rss_inputs)
    rss_eq_val, rss_eq_regime, rss_eq_color = calculate_unweighted_rss(rss_detail_df)

    render_summary_panel(
        int(acima_count), int(total),
        int(ema30m_above_count), int(ema30m_below_count),
        int(vwap_above_count), int(vwap_below_count),
        int(z_pos), int(z_neg),
        rss_val, rss_regime, rss_color,
        rss_eq_val, rss_eq_regime, rss_eq_color,
    )

    if not rss_detail_df.empty:
        with st.expander("Detalhe e Contribuição do Risk Sentiment Score (RSS_t)"):
            col_chart, col_tbl = st.columns([1.15, 1.0])
            with col_chart:
                chart_mode = st.radio(
                    "Visualização do gráfico",
                    options=["Ponderado", "Sem ponderação"],
                    horizontal=True,
                    key="rss_chart_mode",
                )
                chart_col = "Contrib. Pond." if chart_mode == "Ponderado" else "Contrib. s/ Pond."
                stretch(
                    st.plotly_chart,
                    build_rss_contribution_figure(rss_detail_df, chart_col),
                    key="chart_rss_contrib",
                    config={"displayModeBar": False},
                )
            with col_tbl:
                stretch(
                    st.dataframe,
                    rss_detail_df.style.format({
                        "w_i": "{:.2f}",
                        "Z_raw": "{:+.2f}",
                        "s_i * Z_i": "{:+.2f}",
                        "Contrib. Pond.": "{:+.4f}",
                        "Contrib. s/ Pond.": "{:+.4f}",
                    }),
                    hide_index=True,
                )

    missing = [label(t) for t in TICKERS if t not in data_map]
    if missing:
        st.caption(f"Sem dados suficientes agora: {', '.join(missing)}")

    def hl_status(v):
        if v in ("ACIMA DA MÉDIA", "ACIMA"):
            return f"background-color: rgba(16,185,129,0.25); color: {UP}; font-weight: bold;"
        if v in ("ABAIXO DA MÉDIA", "ABAIXO"):
            return f"background-color: rgba(239,68,68,0.25); color: {DOWN}; font-weight: bold;"
        return ""

    def hl_daily(v):
        if pd.isna(v):
            return ""
        if v > 0:
            return f"color: {UP}; font-weight: bold;"
        if v < 0:
            return f"color: {DOWN}; font-weight: bold;"
        return ""

    def hl_event(v):
        if "CIMA" in v:
            return f"color: {UP}; font-weight: bold;"
        if "BAIXO" in v:
            return f"color: {DOWN}; font-weight: bold;"
        return "color: #888888;"

    def hl_z(v):
        if pd.isna(v):
            return ""
        if v > 1.5:
            return f"background-color: rgba(16,185,129,0.2); color: {UP}; font-weight: bold;"
        if v < -1.5:
            return f"background-color: rgba(239,68,68,0.2); color: {DOWN}; font-weight: bold;"
        return ""

    styled = _style_map(summary_df.style, hl_status, ["Status 15m", "EMA 8 (30m)", "Status VWAP"])
    styled = _style_map(styled, hl_daily, ["Var. Dia (%)"])
    styled = _style_map(styled, hl_event, ["Sinal Último Candle"])
    styled = _style_map(styled, hl_z, ["Z-Score (20d)", "Z-Score Amp (20d)"])
    styled = styled.format({
        "Var. Dia (%)": "{:+.2f}%",
        rsi_col: "{:.2f}",
        ma_col: "{:.2f}",
        "Spread (RSI - MA)": "{:+.2f}",
        "Z-Score (20d)": "{:+.2f}",
        "Z-Score Amp (20d)": "{:+.2f}",
    }, na_rep="-")

    stretch(st.dataframe, styled, hide_index=True)
    st.caption(
        "VWAP RTH (1m) ancorada em 09:30 ET calculada apenas para ETFs e Ações com volume positivo "
        "(Forex, índices e ativos sem volume confiável exibem '-'). "
        "VIX, DXY, IEF e SHY usam leitura invertida nos indicadores de viés e no RSS_t. "
        "Z-Score Amp = z-score do retorno logarítmico da amplitude diária contra os 20 pregões anteriores"
        + (" (apenas pregões completos)." if closed_only else " (inclui o dia em andamento).")
    )

    st.subheader(f"RSI({rsi_len}) vs. Média ({ma_len}) — Gráfico de 15 Minutos")
    tabs = st.tabs(list(TICKER_GROUPS))
    for tab, (group, tks) in zip(tabs, TICKER_GROUPS.items()):
        with tab:
            active = [t for t in tks if t in data_map]
            if not active:
                st.info("Sem dados para este grupo no momento.")
                continue
            fig = build_group_figure(active, data_map, candles_chart, ncols)
            stretch(st.plotly_chart, fig, key=f"chart_{group}", config={"displayModeBar": False})


# ============================================================================
# PARTE 2 — GEX (Gamma Exposure) com Call Wall e Put Wall
# ============================================================================
# Metodologia:
#   Gamma (BSM) = e^(-qT) * N'(d1) / (S * sigma * sqrt(T))
#   Call GEX = +Gamma * OI * 100 * S^2 * 0.01
#   Put  GEX = -Gamma * OI * 100 * S^2 * 0.01
#   Call Wall = strike com maior Call GEX; Put Wall = strike com Put GEX mais negativo.
#   Walls agregam os vencimentos buscados (até max_expirations).

GEX_TICKERS = ["QQQ", "^NDX", "^SPX", "SPY"]
MARKET_TZ = ZoneInfo("America/New_York")
MARKET_CLOSE = time(16, 0, 0)  # opções expiram às 16h ET (não à meia-noite)


@dataclass(frozen=True)
class AssetGEXMetrics:
    ticker: str
    spot_price: float
    gex_total: float
    call_wall_strike: float
    call_wall_gex: float
    put_wall_strike: float
    put_wall_gex: float
    detail_df: pd.DataFrame
    error: str = ""


def bs_gamma_vec(S: float, K: np.ndarray, T: float, r: float, sigma: np.ndarray, q: float = 0.0) -> np.ndarray:
    """Gamma Black-Scholes-Merton vetorizado. Retorna 0.0 onde o cálculo é inválido/não finito."""
    K = np.asarray(K, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    valid = (T > 1e-5) & (S > 0.0) & (K > 0.0) & (sigma > 1e-4)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        gamma = (np.exp(-q * T) * norm.pdf(d1)) / (S * sigma * np.sqrt(T))
    return np.where(valid & np.isfinite(gamma), gamma, 0.0)


def get_dividend_yield(tk: "yf.Ticker", ticker_symbol: str) -> float:
    """Dividend yield anualizado (fração), best-effort. Fallback 0.0.
    Versões recentes do yfinance retornam 'dividendYield' em % (ex.: 0.44 = 0,44%);
    valores > 0.2 são tratados como percentual e divididos por 100."""
    if ticker_symbol.startswith("^"):
        return 0.0
    try:
        info = tk.info
        q = info.get("dividendYield")
        if q is None:
            q = info.get("trailingAnnualDividendYield")
        if q is None:
            return 0.0
        q = float(q)
        if q > 0.2:
            q /= 100.0
        return q
    except Exception:
        return 0.0


def calculate_asset_gex(
    ticker_symbol: str,
    r: float = 0.045,
    q: Optional[float] = None,
    max_expirations: Optional[int] = 4,
    use_volume_weighting: bool = False,
) -> AssetGEXMetrics:
    def empty(spot: float = 0.0, df: Optional[pd.DataFrame] = None, err: str = "") -> AssetGEXMetrics:
        return AssetGEXMetrics(
            ticker_symbol, spot, 0.0, 0.0, 0.0, 0.0, 0.0,
            df if df is not None else pd.DataFrame(), err,
        )

    def attempt(fn, tries: int = 3):
        """Executa fn com tentativas e espera crescente (Yahoo costuma limitar requisições)."""
        last_exc: Optional[Exception] = None
        for i in range(tries):
            try:
                return fn()
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                _time.sleep(1.5 * (i + 1))
        raise last_exc  # type: ignore[misc]

    tk = yf.Ticker(ticker_symbol)
    try:
        history = attempt(lambda: tk.history(period="5d"))
        if history is None or history.empty or history["Close"].dropna().empty:
            return empty(err="Sem histórico de preço (Yahoo retornou vazio)")
        spot = float(history["Close"].dropna().iloc[-1])
    except Exception as exc:  # noqa: BLE001
        return empty(err=f"Falha ao obter preço: {type(exc).__name__}: {exc}")

    if q is None:
        q = get_dividend_yield(tk, ticker_symbol)

    try:
        expirations = tk.options
    except Exception:
        expirations = ()
    if not expirations:
        return empty(spot)
    if max_expirations is not None:
        expirations = expirations[:max_expirations]

    now = datetime.now(MARKET_TZ)
    frames: List[pd.DataFrame] = []

    for exp in expirations:
        try:
            chain = tk.option_chain(exp)
        except Exception:
            continue

        exp_date = datetime.combine(
            datetime.strptime(exp, "%Y-%m-%d").date(), MARKET_CLOSE, tzinfo=MARKET_TZ
        )
        days_to_exp = max((exp_date - now).total_seconds() / 86400.0, 0.001)
        T = days_to_exp / 365.0

        for opt_type, df_side in (("call", chain.calls), ("put", chain.puts)):
            if df_side is None or df_side.empty:
                continue
            d = df_side[["strike", "impliedVolatility", "openInterest", "volume"]].copy()
            d["openInterest"] = d["openInterest"].fillna(0).astype(float)
            d["volume"] = d["volume"].fillna(0).astype(float)
            d = d[(d["impliedVolatility"] > 0.001) & (d["openInterest"] > 0)]
            if d.empty:
                continue

            gamma = bs_gamma_vec(spot, d["strike"].to_numpy(), T, r, d["impliedVolatility"].to_numpy(), q)
            weight = (d["volume"] * d["openInterest"]).to_numpy() if use_volume_weighting else d["openInterest"].to_numpy()
            mult = 0.01 * (spot**2) * 100 * weight
            sign = 1.0 if opt_type == "call" else -1.0

            out = pd.DataFrame({
                "ticker": ticker_symbol,
                "expiration": exp,
                "strike": d["strike"].to_numpy(),
                "type": opt_type,
                "iv": d["impliedVolatility"].to_numpy(),
                "oi": d["openInterest"].to_numpy(),
                "volume": d["volume"].to_numpy(),
                "gamma": gamma,
                "gex": sign * gamma * mult,
            })
            frames.append(out[out["gamma"] > 0.0])

    if not frames:
        return empty(spot)
    df_detail = pd.concat(frames, ignore_index=True)
    if df_detail.empty:
        return empty(spot, df_detail)

    gex_total = float(df_detail["gex"].sum())
    pivot = df_detail.groupby(["strike", "type"])["gex"].sum().unstack(fill_value=0.0)

    call_wall_strike = call_wall_gex = put_wall_strike = put_wall_gex = 0.0
    if "call" in pivot.columns and not pivot["call"].empty:
        call_wall_strike = float(pivot["call"].idxmax())
        call_wall_gex = float(pivot["call"].max())
    if "put" in pivot.columns and not pivot["put"].empty:
        put_wall_strike = float(pivot["put"].idxmin())
        put_wall_gex = float(pivot["put"].min())

    return AssetGEXMetrics(
        ticker=ticker_symbol,
        spot_price=spot,
        gex_total=gex_total,
        call_wall_strike=call_wall_strike,
        call_wall_gex=call_wall_gex,
        put_wall_strike=put_wall_strike,
        put_wall_gex=put_wall_gex,
        detail_df=df_detail,
    )


@st.cache_data(ttl=300, show_spinner=False)
def fetch_gex_all(
    tickers: Tuple[str, ...], r: float, max_expirations: int, use_volume_weighting: bool
) -> Dict[str, dict]:
    # Retorna dicts simples: dataclasses definidas no script podem falhar ao serem
    # serializadas pelo st.cache_data (PicklingError após rerun do script).
    out: Dict[str, dict] = {}
    for t in tickers:
        try:
            m = calculate_asset_gex(
                t, r=r, max_expirations=max_expirations, use_volume_weighting=use_volume_weighting
            )
        except Exception:
            m = AssetGEXMetrics(t, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, pd.DataFrame())
        out[t] = dict(vars(m))
    return out


def build_gex_figure(metrics_map: Dict[str, AssetGEXMetrics], band_pct: float) -> go.Figure:
    tickers = list(metrics_map.keys())
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[f"GEX Profile & Key Levels — {t}" for t in tickers],
        vertical_spacing=0.14, horizontal_spacing=0.07,
    )
    for i, ticker in enumerate(tickers):
        row, col = i // 2 + 1, i % 2 + 1
        m = metrics_map[ticker]
        df = m.detail_df
        if df.empty or m.spot_price <= 0:
            continue

        gex_by_strike = df.groupby("strike")["gex"].sum().sort_index()
        lo, hi = m.spot_price * (1 - band_pct / 100), m.spot_price * (1 + band_pct / 100)
        g = gex_by_strike[(gex_by_strike.index >= lo) & (gex_by_strike.index <= hi)]
        if g.empty:
            g = gex_by_strike

        fig.add_trace(go.Bar(
            x=g.index, y=g.values,
            marker=dict(color=[UP if v >= 0 else DOWN for v in g.values]),
            opacity=0.8, showlegend=False,
            hovertemplate="Strike %{x:,.1f}<br>GEX %{y:,.0f}<extra></extra>",
        ), row=row, col=col)

        levels = [
            (m.spot_price, "#ffffff", "dash", f"Spot {m.spot_price:,.2f}", "top"),
        ]
        if m.call_wall_strike > 0:
            levels.append((m.call_wall_strike, "#22c55e", "dashdot", f"Call Wall {m.call_wall_strike:,.1f}", "top left"))
        if m.put_wall_strike > 0:
            levels.append((m.put_wall_strike, "#f87171", "dashdot", f"Put Wall {m.put_wall_strike:,.1f}", "top right"))
        for x_val, colr, dash, text, pos in levels:
            fig.add_vline(
                x=x_val, line_color=colr, line_dash=dash, line_width=1.6,
                annotation_text=text, annotation_position=pos,
                annotation_font=dict(size=10, color=colr), row=row, col=col,
            )
        fig.update_xaxes(range=[lo, hi], title_text="Strike", row=row, col=col)
        fig.update_yaxes(title_text="GEX ($ / 1% move)", tickformat=".2s", row=row, col=col)

    fig.update_layout(
        height=760, template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.02)",
        margin=dict(l=10, r=10, t=50, b=10), font=dict(size=11), bargap=0.05,
    )
    fig.update_annotations(font_size=12)
    return fig


def render_gex_tab() -> None:
    st.subheader("GEX — Gamma Exposure, Call Wall e Put Wall")
    c1, c2, c3, c4 = st.columns(4)
    max_exp = c1.slider("Vencimentos à frente", 1, 8, 4)
    r = c2.number_input("Taxa livre de risco (r)", min_value=0.0, max_value=0.20, value=0.045, step=0.005, format="%.3f")
    band = c3.slider("Faixa de strikes (± % do spot)", 3, 30, 12)
    use_vol = c4.checkbox("Ponderar também por volume", value=False)

    if stretch(st.button, "Recalcular GEX"):
        fetch_gex_all.clear()

    with st.spinner("Baixando cadeias de opções (pode levar alguns segundos)..."):
        raw_map = fetch_gex_all(tuple(GEX_TICKERS), float(r), int(max_exp), bool(use_vol))
    metrics_map = {t: AssetGEXMetrics(**d) for t, d in raw_map.items()}

    now = datetime.now(MARKET_TZ)
    st.caption(f"Cálculo em cache por 5 min · consultado em {now.strftime('%d/%m/%Y %H:%M:%S (%Z)')}")

    rows = []
    for t, m in metrics_map.items():
        if m.spot_price == 0.0 or m.detail_df.empty:
            rows.append({"Ticker": t, "Spot": np.nan, "GEX Total ($M)": np.nan,
                         "Regime": "SEM DADOS", "Call Wall": np.nan, "Put Wall": np.nan})
            continue
        rows.append({
            "Ticker": t,
            "Spot": m.spot_price,
            "GEX Total ($M)": m.gex_total / 1e6,
            "Regime": "GAMMA POSITIVO" if m.gex_total >= 0 else "GAMMA NEGATIVO",
            "Call Wall": m.call_wall_strike,
            "Put Wall": m.put_wall_strike,
        })
    summary = pd.DataFrame(rows)
    stretch(
        st.dataframe,
        summary.style.format(
            {"Spot": "{:,.2f}", "GEX Total ($M)": "{:+,.2f}", "Call Wall": "{:,.1f}", "Put Wall": "{:,.1f}"},
            na_rep="-",
        ),
        hide_index=True,
    )

    if all(m.detail_df.empty for m in metrics_map.values()):
        st.warning("Sem dados de opções disponíveis agora (mercado fechado ou Yahoo indisponível).")
        return

    stretch(st.plotly_chart, build_gex_figure(metrics_map, float(band)),
            key="chart_gex", config={"displayModeBar": False})
    st.caption(
        "Convenção de market makers: calls = GEX positivo, puts = GEX negativo. "
        "Walls agregam todos os vencimentos selecionados. Dados públicos do Yahoo Finance "
        "(open interest é defasado em 1 dia; ^SPX/^NDX podem ter cadeias incompletas)."
    )


# ============================================================================
# MAIN
# ============================================================================
def main() -> None:
    st.title("VIÉS MACRO 15M + GEX")

    with st.sidebar:
        st.header("Parâmetros (Viés Macro)")
        rsi_len = st.number_input("Período RSI", min_value=2, max_value=50, value=RSI_PERIOD)
        ma_len = st.number_input("Média Móvel no RSI (SMA)", min_value=2, max_value=50, value=RSI_MA_PERIOD)
        include_extended = st.checkbox("Incluir Pré / After-Market", value=False)
        closed_only = st.checkbox("Somente candles fechados (sem repaint)", value=True)
        auto_refresh = st.checkbox("Auto-atualizar (30s)", value=True)
        candles_chart = st.slider("Candles visíveis no gráfico", min_value=30, max_value=150, value=78)
        ncols = st.slider("Colunas de gráficos", min_value=2, max_value=4, value=3)

        st.header("Pesos RSS_t (w_i)")
        weight_mode = st.radio(
            "Esquema de pesos",
            options=["Ponderado (padrão)", "Pesos iguais (1.0)", "Ajuste manual"],
            index=0,
        )

        rss_weights: Dict[str, float] = {t: 1.0 for t in TICKERS}
        if weight_mode == "Ponderado (padrão)":
            rss_weights.update(DEFAULT_RSS_WEIGHTS)
        elif weight_mode == "Ajuste manual":
            rss_weights.update(DEFAULT_RSS_WEIGHTS)
            for key_t in ["^GSPC", "^NDX", "^VIX", "DX-Y.NYB", "HYG", "XLF"]:
                rss_weights[key_t] = st.number_input(
                    f"Peso {label(key_t)}",
                    min_value=0.0,
                    max_value=5.0,
                    step=0.25,
                    value=float(rss_weights[key_t]),
                )

        if stretch(st.button, "Atualizar Agora"):
            st.cache_data.clear()

    args = (
        int(rsi_len),
        int(ma_len),
        include_extended,
        closed_only,
        candles_chart,
        ncols,
        rss_weights,
    )

    tab_macro, tab_gex = st.tabs(["📊 Viés Macro 15M", "🧲 GEX · Call/Put Wall"])

    with tab_macro:
        try:
            if auto_refresh:
                @st.fragment(run_every=30)
                def auto_updating_view():
                    try:
                        render_dashboard(*args)
                    except Exception as exc:
                        st.error("Erro na aba Viés Macro:")
                        st.exception(exc)

                auto_updating_view()
            else:
                render_dashboard(*args)
        except Exception as exc:
            st.error("Erro na aba Viés Macro:")
            st.exception(exc)

    with tab_gex:
        try:
            render_gex_tab()
        except Exception as exc:
            st.error("Erro na aba GEX:")
            st.exception(exc)


if __name__ == "__main__":
    main()
