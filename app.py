import html
import time as _time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pytz
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(
    page_title="Viés Macro 15M — RSI vs SMA",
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

# ----------------------------------------------------------------------------
# Universo
# ----------------------------------------------------------------------------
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
    """Gráfico horizontal com TODOS os ativos do RSS_t, ordenados por contribuição.
    `value_col`: "Contrib. Pond." (ponderado) ou "Contrib. s/ Pond." (sem ponderação)."""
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
    """Calcula a VWAP ancorada no candle de 1 minuto de abertura da sessão RTH (09:30 ET)
    apenas para ativos com volume confiável.
    """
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
# Gráficos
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
# GEX 0DTE (Cboe, cotações com atraso)
# ----------------------------------------------------------------------------
GEX_ASSETS: Dict[str, Dict[str, object]] = {
    "SPX": {"url": "https://cdn.cboe.com/api/global/delayed_quotes/options/_SPX.json", "roots": {"SPXW"}},
    "SPY": {"url": "https://cdn.cboe.com/api/global/delayed_quotes/options/SPY.json", "roots": {"SPY"}},
    "NDX": {"url": "https://cdn.cboe.com/api/global/delayed_quotes/options/_NDX.json", "roots": {"NDXP"}},
    "QQQ": {"url": "https://cdn.cboe.com/api/global/delayed_quotes/options/QQQ.json", "roots": {"QQQ"}},
}
GEX_CONTRACT_MULTIPLIER = 100
GEX_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.cboe.com/",
    "Origin": "https://www.cboe.com",
}


def _gex_today_ny() -> str:
    """Data de hoje em Nova York no formato OCC (YYMMDD)."""
    return datetime.now(TIMEZONE_NY).strftime("%y%m%d")


def compute_gex_0dte(ativo: str, payload: dict, today: str) -> Dict[str, object]:
    """Calcula Call/Put/Net GEX, Call Wall, Put Wall e GEX Acumulado (0DTE)."""
    roots = GEX_ASSETS[ativo]["roots"]
    data = payload["data"]
    spot = float(data.get("current_price") or data.get("close") or 0.0)

    call_gex_total = 0.0
    put_gex_total = 0.0
    contratos = 0
    per_strike: Dict[float, List[float]] = {}  # strike -> [call_gex, put_gex]

    for op in data.get("options", []):
        sym = op.get("option", "")
        if len(sym) < 16:
            continue

        # Formato OCC: ROOT + YYMMDD + C/P + strike*1000 (8 dígitos)
        root, exp, tipo = sym[:-15], sym[-15:-9], sym[-9]
        if root not in roots or exp != today:
            continue

        try:
            strike = int(sym[-8:]) / 1000.0
            gamma = float(op.get("gamma") or 0.0)
            oi = float(op.get("open_interest") or 0.0)
            vol = float(op.get("volume") or 0.0)
        except (TypeError, ValueError):
            continue

        if gamma <= 0 or oi <= 0:
            continue

        gex_val = gamma * oi * max(vol, 1.0) * GEX_CONTRACT_MULTIPLIER * (spot ** 2) * 0.01

        if strike not in per_strike:
            per_strike[strike] = [0.0, 0.0]

        if tipo == "C":
            per_strike[strike][0] += gex_val
            call_gex_total += gex_val
        elif tipo == "P":
            per_strike[strike][1] -= gex_val
            put_gex_total -= gex_val

        contratos += 1

    if not per_strike:
        return {
            "ativo": ativo,
            "spot": spot,
            "call_gex": 0.0,
            "put_gex": 0.0,
            "net_gex": 0.0,
            "call_wall": np.nan,
            "put_wall": np.nan,
            "zero_gamma": np.nan,
            "contratos": 0,
            "df_strikes": pd.DataFrame(),
        }

    rows = []
    for strike in sorted(per_strike.keys()):
        c_gex, p_gex = per_strike[strike]
        net = c_gex + p_gex
        rows.append({
            "Strike": strike,
            "Call_GEX": c_gex,
            "Put_GEX": p_gex,
            "Net_GEX": net,
        })

    df_strikes = pd.DataFrame(rows).sort_values("Strike").reset_index(drop=True)
    df_strikes["Cum_GEX"] = df_strikes["Net_GEX"].cumsum()

    call_wall = float(df_strikes.loc[df_strikes["Call_GEX"].idxmax(), "Strike"])
    put_wall = float(df_strikes.loc[df_strikes["Put_GEX"].idxmin(), "Strike"])

    zero_gamma = np.nan
    sign_changes = np.where(np.diff(np.sign(df_strikes["Cum_GEX"])) != 0)[0]
    if len(sign_changes) > 0:
        zero_gamma = float(df_strikes.loc[sign_changes[0], "Strike"])

    return {
        "ativo": ativo,
        "spot": spot,
        "call_gex": call_gex_total,
        "put_gex": put_gex_total,
        "net_gex": call_gex_total + put_gex_total,
        "call_wall": call_wall,
        "put_wall": put_wall,
        "zero_gamma": zero_gamma,
        "contratos": contratos,
        "df_strikes": df_strikes,
    }


@st.cache_data(ttl=60, show_spinner=False)
def fetch_gex_0dte_all() -> Dict[str, Dict[str, object]]:
    """Busca e calcula GEX 0DTE em paralelo para SPX, SPY, NDX e QQQ."""
    today = _gex_today_ny()

    def _fetch_one(ativo: str) -> Tuple[str, Dict[str, object]]:
        url = str(GEX_ASSETS[ativo]["url"])
        resp = requests.get(url, headers=GEX_HEADERS, timeout=10)
        resp.raise_for_status()
        return ativo, compute_gex_0dte(ativo, resp.json(), today)

    results: Dict[str, Dict[str, object]] = {}
    with ThreadPoolExecutor(max_workers=len(GEX_ASSETS)) as pool:
        futures = [pool.submit(_fetch_one, ativo) for ativo in GEX_ASSETS]
        for fut in futures:
            try:
                ativo, res = fut.result()
                results[ativo] = res
            except Exception as exc:
                results[ativo] = {"erro": str(exc), "df_strikes": pd.DataFrame()}
    return results


def build_gex_profile_figure(gex_res: Dict[str, object], range_pct: float = 0.03) -> go.Figure:
    """Gráfico de GEX por strike (Call/Put) + linha de GEX Acumulado + Call Wall e Put Wall."""
    df = gex_res["df_strikes"]
    spot = float(gex_res["spot"])
    call_wall = float(gex_res["call_wall"])
    put_wall = float(gex_res["put_wall"])
    ativo = gex_res["ativo"]

    low_bound = min(spot * (1.0 - range_pct), put_wall * 0.995) if spot > 0 else df["Strike"].min()
    high_bound = max(spot * (1.0 + range_pct), call_wall * 1.005) if spot > 0 else df["Strike"].max()
    d = df[(df["Strike"] >= low_bound) & (df["Strike"] <= high_bound)].copy()
    if d.empty:
        d = df.copy()

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Bar(
            x=d["Strike"],
            y=d["Call_GEX"] / 1e6,
            name="Call GEX ($M)",
            marker_color=UP,
            opacity=0.80,
            hovertemplate="Strike %{x:,.2f}<br>Call GEX: $%{y:,.2f}M<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(
            x=d["Strike"],
            y=d["Put_GEX"] / 1e6,
            name="Put GEX ($M)",
            marker_color=DOWN,
            opacity=0.80,
            hovertemplate="Strike %{x:,.2f}<br>Put GEX: $%{y:,.2f}M<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=d["Strike"],
            y=d["Cum_GEX"] / 1e6,
            name="GEX Acumulado ($M)",
            mode="lines+markers",
            line=dict(color="#38bdf8", width=2.4),
            marker=dict(size=4),
            hovertemplate="Strike %{x:,.2f}<br>GEX Acumulado: $%{y:,.2f}M<extra></extra>",
        ),
        secondary_y=True,
    )

    if np.isfinite(spot) and spot > 0:
        fig.add_vline(
            x=spot,
            line_width=1.5,
            line_dash="dot",
            line_color="#ffffff",
            annotation_text=f"Spot {spot:,.2f}",
            annotation_position="top",
            annotation_font=dict(color="#ffffff", size=11),
        )
    if np.isfinite(call_wall):
        fig.add_vline(
            x=call_wall,
            line_width=2,
            line_dash="dash",
            line_color=UP,
            annotation_text=f"Call Wall {call_wall:,.2f}",
            annotation_position="top right",
            annotation_font=dict(color=UP, size=11),
        )
    if np.isfinite(put_wall):
        fig.add_vline(
            x=put_wall,
            line_width=2,
            line_dash="dash",
            line_color=DOWN,
            annotation_text=f"Put Wall {put_wall:,.2f}",
            annotation_position="top left",
            annotation_font=dict(color=DOWN, size=11),
        )

    fig.add_hline(y=0, line_width=1, line_color="rgba(255,255,255,0.2)", secondary_y=False)
    fig.add_hline(y=0, line_width=1, line_dash="dot", line_color="rgba(56,189,248,0.3)", secondary_y=True)

    fig.update_layout(
        title=f"<b>{ativo} · Perfil GEX 0DTE, Call/Put Wall e Acumulado</b>",
        barmode="relative",
        height=420,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.02)",
        margin=dict(l=10, r=10, t=55, b=10),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(title="Strike", gridcolor="rgba(255,255,255,0.05)")
    fig.update_yaxes(title_text="GEX por Strike ($M)", secondary_y=False, gridcolor="rgba(255,255,255,0.05)")
    fig.update_yaxes(title_text="GEX Acumulado ($M)", secondary_y=True, showgrid=False)

    return fig


def render_gex_section() -> None:
    st.subheader("Exposição Gama 0DTE (GEX) — Call Wall, Put Wall & Acumulado")
    gex_all = fetch_gex_0dte_all()

    cols = st.columns(len(GEX_ASSETS))
    for col, ativo in zip(cols, GEX_ASSETS.keys()):
        res = gex_all.get(ativo, {})
        with col:
            if res.get("erro") or res.get("df_strikes", pd.DataFrame()).empty:
                st.metric(label=f"{ativo} · Net GEX 0DTE", value="Sem dados")
                st.caption("Fora do pregão ou chain 0DTE indisponível.")
                continue

            net_m = res["net_gex"] / 1e6
            st.metric(
                label=f"{ativo} (Spot {res['spot']:,.2f})",
                value=f"${net_m:+,.1f}M",
                delta=f"CW: {res['call_wall']:,.0f} | PW: {res['put_wall']:,.0f}",
                delta_color="off",
            )
            st.caption(
                f"Call Wall: **{res['call_wall']:,.2f}** · "
                f"Put Wall: **{res['put_wall']:,.2f}**"
            )

    available = [
        a for a in GEX_ASSETS.keys()
        if not gex_all.get(a, {}).get("df_strikes", pd.DataFrame()).empty
    ]
    if available:
        c_sel, c_rng = st.columns([1, 2])
        selected_gex = c_sel.selectbox("Ativo GEX 0DTE", available, index=0)
        range_pct = c_rng.slider("Faixa de strikes ao redor do Spot (%)", 1.0, 10.0, 3.0, 0.5) / 100.0
        fig_gex = build_gex_profile_figure(gex_all[selected_gex], range_pct=range_pct)
        stretch(st.plotly_chart, fig_gex)


# ----------------------------------------------------------------------------
# Tabela consolidada & Aplicação Principal
# ----------------------------------------------------------------------------
def _fmt_bool_dir(val) -> str:
    if pd.isna(val):
        return "-"
    return "▲ ACIMA" if bool(val) else "▼ ABAIXO"


def _fmt_num(val, fmt: str) -> str:
    if val is None or not np.isfinite(val):
        return "-"
    return format(float(val), fmt)


def build_summary_table(data_map: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for ticker in TICKERS:
        if ticker not in data_map:
            continue
        df = data_map[ticker]
        last = df.iloc[-1]
        price = float(last["Close"]) if "Close" in last and pd.notna(last["Close"]) else np.nan
        rsi_val = float(last["RSI"])
        ma_val = float(last["RSI_MA"])
        spread_val = float(last["Spread"])
        above_15m = bool(last["Acima_Media"])

        rows.append({
            "Grupo": GROUP_OF.get(ticker, ""),
            "Ativo": label(ticker),
            "Preço": fmt_price(ticker, price),
            "Var. Dia (%)": _fmt_num(last.get("Daily_Change_Pct"), "+.2f"),
            "15m RSI vs SMA": "▲ ACIMA" if above_15m else "▼ ABAIXO",
            "RSI(14)": _fmt_num(rsi_val, ".1f"),
            "SMA(20)": _fmt_num(ma_val, ".1f"),
            "Spread": _fmt_num(spread_val, "+.1f"),
            "30m EMA(8)": _fmt_bool_dir(last.get("Above_EMA8_30m")),
            "1m VWAP RTH": _fmt_bool_dir(last.get("Above_VWAP_RTH")),
            "Z-Ret 20d": _fmt_num(last.get("Z_Score_20d"), "+.2f"),
            "Z-Amp 20d": _fmt_num(last.get("Z_Score_Amp_20d"), "+.2f"),
        })
    return pd.DataFrame(rows)


def main() -> None:
    st.title("Viés Macro 15M — RSI vs SMA")

    with st.sidebar:
        st.header("Parâmetros")
        rsi_len = st.number_input("Período RSI (Wilder)", min_value=2, max_value=100, value=RSI_PERIOD, step=1)
        ma_len = st.number_input("Média do RSI (SMA)", min_value=2, max_value=200, value=RSI_MA_PERIOD, step=1)
        candles = st.slider("Candles por gráfico (15m)", min_value=20, max_value=240, value=80, step=10)
        ncols = st.selectbox("Colunas nos gráficos", options=[2, 3, 4], index=1)

        include_extended = st.checkbox("Incluir pré/pós-mercado (intraday)", value=True)
        closed_only = st.checkbox("Usar apenas candles fechados", value=True)

        st.divider()
        st.subheader("Pesos do RSS (w_i)")
        rss_weights: Dict[str, float] = {}
        for t in TICKERS:
            default_w = DEFAULT_RSS_WEIGHTS.get(t, 1.0)
            rss_weights[t] = st.number_input(
                f"{label(t)}",
                min_value=0.0,
                max_value=10.0,
                value=float(default_w),
                step=0.25,
                key=f"rss_w_{t}",
            )

        st.divider()
        auto_refresh = st.checkbox("Atualização automática", value=False)
        refresh_sec = st.slider("Intervalo (segundos)", min_value=15, max_value=300, value=30, step=5)
        if st.button("Atualizar agora"):
            st.cache_data.clear()
            st.rerun()

    try:
        data_map = fetch_and_process_data(
            tickers=tuple(TICKERS),
            rsi_len=int(rsi_len),
            ma_len=int(ma_len),
            include_extended=bool(include_extended),
            closed_only=bool(closed_only),
        )
    except Exception as exc:
        st.error(f"Erro ao carregar dados: {exc}")
        return

    acima_15m = sum(1 for df in data_map.values() if bool(df.iloc[-1]["Acima_Media"]))
    total_15m = len(data_map)

    ema30_vals = [
        bool(df.iloc[-1]["Above_EMA8_30m"])
        for df in data_map.values()
        if pd.notna(df.iloc[-1].get("Above_EMA8_30m"))
    ]
    ema30_up = sum(1 for v in ema30_vals if v)
    ema30_down = len(ema30_vals) - ema30_up

    vwap_vals = [
        bool(df.iloc[-1]["Above_VWAP_RTH"])
        for df in data_map.values()
        if pd.notna(df.iloc[-1].get("Above_VWAP_RTH"))
    ]
    vwap_up = sum(1 for v in vwap_vals if v)
    vwap_down = len(vwap_vals) - vwap_up

    z_vals = [
        float(df.iloc[-1]["Z_Score_20d"])
        for df in data_map.values()
        if pd.notna(df.iloc[-1].get("Z_Score_20d")) and np.isfinite(df.iloc[-1].get("Z_Score_20d"))
    ]
    z_pos = sum(1 for z in z_vals if z > 0)
    z_neg = sum(1 for z in z_vals if z < 0)

    contributions: List[Tuple[str, float, float, float]] = []
    for t in TICKERS:
        if t not in data_map:
            continue
        last = data_map[t].iloc[-1]
        z_raw = last.get("Z_Raw_20d", np.nan)
        sign = -1.0 if t in INVERTED_TICKERS else 1.0
        w_i = rss_weights.get(t, 1.0)
        contributions.append((label(t), z_raw, sign, w_i))

    rss_val, rss_regime, rss_color, rss_detail_df = calculate_risk_sentiment_score(contributions)
    rss_eq_val, rss_eq_regime, rss_eq_color = calculate_unweighted_rss(rss_detail_df)

    render_summary_panel(
        acima_15m=acima_15m,
        total_15m=total_15m,
        ema30_up=ema30_up,
        ema30_down=ema30_down,
        vwap_up=vwap_up,
        vwap_down=vwap_down,
        z_pos=z_pos,
        z_neg=z_neg,
        rss_value=rss_val,
        rss_regime=rss_regime,
        rss_color=rss_color,
        rss_eq_value=rss_eq_val,
        rss_eq_regime=rss_eq_regime,
        rss_eq_color=rss_eq_color,
    )

    tab_overview, tab_charts, tab_rss, tab_gex = st.tabs([
        "Tabela Consolidada",
        "Gráficos 15M",
        "Decomposição RSS",
        "GEX 0DTE",
    ])

    with tab_overview:
        summary_df = build_summary_table(data_map)
        stretch(st.dataframe, summary_df, hide_index=True)

    with tab_charts:
        selected_groups = st.multiselect(
            "Grupos exibidos",
            options=list(TICKER_GROUPS.keys()),
            default=list(TICKER_GROUPS.keys()),
        )
        for grp in selected_groups:
            grp_tickers = [t for t in TICKER_GROUPS[grp] if t in data_map]
            if not grp_tickers:
                continue
            st.subheader(grp)
            fig_grp = build_group_figure(grp_tickers, data_map, candles=int(candles), ncols=int(ncols))
            stretch(st.plotly_chart, fig_grp)

    with tab_rss:
        if rss_detail_df.empty:
            st.info("Sem dados suficientes para calcular o Risk Sentiment Score.")
        else:
            mode = st.radio(
                "Tipo de contribuição exibida",
                options=["Contrib. Pond.", "Contrib. s/ Pond."],
                horizontal=True,
            )
            fig_rss = build_rss_contribution_figure(rss_detail_df, value_col=mode)
            stretch(st.plotly_chart, fig_rss)
            stretch(st.dataframe, rss_detail_df, hide_index=True)

    with tab_gex:
        render_gex_section()

    if auto_refresh:
        _time.sleep(int(refresh_sec))
        st.rerun()


if __name__ == "__main__":
    main()
