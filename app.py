"""
Viés Macro 15M — RSI vs SMA, Risk Sentiment Score (RSS) e GEX intradiário.

Abas:
  1. Viés Macro 15M : RSI(14) vs SMA(20) em 15m, EMA8 30m, VWAP RTH 1m, Z-Scores, RSS_t.
  2. GEX            : GEX/DEX (alinhado ao gex.py, em US\$ milhões), Call Wall, Put Wall, Gamma Flip, Zero Gamma.

Executar:  streamlit run app.py
"""
from datetime import datetime, time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pytz
import streamlit as st
import yfinance as yf

import gex

st.set_page_config(
    page_title="Viés Macro 15M — RSI vs SMA + GEX",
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

# Universo do painel GEX (precisam ter cadeia de opções no Yahoo)
GEX_UNIVERSE = ["QQQ", "SPY", "^NDX", "^SPX", "IWM", "DIA", "NVDA", "TSLA", "AAPL", "MSFT", "AMZN"]
GEX_DEFAULT = ["QQQ", "SPY", "^NDX", "^SPX"]
GEX_WEIGHT_OPTIONS = {
    "Volume × Open Interest": gex.WEIGHT_VOL_OI,
    "Volume intradiário": gex.WEIGHT_VOLUME,
    "Open Interest": gex.WEIGHT_OI,
}

RSI_PERIOD = 14
RSI_MA_PERIOD = 20
EMA_30M_PERIOD = 8
Z_WINDOW = 20
RTH_OPEN_ET = time(9, 30)
RTH_CLOSE_ET = time(16, 0)
MACRO_REFRESH_S = 30
GEX_REFRESH_S = 60

TIMEZONE_BRT = pytz.timezone("America/Sao_Paulo")
TIMEZONE_NY = pytz.timezone("America/New_York")

UP, DOWN, AMBER = "#10b981", "#ef4444", "#f59e0b"
GEX_POS_COLOR = "#00c800"
GEX_NEG_COLOR = "#c82814"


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
# Estilos de tabela (compartilhados entre as abas)
# ----------------------------------------------------------------------------
def hl_status(v):
    if v in ("ACIMA DA MÉDIA", "ACIMA"):
        return f"background-color: rgba(16,185,129,0.25); color: {UP}; font-weight: bold;"
    if v in ("ABAIXO DA MÉDIA", "ABAIXO"):
        return f"background-color: rgba(239,68,68,0.25); color: {DOWN}; font-weight: bold;"
    return ""


def hl_sign(v):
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


def _safe_download(tickers: List[str], **kwargs) -> pd.DataFrame:
    """yf.download isolado: a falha de um intervalo (ex.: 1m) não derruba os demais."""
    if not tickers:
        return pd.DataFrame()
    try:
        return yf.download(
            tickers=tickers, group_by="ticker", threads=True,
            progress=False, auto_adjust=False, **kwargs,
        )
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=25, show_spinner=False)
def fetch_and_process_data(
    tickers: Tuple[str, ...],
    rsi_len: int,
    ma_len: int,
    include_extended: bool,
    closed_only: bool,
) -> Dict[str, pd.DataFrame]:
    vwap_tickers = [t for t in tickers if t in VWAP_ELIGIBLE_TICKERS]
    raw_daily = _safe_download(list(tickers), period="60d", interval="1d")
    raw_intraday_15m = _safe_download(list(tickers), period="10d", interval="15m", prepost=include_extended)
    raw_intraday_30m = _safe_download(list(tickers), period="10d", interval="30m", prepost=include_extended)
    raw_intraday_1m = _safe_download(vwap_tickers, period="2d", interval="1m", prepost=False)

    if raw_intraday_15m.empty:
        raise RuntimeError("Falha ao baixar dados do Yahoo Finance")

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
    color = _tone(
