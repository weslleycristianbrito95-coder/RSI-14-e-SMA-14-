import html
import time as _time
from datetime import datetime, time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pytz
from scipy.stats import norm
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

GEX_YF_DEFAULT_TICKERS = ["SPY", "QQQ", "NVDA", "AAPL", "MSFT", "AMZN", "TSLA", "AMD"]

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
# Cálculos — Viés Macro & RSS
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
# Net GEX 0DTE e Acumulado no Dia (Yahoo Finance)
# ----------------------------------------------------------------------------
def bs_gamma(spot: float, strike: float, t_years: float, r: float, sigma: float) -> float:
    """Gamma de Black-Scholes por ação (mesmo valor para Call e Put)."""
    if (
        not np.isfinite(spot)
        or not np.isfinite(strike)
        or spot <= 0
        or strike <= 0
        or t_years <= 0
        or not np.isfinite(sigma)
        or sigma <= 0
    ):
        return 0.0
    sqrt_t = np.sqrt(t_years)
    d1 = (np.log(spot / strike) + (r + 0.5 * sigma**2) * t_years) / (sigma * sqrt_t)
    val = float(norm.pdf(d1) / (spot * sigma * sqrt_t))
    return val if np.isfinite(val) else 0.0


def _spot_price_yf(tk: yf.Ticker, ticker_name: str) -> float:
    """Obtém o preço spot atual via fast_info ou histórico recente do Yahoo Finance."""
    try:
        info = tk.fast_info
        for key in ("lastPrice", "regularMarketPrice", "previousClose"):
            val = info.get(key) if hasattr(info, "get") else getattr(info, key, None)
            if val is not None and np.isfinite(float(val)) and float(val) > 0:
                return float(val)
    except Exception:
        pass

    hist = tk.history(period="5d", interval="1d", auto_adjust=False)
    if not hist.empty and "Close" in hist.columns:
        closes = hist["Close"].dropna()
        if not closes.empty:
            return float(closes.iloc[-1])
    raise ValueError(f"Sem preço spot válido para {ticker_name}")


def _realized_vol_yf(tk: yf.Ticker, window: int = 20) -> float:
    """Fallback de volatilidade anualizada caso impliedVolatility venha zerada/nula."""
    hist = tk.history(period="2mo", interval="1d", auto_adjust=False)
    if hist.empty or "Close" not in hist.columns:
        return 0.20
    rets = np.log(hist["Close"].replace(0, np.nan).dropna()).diff().dropna().tail(window)
    if len(rets) < 5:
        return 0.20
    vol = float(rets.std(ddof=1) * np.sqrt(252))
    return vol if np.isfinite(vol) and vol > 0 else 0.20


@st.cache_data(ttl=60, show_spinner=False)
def fetch_intraday_net_gex_yf(
    ticker: str,
    risk_free_rate: float = 0.045,
) -> Tuple[pd.DataFrame, float]:
    """Busca a cadeia de opções no Yahoo Finance considerando estritamente o
    vencimento de hoje (0DTE) quando existir, sem incluir vencimentos futuros.
    """
    tk = yf.Ticker(ticker)
    spot = _spot_price_yf(tk, ticker)
    fallback_vol = _realized_vol_yf(tk)

    expirations = list(tk.options or [])
    now_ny = datetime.now(TIMEZONE_NY)
    today_str = now_ny.strftime("%Y-%m-%d")

    empty_df = pd.DataFrame(columns=["Call_GEX", "Put_GEX", "Net_GEX", "Cum_Net_GEX"])
    if not expirations or today_str not in expirations:
        return empty_df, spot

    exp_dt = TIMEZONE_NY.localize(datetime.strptime(f"{today_str} 16:00:00", "%Y-%m-%d %H:%M:%S"))
    t_years = max((exp_dt - now_ny).total_seconds() / (365.0 * 24 * 3600), 1.0 / (365.0 * 24))

    try:
        chain = tk.option_chain(today_str)
    except Exception:
        return empty_df, spot

    rows: List[Dict[str, object]] = []

    for side, df_opt, sign in (("call", chain.calls, 1.0), ("put", chain.puts, -1.0)):
        if df_opt is None or df_opt.empty:
            continue

        for _, row in df_opt.iterrows():
            try:
                strike = float(row.get("strike", np.nan))
                oi_raw = row.get("openInterest", 0.0)
                iv_raw = row.get("impliedVolatility", 0.0)
                oi = float(oi_raw) if pd.notna(oi_raw) else 0.0
                iv = float(iv_raw) if pd.notna(iv_raw) else 0.0
            except (TypeError, ValueError):
                continue

            if not np.isfinite(strike) or not np.isfinite(oi) or oi <= 0:
                continue

            sigma = iv if (np.isfinite(iv) and iv > 0.005) else fallback_vol
            gamma = bs_gamma(spot, strike, t_years, risk_free_rate, sigma)
            gex_val = sign * gamma * oi * 100.0 * (spot**2) * 0.01
            if not np.isfinite(gex_val):
                continue

            ts_ny = now_ny
            last_trade = row.get("lastTradeDate")
            if pd.notna(last_trade):
                try:
                    ts_pd = pd.Timestamp(last_trade)
                    if pd.notna(ts_pd):
                        if ts_pd.tzinfo is None:
                            ts_pd = ts_pd.tz_localize("UTC")
                        ts_ny = ts_pd.tz_convert(TIMEZONE_NY).to_pydatetime()
                except Exception:
                    ts_ny = now_ny

            rows.append({
                "timestamp": ts_ny,
                "date_ny": ts_ny.strftime("%Y-%m-%d"),
                "side": side,
                "gex": gex_val,
            })

    if not rows:
        return empty_df, spot

    df_raw = pd.DataFrame(rows)
    today_df = df_raw[df_raw["date_ny"] == today_str]
    if today_df.empty:
        return empty_df, spot

    s = today_df.copy()
    s["bucket"] = pd.to_datetime(s["timestamp"]).dt.floor("15min")

    calls_bucket = s[s["side"] == "call"].groupby("bucket")["gex"].sum().sort_index()
    puts_bucket = s[s["side"] == "put"].groupby("bucket")["gex"].sum().sort_index()

    all_buckets = pd.DatetimeIndex(sorted(s["bucket"].unique()), name="timestamp")
    out = pd.DataFrame(index=all_buckets)
    out["Call_GEX"] = calls_bucket.reindex(all_buckets).fillna(0.0).to_numpy()
    out["Put_GEX"] = puts_bucket.reindex(all_buckets).fillna(0.0).to_numpy()
    out["Net_GEX"] = out["Call_GEX"] + out["Put_GEX"]
    out["Cum_Net_GEX"] = out["Net_GEX"].cumsum()

    return out, spot


def build_net_gex_cumulative_figure(df_gex: pd.DataFrame, ticker: str, spot: float) -> go.Figure:
    """Plota o Net GEX por intervalo (barras no eixo esquerdo) e o Net GEX acumulado
    ao longo do dia em linha âmbar em degraus (eixo direito).
    """
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    if df_gex.empty:
        fig.update_layout(
            title=f"{ticker} — Net GEX 0DTE e Acumulado no Dia (Sem vencimento 0DTE disponível hoje)",
            height=340,
            template="plotly_dark",
        )
        return fig

    ordered_df = df_gex.sort_index()
    x_labels = ordered_df.index.strftime("%H:%M")
    net_vals = ordered_df["Net_GEX"].to_numpy()
    cum_vals = ordered_df["Cum_Net_GEX"].to_numpy()
    bar_colors = [UP if v >= 0 else DOWN for v in net_vals]

    fig.add_trace(
        go.Bar(
            x=x_labels,
            y=net_vals,
            name="Net GEX",
            marker=dict(color=bar_colors, opacity=0.75),
            hovertemplate="<b>%{x}</b><br>Net GEX: %{y:,.0f}<extra></extra>",
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=cum_vals,
            name="Net GEX Acumulado",
            mode="lines",
            line=dict(color=AMBER, width=2.5, shape="hv"),
            hovertemplate="<b>%{x}</b><br>Net GEX Acumulado: %{y:,.0f}<extra></extra>",
        ),
        secondary_y=True,
    )

    fig.add_hline(y=0, line_width=1, line_dash="dash", line_color="rgba(255,255,255,0.22)", secondary_y=False)
    fig.add_hline(y=0, line_width=1, line_dash="dot", line_color="rgba(245,158,11,0.35)", secondary_y=True)

    fig.update_layout(
        title=f"{ticker} — Net GEX 0DTE e Acumulado no Dia (Spot: {spot:,.2f})",
        height=380,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.02)",
        margin=dict(l=15, r=15, t=45, b=15),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(title_text="Net GEX", secondary_y=False, gridcolor="rgba(255,255,255,0.06)")
    fig.update_yaxes(
        title_text="Net GEX Acumulado",
        secondary_y=True,
        showgrid=False,
        title_font=dict(color=AMBER),
        tickfont=dict(color=AMBER),
    )
    return fig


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
