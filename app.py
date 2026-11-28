from datetime import datetime, time, timedelta
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pytz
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
    [data-testid="stMetricValue"] {
        font-size: 1.45rem !important;
        font-weight: 700 !important;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.80rem !important;
        opacity: 0.85;
    }
    [data-testid="stMetricDelta"] {
        font-size: 0.78rem !important;
    }
    .macro-banner {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.65rem 1rem;
        margin-bottom: 0.85rem;
        border-radius: 8px;
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .macro-title {
        font-size: 1.15rem;
        font-weight: 700;
        letter-spacing: 0.03em;
    }
    .macro-meta {
        font-size: 0.82rem;
        opacity: 0.8;
    }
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
        "SPY", "QQQ", "SMH", "IGV", "XLK", "XLC", "XLY", "XLF",
        "HYG", "IEF",
    ],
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
    "SPY", "QQQ", "SMH", "IGV", "XLK", "XLC", "XLY", "XLF", "HYG", "IEF",
    "AAPL", "NVDA", "MSFT", "AMZN", "MU", "AMD", "TSLA",
}

# Ativos lidos de forma invertida (queda do ativo = viés de alta para risco)
INVERTED_TICKERS = {"^VIX", "DX-Y.NYB"}
LABELS = {
    "^GSPC": "US500",
    "^DJI": "US30",
    "^RUT": "US2000",
    "^NDX": "USTECH100",
    "^VIX": "VIX (inv)",
    "DX-Y.NYB": "DXY (inv)",
}

RSI_PERIOD = 14
RSI_MA_PERIOD = 20
SMA_5M_PERIOD = 20
Z_WINDOW = 20
RTH_OPEN_ET = time(9, 30)

TIMEZONE_BRT = pytz.timezone("America/Sao_Paulo")
TIMEZONE_NY = pytz.timezone("America/New_York")

UP, DOWN, AMBER = "#10b981", "#ef4444", "#f59e0b"


def label(ticker: str) -> str:
    return LABELS.get(ticker, ticker.replace("=X", ""))


def stretch(fn, *args, **kwargs):
    """Compatível com versões novas (width='stretch') e antigas (use_container_width)."""
    try:
        return fn(*args, width="stretch", **kwargs)
    except Exception:
        return fn(*args, use_container_width=True, **kwargs)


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
        rsi = 100 - (100 / (1 + rs))  # avg_loss == 0 -> rs = inf -> RSI = 100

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

    if closed_only:
        d = d[d.index <= now_ny - timedelta(minutes=1)]

    if d.empty:
        return np.nan, np.nan

    rth_all = d[d.index.time >= RTH_OPEN_ET]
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
    if total_tickers == 1:
        return raw_data.copy()
    if isinstance(raw_data.columns, pd.MultiIndex):
        if ticker in raw_data.columns.get_level_values(0):
            return raw_data[ticker].copy()
        if ticker in raw_data.columns.get_level_values(-1):
            return raw_data.xs(ticker, axis=1, level=-1).copy()
    return pd.DataFrame()


def _normalize_tz(df: pd.DataFrame) -> pd.DataFrame:
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(TIMEZONE_BRT)
    else:
        df.index = df.index.tz_convert(TIMEZONE_BRT)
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
            group_by="ticker", threads=True, progress=False,
        )
        raw_intraday_15m = yf.download(
            tickers=list(tickers), period="10d", interval="15m",
            group_by="ticker", prepost=include_extended, threads=True, progress=False,
        )
        raw_intraday_5m = yf.download(
            tickers=list(tickers), period="2d", interval="5m",
            group_by="ticker", prepost=include_extended, threads=True, progress=False,
        )
        raw_intraday_1m = (
            yf.download(
                tickers=vwap_tickers, period="2d", interval="1m",
                group_by="ticker", prepost=False, threads=True, progress=False,
            )
            if vwap_tickers
            else pd.DataFrame()
        )
    except Exception:
        return {}

    processed: Dict[str, pd.DataFrame] = {}
    now_brt = pd.Timestamp.now(tz=TIMEZONE_BRT)
    now_ny = pd.Timestamp.now(tz=TIMEZONE_NY)

    for ticker in tickers:
        try:
            is_inverted = ticker in INVERTED_TICKERS
            sign = -1.0 if is_inverted else 1.0

            # --- Dados Diários: Variação Diária e Z-Scores (baseline = 20 pregões anteriores) ---
            daily_change_pct = np.nan
            z_ret, z_amp = np.nan, np.nan
            df_d = _extract_ticker_df(raw_daily, ticker, len(tickers))
            if not df_d.empty and "Close" in df_d.columns:
                df_d = df_d.dropna(subset=["Close"])
                pct_series = df_d["Close"].pct_change() * 100.0
                if len(pct_series.dropna()) >= 1:
                    daily_change_pct = float(pct_series.dropna().iloc[-1])
                z_ret = zscore_last(pct_series * sign)
                if {"High", "Low"}.issubset(df_d.columns):
                    r_amp = log_range_return(df_d["High"], df_d["Low"])
                    z_amp = zscore_last(r_amp, Z_WINDOW)

            # --- Intraday 5m: Preço vs SMA(20) ---
            above_sma20_5m = np.nan
            df_5m = _extract_ticker_df(raw_intraday_5m, ticker, len(tickers))
            if not df_5m.empty and "Close" in df_5m.columns:
                df_5m = df_5m.dropna(subset=["Close"]).copy()
                if not df_5m.empty:
                    df_5m = _normalize_tz(df_5m)
                    if closed_only:
                        df_5m = df_5m[df_5m.index <= now_brt - timedelta(minutes=5)]
                    if len(df_5m) >= SMA_5M_PERIOD:
                        sma20_5m = df_5m["Close"].rolling(window=SMA_5M_PERIOD).mean().iloc[-1]
                        last_close_5m = df_5m["Close"].iloc[-1]
                        if pd.notna(sma20_5m) and pd.notna(last_close_5m):
                            raw_above = bool(last_close_5m > sma20_5m)
                            above_sma20_5m = (not raw_above) if is_inverted else raw_above

            # --- Intraday 1m: VWAP Ancorada na Abertura RTH (09:30 ET) ---
            df_1m = _extract_ticker_df(raw_intraday_1m, ticker, len(vwap_tickers))
            vwap_rth, above_vwap_rth = calculate_rth_anchored_vwap(
                ticker, df_1m, now_ny=now_ny, closed_only=closed_only, is_inverted=is_inverted
            )

            # --- Intraday 15m ---
            df = _extract_ticker_df(raw_intraday_15m, ticker, len(tickers))
            if df.empty or "Close" not in df.columns:
                continue
            df = df.dropna(subset=["Close"]).copy()
            if df.empty:
                continue

            df = _normalize_tz(df)

            if closed_only:
                df = df[df.index <= now_brt - timedelta(minutes=15)]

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
            df["Above_SMA20_5m"] = above_sma20_5m
            df["VWAP_RTH"] = vwap_rth
            df["Above_VWAP_RTH"] = above_vwap_rth
            df["Z_Score_20d"] = z_ret
            df["Z_Score_Amp_20d"] = z_amp
            processed[ticker] = df
        except Exception:
            continue

    return processed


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
    fig = make_subplots(
        rows=nrows, cols=ncols,
        subplot_titles=[chart_title(t, data_map[t]) for t in tickers],
        vertical_spacing=0.2 / nrows, horizontal_spacing=0.05,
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
# Dashboard
# ----------------------------------------------------------------------------
def render_dashboard(rsi_len, ma_len, include_extended, closed_only, candles_chart, ncols) -> None:
    with st.spinner("Atualizando cotações..."):
        data_map = fetch_and_process_data(
            tuple(TICKERS), int(rsi_len), int(ma_len), include_extended, closed_only
        )

    if not data_map:
        st.error("Não foi possível obter dados do Yahoo Finance no momento. Tente novamente em instantes.")
        return

    rows = []
    acima_count = 0
    sma5m_above_count = 0
    sma5m_below_count = 0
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

        above_5m = last["Above_SMA20_5m"]
        if pd.notna(above_5m):
            if bool(above_5m):
                sma5m_above_count += 1
                sma5m_status = "ACIMA"
            else:
                sma5m_below_count += 1
                sma5m_status = "ABAIXO"
        else:
            sma5m_status = "-"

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
        if pd.notna(z_val):
            z_pos += z_val > 0
            z_neg += z_val < 0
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
            "SMA 20 (5m)": sma5m_status,
            "Z-Score (20d)": z_val,
            "Z-Score Amp (20d)": z_amp,
            "Status 15m": "ACIMA DA MÉDIA" if is_above else "ABAIXO DA MÉDIA",
            "Sinal Último Candle": evento,
        })

    summary_df = pd.DataFrame(rows)
    total = len(summary_df)
    total_5m = sma5m_above_count + sma5m_below_count
    total_vwap = vwap_above_count + vwap_below_count

    below_15m = total - acima_count
    pct_15m = (acima_count / total * 100.0) if total else 0.0
    pct_5m = (sma5m_above_count / total_5m * 100.0) if total_5m else 0.0
    pct_vwap = (vwap_above_count / total_vwap * 100.0) if total_vwap else 0.0

    bull_votes = sum([
        acima_count > below_15m,
        sma5m_above_count > sma5m_below_count,
        vwap_above_count > vwap_below_count,
        z_pos > z_neg,
    ])
    if bull_votes >= 3:
        regime_txt, regime_color = "VIÉS DE ALTA (CONSENSO)", UP
    elif bull_votes <= 1:
        regime_txt, regime_color = "VIÉS DE BAIXA (CONSENSO)", DOWN
    else:
        regime_txt, regime_color = "VIÉS MISTO / TRANSIÇÃO", AMBER

    now_str = datetime.now(TIMEZONE_BRT).strftime("%H:%M:%S")
    st.markdown(
        f"""
        <div class="macro-banner">
            <div>
                <span class="macro-title">VIÉS MACRO 15M</span>
                <span style="margin-left: 0.75rem; color: {regime_color}; font-weight: 700; font-size: 0.88rem;">
                    ● {regime_txt}
                </span>
            </div>
            <div class="macro-meta">Atualizado (BRT): <b>{now_str}</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    row1_c1, row1_c2, row1_c3 = st.columns(3)
    row1_c1.metric(
        "15m · RSI vs Média",
        f"{acima_count} de {total} acima",
        delta=f"{pct_15m:.1f}% alta · {below_15m} abaixo",
        delta_color="normal" if acima_count >= below_15m else "inverse",
    )
    row1_c2.metric(
        "5m · Preço vs SMA 20",
        f"{sma5m_above_count} de {total_5m} acima",
        delta=f"{pct_5m:.1f}% alta · {sma5m_below_count} abaixo",
        delta_color="normal" if sma5m_above_count >= sma5m_below_count else "inverse",
    )
    row1_c3.metric(
        "1m · VWAP RTH (09:30 ET)",
        f"{vwap_above_count} de {total_vwap} acima",
        delta=f"{pct_vwap:.1f}% alta · {vwap_below_count} abaixo",
        delta_color="normal" if vwap_above_count >= vwap_below_count else "inverse",
    )

    z_total = z_pos + z_neg
    z_pct_pos = (z_pos / z_total * 100.0) if z_total else 0.0
    z_delta = z_pos - z_neg

    row2_c1, row2_c2, row2_c3 = st.columns(3)
    row2_c1.metric(
        "Dominância Z-Score (20d)",
        f"POS {z_pos} vs NEG {z_neg}",
        delta=f"Saldo {z_delta:+d} ({z_pct_pos:.1f}% POS)",
        delta_color="normal" if z_delta >= 0 else "inverse",
    )
    row2_c2.metric(
        "Abaixo Média RSI (15m)",
        f"{below_15m} de {total}",
        delta=f"{100.0 - pct_15m:.1f}% do universo",
        delta_color="off",
    )
    row2_c3.metric(
        "Abaixo VWAP RTH (1m)",
        f"{vwap_below_count} de {total_vwap}",
        delta=f"{100.0 - pct_vwap:.1f}% elegíveis",
        delta_color="off",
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

    styled = (
        summary_df.style
        .map(hl_status, subset=["Status 15m", "SMA 20 (5m)", "Status VWAP"])
        .map(hl_daily, subset=["Var. Dia (%)"])
        .map(hl_event, subset=["Sinal Último Candle"])
        .map(hl_z, subset=["Z-Score (20d)", "Z-Score Amp (20d)"])
        .format({
            "Var. Dia (%)": "{:+.2f}%",
            rsi_col: "{:.2f}",
            ma_col: "{:.2f}",
            "Spread (RSI - MA)": "{:+.2f}",
            "Z-Score (20d)": "{:+.2f}",
            "Z-Score Amp (20d)": "{:+.2f}",
        }, na_rep="-")
    )
    stretch(st.dataframe, styled, hide_index=True)
    st.caption(
        "VWAP RTH (1m) ancorada em 09:30 ET calculada apenas para ETFs e Ações com volume positivo "
        "(Forex, índices e ativos sem volume confiável exibem '-'). "
        "VIX e DXY usam leitura invertida nos demais indicadores de viés. "
        "Z-Score Amp = z-score do retorno logarítmico da amplitude diária contra os 20 pregões anteriores."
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


def main() -> None:
    with st.sidebar:
        st.header("Parâmetros")
        rsi_len = st.number_input("Período RSI", min_value=2, max_value=50, value=RSI_PERIOD)
        ma_len = st.number_input("Média Móvel no RSI (SMA)", min_value=2, max_value=50, value=RSI_MA_PERIOD)
        include_extended = st.checkbox("Incluir Pré / After-Market", value=False)
        closed_only = st.checkbox("Somente candles fechados (sem repaint)", value=True)
        auto_refresh = st.checkbox("Auto-atualizar (30s)", value=True)
        candles_chart = st.slider("Candles visíveis no gráfico", min_value=30, max_value=150, value=78)
        ncols = st.slider("Colunas de gráficos", min_value=2, max_value=4, value=3)

        if stretch(st.button, "Atualizar Agora"):
            st.cache_data.clear()

    args = (int(rsi_len), int(ma_len), include_extended, closed_only, candles_chart, ncols)

    if auto_refresh:
        @st.fragment(run_every=30)
        def auto_updating_view():
            render_dashboard(*args)

        auto_updating_view()
    else:
        render_dashboard(*args)


if __name__ == "__main__":
    main()
