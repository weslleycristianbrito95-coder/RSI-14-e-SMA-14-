"""
Viés Macro 15M — RSI vs SMA, Risk Sentiment Score (RSS), BOP/RSI 5m e GEX intradiário.

Abas:
  1. Viés Macro 15M : RSI(14) vs SMA(20) em 15m, EMA8 30m, VWAP RTH 1m, Z-Scores, RSS_t,
                      BOP(14) 5m, RSI(14) 5m, EMA20 do BOP 5m e EMA20 do RSI 15m.
  2. GEX            : Gamma Exposure por volume/OI (Call Wall, Put Wall, Zero Gamma).

Placar estatístico (cards, placar 0-100 e RSS): considera SOMENTE ativos "ao vivo",
isto é, cuja última barra de 1 minuto do Yahoo tem no máximo MAX_DATA_DELAY_MIN de atraso.
Ativos com mercado fechado (ou feed atrasado) continuam na tabela/gráficos, mas ficam fora do placar.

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
        "^GSPC", "^DJI", "^NDX",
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

# Ativos fora do card de Z-Score. IEF e SHY ENTRAM no card, com leitura invertida
# (z de preço > 0 = bonds sobem = risk-off, logo contam como negativo).
Z_CARD_EXCLUDED = {"^VIX", "DX-Y.NYB"}

LABELS = {
    "^GSPC": "US500",
    "^DJI": "US30",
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

RSI_PERIOD = 14
RSI_MA_PERIOD = 20
EMA_30M_PERIOD = 8
BOP_PERIOD = 14
RSI_5M_PERIOD = 14
EMA_IND_PERIOD = 20   # EMA sobre o BOP (5m) e sobre o RSI (15m)
Z_WINDOW = 20
RTH_OPEN_ET = time(9, 30)
RTH_CLOSE_ET = time(16, 0)
MACRO_REFRESH_S = 30
GEX_REFRESH_S = 60

# Atraso máximo (min) da última barra de 1m para o ativo entrar no placar estatístico
MAX_DATA_DELAY_MIN = 1.0
BAR_DURATION_S = 60.0  # uma barra rotulada 10:00 só fecha às 10:01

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


def hl_live(v):
    if v == "SIM":
        return f"color: {UP}; font-weight: bold;"
    if v == "NÃO":
        return f"color: {DOWN}; font-weight: bold;"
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


def calculate_bop(df: pd.DataFrame, period: int = BOP_PERIOD) -> pd.Series:
    """BOP = (Close - Open) / (High - Low), suavizado por SMA(period). Range <= 0 => 0.
    Hipótese de definição: não há convenção única (algumas plataformas usam o BOP bruto)."""
    rng = (df["High"] - df["Low"]).astype(float)
    zero_rng = rng <= 0
    raw = ((df["Close"] - df["Open"]).astype(float) / rng.where(~zero_rng)).where(~zero_rng, 0.0)
    return raw.rolling(period, min_periods=period).mean()


def compute_5m_metrics(
    df_5m: pd.DataFrame, now_brt: pd.Timestamp, closed_only: bool, sign: float
) -> Tuple[float, float, float]:
    """Retorna (BOP14, EMA20 do BOP14, RSI14) do último candle de 5m.
    sign = -1 aplica a leitura invertida (VIX, DXY, IEF, SHY)."""
    nan3 = (np.nan, np.nan, np.nan)
    need = ["Open", "High", "Low", "Close"]
    if df_5m.empty or not set(need).issubset(df_5m.columns):
        return nan3
    d = df_5m.dropna(subset=need).copy()
    if d.empty:
        return nan3
    d = _normalize_tz(d, TIMEZONE_BRT)
    if closed_only:
        d = d[d.index < now_brt.floor("5min")]
    if d.empty:
        return nan3

    bop = calculate_bop(d, BOP_PERIOD) * sign
    bop_ema = bop.ewm(span=EMA_IND_PERIOD, adjust=False, min_periods=EMA_IND_PERIOD).mean()
    rsi5 = calculate_rsi_wilder(d["Close"], RSI_5M_PERIOD)
    if sign < 0:
        rsi5 = 100.0 - rsi5
    return float(bop.iloc[-1]), float(bop_ema.iloc[-1]), float(rsi5.iloc[-1])


def _vs(a, b) -> str:
    """'ACIMA' / 'ABAIXO' de a em relação a b; '-' se faltar dado ou houver empate."""
    if pd.isna(a) or pd.isna(b) or a == b:
        return "-"
    return "ACIMA" if a > b else "ABAIXO"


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


def data_age_seconds(last_ts, now_utc: pd.Timestamp) -> float:
    """Idade (s) da última barra de 1m, medida a partir do INÍCIO da barra. NaN se não há dado."""
    if last_ts is None or pd.isna(last_ts):
        return np.nan
    return max(0.0, float((now_utc - last_ts).total_seconds()))


def is_live(age_s: float, max_delay_min: float) -> bool:
    """Ativo ao vivo = última barra de 1m com no máximo `max_delay_min` de atraso
    (+ a duração da própria barra, pois ela só fecha 60 s após o rótulo)."""
    return bool(np.isfinite(age_s) and age_s <= max_delay_min * 60.0 + BAR_DURATION_S)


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
    # O pregão regular termina às 16:00 (última barra de 1m é 15:59).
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

    # Exclui a barra rotulada 16:00 (já é após o fechamento regular).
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


def _last_bar_utc(df_1m: pd.DataFrame):
    """Timestamp (UTC) do início da última barra de 1m com Close válido; NaT se não houver."""
    if df_1m is None or df_1m.empty or "Close" not in df_1m.columns:
        return pd.NaT
    d1 = df_1m.dropna(subset=["Close"])
    if d1.empty:
        return pd.NaT
    t_last = d1.index[-1]
    if t_last.tzinfo is None:
        return t_last.tz_localize("UTC")
    return t_last.tz_convert("UTC")


@st.cache_data(ttl=25, show_spinner=False)
def fetch_and_process_data(
    tickers: Tuple[str, ...],
    rsi_len: int,
    ma_len: int,
    include_extended: bool,
    closed_only: bool,
) -> Dict[str, pd.DataFrame]:
    raw_daily = _safe_download(list(tickers), period="60d", interval="1d")
    raw_intraday_15m = _safe_download(list(tickers), period="10d", interval="15m", prepost=include_extended)
    raw_intraday_30m = _safe_download(list(tickers), period="10d", interval="30m", prepost=include_extended)
    raw_intraday_5m = _safe_download(list(tickers), period="5d", interval="5m", prepost=include_extended)
    # 1m para TODOS os ativos: serve à VWAP (que já filtra RTH internamente) e à checagem de atraso.
    raw_intraday_1m = _safe_download(list(tickers), period="2d", interval="1m", prepost=include_extended)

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
            z_rets_closed, z_close_d1, z_ref_close = None, np.nan, np.nan
            df_d = _extract_ticker_df(raw_daily, ticker, len(tickers))
            if not df_d.empty and "Close" in df_d.columns:
                df_d = df_d.dropna(subset=["Close"]).copy()
                pct_live = df_d["Close"].pct_change() * 100.0
                if len(pct_live.dropna()) >= 1:
                    daily_change_pct = float(pct_live.dropna().iloc[-1])

                # A data da barra diária é tratada como data de calendário, sem converter
                # um índice naive de UTC para NY (o que deslocava a barra para o dia anterior
                # e deixava o pregão parcial de hoje entrar no Z-Score).
                df_z = df_d
                if closed_only:
                    idx = df_d.index
                    if idx.tz is not None:
                        idx = idx.tz_convert(TIMEZONE_NY)
                    session_dates = idx.tz_localize(None).normalize()
                    today_ny = now_ny.tz_localize(None).normalize()
                    df_z = df_d[session_dates < today_ny]

                # Z-Score de posição (sem média): onde o preço está em relação à distribuição
                # dos 20 retornos diários terminados ONTEM (barras estritamente anteriores a hoje).
                #   z = (P_agora / Close[D-2] - 1) / sigma_20d(retornos até D-1, ddof=1)
                # Se ontem fechou em +2σ, hoje abre ~+2σ (mesma referência e mesmo σ).
                idx_p = df_d.index
                if idx_p.tz is not None:
                    idx_p = idx_p.tz_convert(TIMEZONE_NY)
                prev_mask = idx_p.tz_localize(None).normalize() < now_ny.tz_localize(None).normalize()
                closes_prev = df_d.loc[prev_mask, "Close"].astype(float)
                rets_prev = closes_prev.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
                # σ ao vivo: 19 retornos diários fechados (até D-1) + retorno parcial de hoje
                # (preço atual / Close[D-1] - 1), formando a janela de 20 observações.
                if len(rets_prev) >= Z_WINDOW - 1 and len(closes_prev) >= 2:
                    z_rets_closed = rets_prev.iloc[-(Z_WINDOW - 1):].to_numpy(dtype=float)
                    z_close_d1 = float(closes_prev.iloc[-1])
                    z_ref_close = float(closes_prev.iloc[-2])  # Close[D-2]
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

            df_1m = _extract_ticker_df(raw_intraday_1m, ticker, len(tickers))
            last_1m_ts = _last_bar_utc(df_1m)
            vwap_rth, above_vwap_rth = calculate_rth_anchored_vwap(
                ticker, df_1m, now_ny=now_ny, closed_only=closed_only, is_inverted=is_inverted
            )

            # BOP(14), EMA20 do BOP e RSI(14) em 5m (com leitura invertida p/ VIX, DXY, IEF, SHY)
            df_5m = _extract_ticker_df(raw_intraday_5m, ticker, len(tickers))
            bop_5m, bop_ema_5m, rsi_5m = compute_5m_metrics(df_5m, now_brt, closed_only, sign)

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
            # EMA(20) do RSI em 15m (o rsi já vem invertido quando sign < 0)
            df["RSI_EMA"] = rsi.ewm(span=EMA_IND_PERIOD, adjust=False, min_periods=EMA_IND_PERIOD).mean()
            df = df.dropna(subset=["RSI", "RSI_MA"])
            if len(df) < 2:
                continue

            if (
                z_rets_closed is not None
                and np.isfinite(z_close_d1) and z_close_d1 > 0
                and np.isfinite(z_ref_close) and z_ref_close > 0
            ):
                p_now = float(df["Close"].iloc[-1])
                r_today = p_now / z_close_d1 - 1.0                      # retorno parcial de hoje
                sample = np.append(z_rets_closed, r_today)              # 19 fechados + hoje = 20
                sd_live = float(np.std(sample, ddof=1))
                if np.isfinite(sd_live) and sd_live > 0:
                    z_raw = (p_now / z_ref_close - 1.0) / sd_live       # numerador: vs Close[D-2]
                    z_ret = z_raw  # NÃO invertido na tabela (VIX, DXY, IEF, SHY incluídos)

            df["Spread"] = df["RSI"] - df["RSI_MA"]
            df["Acima_Media"] = df["RSI"] > df["RSI_MA"]
            df["Daily_Change_Pct"] = daily_change_pct
            df["Above_EMA8_30m"] = above_ema8_30m
            df["VWAP_RTH"] = vwap_rth
            df["Above_VWAP_RTH"] = above_vwap_rth
            df["Z_Raw_20d"] = z_raw
            df["Z_Score_20d"] = z_ret
            df["Z_Score_Amp_20d"] = z_amp
            df["Last_1m_UTC"] = last_1m_ts
            df["BOP_5m"] = bop_5m
            df["BOP_EMA_5m"] = bop_ema_5m
            df["RSI_5m"] = rsi_5m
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
    new_counts: Dict[str, List[int]],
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
        _breadth_card(
            "Z-Score retorno · 20d", "z direcional (IEF/SHY invertidos)",
            z_pos, z_neg, "Positivos", "Negativos",
        ),
        unsafe_allow_html=True,
    )

    # Cards de BOP / RSI (não entram no placar 0-100 nem no RSS)
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    n1, n2, n3, n4 = st.columns(4)
    cards = [
        (n1, "BOP(14) vs 0 · 5m", "BOP acima / abaixo de zero", "bop0"),
        (n2, "RSI(14) vs 50 · 5m", "RSI acima / abaixo de 50", "rsi50"),
        (n3, "BOP(14) vs EMA 20 · 5m", "BOP acima / abaixo da sua EMA", "bop_ema"),
        (n4, "RSI(14) vs EMA 20 · 15m", "RSI acima / abaixo da sua EMA", "rsi_ema"),
    ]
    for col, title, sub, key in cards:
        up, down = new_counts[key]
        col.markdown(
            _breadth_card(title, sub, up, down, "Positivos", "Negativos"),
            unsafe_allow_html=True,
        )


# ----------------------------------------------------------------------------
# Gráficos RSI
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
# Aba 1 — Dashboard Viés Macro
# ----------------------------------------------------------------------------
def render_dashboard(
    rsi_len: int,
    ma_len: int,
    include_extended: bool,
    closed_only: bool,
    candles_chart: int,
    ncols: int,
    rss_weights: Dict[str, float],
    max_delay: float,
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
    live_total = 0
    new_counts = {k: [0, 0] for k in ("bop0", "rsi50", "bop_ema", "rsi_ema")}
    now_utc = pd.Timestamp.now(tz="UTC")
    rsi_col, ma_col = f"RSI ({rsi_len})", f"Média RSI ({ma_len})"

    for ticker in TICKERS:
        df = data_map.get(ticker)
        if df is None:
            continue
        last, prev = df.iloc[-1], df.iloc[-2]

        # Atraso da última barra de 1m -> só ativos "ao vivo" entram no placar estatístico.
        age_s = data_age_seconds(last["Last_1m_UTC"], now_utc)
        live = is_live(age_s, max_delay)
        live_total += int(live)

        is_above, was_above = bool(last["Acima_Media"]), bool(prev["Acima_Media"])
        acima_count += int(is_above and live)

        above_30m = last["Above_EMA8_30m"]
        if pd.notna(above_30m):
            if live:
                if bool(above_30m):
                    ema30m_above_count += 1
                else:
                    ema30m_below_count += 1
            ema30m_status = "ACIMA" if bool(above_30m) else "ABAIXO"
        else:
            ema30m_status = "-"

        vwap_val = float(last["VWAP_RTH"]) if pd.notna(last["VWAP_RTH"]) else np.nan
        above_vwap = last["Above_VWAP_RTH"]
        if pd.notna(above_vwap):
            if live:
                if bool(above_vwap):
                    vwap_above_count += 1
                else:
                    vwap_below_count += 1
            vwap_status = "ACIMA" if bool(above_vwap) else "ABAIXO"
        else:
            vwap_status = "-"

        daily_chg = float(last["Daily_Change_Pct"]) if pd.notna(last["Daily_Change_Pct"]) else np.nan

        # BOP(14) / RSI(14) em 5m e EMA20 do RSI em 15m (já com leitura invertida p/ VIX, DXY, IEF, SHY)
        bop5, bop_ema5 = last["BOP_5m"], last["BOP_EMA_5m"]
        rsi5, rsi_ema15 = last["RSI_5m"], last["RSI_EMA"]
        st_bop0 = _vs(bop5, 0.0)
        st_rsi50 = _vs(rsi5, 50.0)
        st_bop_ema = _vs(bop5, bop_ema5)
        st_rsi_ema = _vs(last["RSI"], rsi_ema15)
        for key, stt in (("bop0", st_bop0), ("rsi50", st_rsi50),
                         ("bop_ema", st_bop_ema), ("rsi_ema", st_rsi_ema)):
            if live and stt != "-":
                new_counts[key][0 if stt == "ACIMA" else 1] += 1

        z_val = float(last["Z_Score_20d"]) if pd.notna(last["Z_Score_20d"]) else np.nan
        z_raw_val = float(last["Z_Raw_20d"]) if pd.notna(last["Z_Raw_20d"]) else np.nan
        # Card de Z-Score: exclui VIX e DXY. IEF e SHY entram com leitura invertida
        # (z de preço > 0 = bonds sobem = risk-off, logo contam como negativo).
        if live and pd.notna(z_val) and ticker not in Z_CARD_EXCLUDED:
            z_dir = -z_val if ticker in INVERTED_TICKERS else z_val
            z_pos += int(z_dir > 0)
            z_neg += int(z_dir < 0)
        if live and pd.notna(z_raw_val):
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
            "Ao vivo": "SIM" if live else "NÃO",
            "Atraso 1m (s)": age_s,
            "Último Candle (BRT)": df.index[-1].strftime("%d/%m %H:%M"),
            "Preço": fmt_price(ticker, float(last["Close"])),
            "VWAP RTH (1m)": fmt_price(ticker, vwap_val),
            "Status VWAP": vwap_status,
            "Var. Dia (%)": daily_chg,
            rsi_col: float(last["RSI"]),
            ma_col: float(last["RSI_MA"]),
            "Spread (RSI - MA)": float(last["Spread"]),
            "EMA 8 (30m)": ema30m_status,
            "BOP(14) 5m": float(bop5) if pd.notna(bop5) else np.nan,
            "BOP vs 0": st_bop0,
            "RSI(14) 5m": float(rsi5) if pd.notna(rsi5) else np.nan,
            "RSI 5m vs 50": st_rsi50,
            "BOP vs EMA20 (5m)": st_bop_ema,
            "RSI vs EMA20 (15m)": st_rsi_ema,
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
        int(acima_count), int(live_total),
        int(ema30m_above_count), int(ema30m_below_count),
        int(vwap_above_count), int(vwap_below_count),
        int(z_pos), int(z_neg),
        rss_val, rss_regime, rss_color,
        rss_eq_val, rss_eq_regime, rss_eq_color,
        new_counts,
    )
    st.caption(
        f"Placar e RSS usam apenas ativos ao vivo (última barra de 1m com ≤ {max_delay:g} min de atraso): "
        f"{live_total} de {total} ativos no momento. "
        "Os cards de BOP/RSI (5m) e EMA20 do RSI (15m) também contam só ativos ao vivo, "
        "mas não entram no placar 0–100 nem no RSS."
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

    styled = _style_map(
        summary_df.style, hl_status,
        ["Status 15m", "EMA 8 (30m)", "Status VWAP",
         "BOP vs 0", "RSI 5m vs 50", "BOP vs EMA20 (5m)", "RSI vs EMA20 (15m)"],
    )
    styled = _style_map(styled, hl_sign, ["Var. Dia (%)"])
    styled = _style_map(styled, hl_event, ["Sinal Último Candle"])
    styled = _style_map(styled, hl_z, ["Z-Score (20d)", "Z-Score Amp (20d)"])
    styled = _style_map(styled, hl_live, ["Ao vivo"])
    styled = styled.format({
        "Atraso 1m (s)": "{:.0f}",
        "Var. Dia (%)": "{:+.2f}%",
        rsi_col: "{:.2f}",
        ma_col: "{:.2f}",
        "Spread (RSI - MA)": "{:+.2f}",
        "BOP(14) 5m": "{:+.3f}",
        "RSI(14) 5m": "{:.2f}",
        "Z-Score (20d)": "{:+.2f}",
        "Z-Score Amp (20d)": "{:+.2f}",
    }, na_rep="-")

    stretch(st.dataframe, styled, hide_index=True)
    st.caption(
        "VWAP RTH (1m) ancorada em 09:30 ET calculada apenas para ETFs e Ações com volume positivo "
        "(Forex, índices e ativos sem volume confiável exibem '-'). "
        "VIX, DXY, IEF e SHY usam leitura invertida no RSI, EMA 8, VWAP, BOP/RSI 5m, EMA20 do RSI e no RSS_t (via s_i), "
        "o Z-Score (20d) é exibido SEM inversão na tabela; no card de Z-Score, IEF e SHY entram com sinal invertido, e VIX e DXY ficam de fora. "
        "Z-Score (20d) = (preço atual ÷ fechamento de D-2 − 1) ÷ σ ao vivo (19 retornos diários fechados + retorno parcial de hoje), sem subtrair média no numerador. "
        "Z-Score Amp = z-score do retorno logarítmico da amplitude diária contra os 20 pregões anteriores"
        + (" (apenas pregões completos)." if closed_only else " (inclui o dia em andamento).")
        + " 'Ao vivo' = idade da última barra de 1m do Yahoo dentro do limite da sidebar; "
        "ativos fechados ou com feed atrasado aparecem na tabela, mas não entram no placar. "
        "BOP(14) = SMA(14) de (Close − Open) ÷ (High − Low) em candles de 5m (barra com High = Low conta como 0). "
        "EMA20 do BOP é calculada sobre o BOP(14) em 5m; EMA20 do RSI é calculada sobre o RSI(14) em 15m."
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


# ----------------------------------------------------------------------------
# Aba 2 — GEX
# ----------------------------------------------------------------------------
@st.cache_data(ttl=GEX_REFRESH_S - 5, show_spinner=False)
def load_gex(
    symbols: Tuple[str, ...],
    max_expirations: int,
    weight_mode: str,
    window_pct: float,
    rate: float,
) -> Dict[str, dict]:
    return gex.calculate_many(
        list(symbols),
        r=rate,
        max_expirations=max_expirations,
        weight_mode=weight_mode,
        window_pct=window_pct,
    )


def _fmt_level(v: float) -> str:
    return f"{v:,.2f}" if np.isfinite(v) else "-"


def build_gex_figure(results: Dict[str, dict], ncols: int = 2) -> go.Figure:
    items = [(s, r) for s, r in results.items() if not r["by_strike"].empty]
    nrows = int(np.ceil(len(items) / ncols))

    def title(sym: str, r: dict) -> str:
        return (
            f"<b>{sym}</b> · Spot {r['spot']:,.2f} · CW {_fmt_level(r['call_wall'])} · "
            f"PW {_fmt_level(r['put_wall'])} · ZG {_fmt_level(r['zero_gamma'])}"
        )

    fig = make_subplots(
        rows=nrows, cols=ncols,
        subplot_titles=[title(s, r) for s, r in items],
        vertical_spacing=0.14 if nrows > 1 else 0.1, horizontal_spacing=0.07,
    )
    for i, (sym, r) in enumerate(items):
        row, col = i // ncols + 1, i % ncols + 1
        bs = r["by_strike"]
        strikes = bs.index.to_numpy(dtype=float)
        width = float(np.median(np.diff(strikes))) * 0.8 if len(strikes) > 1 else 1.0

        fig.add_trace(go.Bar(
            x=strikes, y=bs["call"] / 1e6, width=width, marker_color=UP, name="Calls",
            hovertemplate="Strike %{x:,.2f}<br>Calls %{y:,.1f} M<extra></extra>"), row=row, col=col)
        fig.add_trace(go.Bar(
            x=strikes, y=bs["put"] / 1e6, width=width, marker_color=DOWN, name="Puts",
            hovertemplate="Strike %{x:,.2f}<br>Puts %{y:,.1f} M<extra></extra>"), row=row, col=col)

        marks = (
            (r["spot"], "#ffffff", "dash", "Spot"),
            (r["call_wall"], UP, "dashdot", "CW"),
            (r["put_wall"], DOWN, "dashdot", "PW"),
            (r["zero_gamma"], AMBER, "dot", "ZG"),
        )
        for xv, colr, dash, txt in marks:
            if np.isfinite(xv):
                fig.add_vline(
                    x=xv, line_color=colr, line_dash=dash, line_width=1.4,
                    annotation_text=txt, annotation_position="top",
                    annotation_font_size=10, row=row, col=col,
                )
        fig.update_xaxes(tickfont=dict(size=10), showgrid=False, row=row, col=col)
        fig.update_yaxes(
            title_text="GEX (US$ M / 1%)" if col == 1 else None,
            tickfont=dict(size=10), gridcolor="rgba(255,255,255,0.06)", row=row, col=col,
        )

    fig.update_layout(
        height=360 * nrows,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.02)",
        margin=dict(l=10, r=10, t=55, b=10),
        barmode="relative",
        showlegend=False,
        hovermode="x unified",
        font=dict(size=11),
    )
    fig.update_annotations(font_size=11)
    return fig


def render_gex(
    symbols: List[str],
    max_expirations: int,
    weight_label: str,
    window_pct: float,
    rate: float,
) -> None:
    if not symbols:
        st.info("Selecione ao menos um ativo na barra lateral (seção GEX).")
        return

    weight_mode = gex.WEIGHT_VOLUME if weight_label.startswith("Volume") else gex.WEIGHT_OI
    with st.spinner("Calculando GEX (cadeia de opções)..."):
        results = load_gex(tuple(symbols), int(max_expirations), weight_mode, float(window_pct), float(rate))

    rows = []
    for sym, r in results.items():
        spot, zg = r["spot"], r["zero_gamma"]
        if r["error"] and r["by_strike"].empty:
            continue
        exps = r["expirations"]
        rows.append({
            "Ativo": sym,
            "Spot": spot,
            "Vencimentos": exps[0] if len(exps) == 1 else f"{exps[0]} → {exps[-1]}",
            "Contratos": r["n_contracts"],
            "GEX Total ($M)": r["gex_total"] / 1e6,
            "Regime": gex.gex_regime(r["gex_total"]),
            "Call Wall": r["call_wall"],
            "Put Wall": r["put_wall"],
            "Zero Gamma": zg,
            "Spot vs ZG": ("ACIMA" if spot > zg else "ABAIXO") if np.isfinite(zg) else "-",
        })

    errors = [f"{s}: {r['error']}" for s, r in results.items() if r["error"]]
    if not rows:
        st.warning("Sem dados de GEX no momento. " + (" | ".join(errors) if errors else ""))
        return

    table = pd.DataFrame(rows)
    styled = _style_map(table.style, hl_status, ["Spot vs ZG"])
    styled = _style_map(styled, hl_sign, ["GEX Total ($M)"])
    styled = styled.format({
        "Spot": "{:,.2f}", "Contratos": "{:,}", "GEX Total ($M)": "{:+,.1f}",
        "Call Wall": "{:,.1f}", "Put Wall": "{:,.1f}", "Zero Gamma": "{:,.2f}",
    }, na_rep="-")
    stretch(st.dataframe, styled, hide_index=True)

    stretch(
        st.plotly_chart, build_gex_figure(results), key="chart_gex",
        config={"displayModeBar": False},
    )

    if errors:
        st.caption("Avisos: " + " | ".join(errors))

    frames = [
        r["by_strike"].reset_index().assign(ticker=sym)
        for sym, r in results.items() if not r["by_strike"].empty
    ]
    if frames:
        st.download_button(
            "Baixar GEX por strike (CSV)",
            data=pd.concat(frames, ignore_index=True).to_csv(index=False).encode("utf-8"),
            file_name=f"gex_{datetime.now(TIMEZONE_NY):%Y%m%d_%H%M}.csv",
            mime="text/csv",
        )

    st.caption(
        f"GEX = ±Gamma(BSM) × {'Volume' if weight_mode == gex.WEIGHT_VOLUME else 'Open Interest'} × 100 × S² × 0,01 "
        "(US$ por 1% de movimento; calls +, puts −). CW/PW = strike de maior GEX de calls / puts; "
        "ZG = spot em que o GEX líquido muda de sinal. Vencimentos já encerrados (após 16:00 ET) são ignorados. "
        "É um proxy: não mede o posicionamento real dos dealers, e os dados do Yahoo têm atraso."
    )


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def _fragment(fn, every):
    """Fragmento com auto-refresh opcional (every=None => só reroda por interação)."""
    return st.fragment(run_every=every)(fn)


def main() -> None:
    st.title("VIÉS MACRO 15M")

    with st.sidebar:
        st.header("Parâmetros")
        rsi_len = st.number_input("Período RSI", min_value=2, max_value=50, value=RSI_PERIOD)
        ma_len = st.number_input("Média Móvel no RSI (SMA)", min_value=2, max_value=50, value=RSI_MA_PERIOD)
        include_extended = st.checkbox("Incluir Pré / After-Market", value=False)
        closed_only = st.checkbox("Somente candles fechados (sem repaint)", value=True)
        max_delay = st.number_input(
            "Atraso máx. p/ placar (min)", min_value=0.0, max_value=15.0,
            value=MAX_DATA_DELAY_MIN, step=0.5,
            help="Ativos cuja última barra de 1m tem mais atraso que isso (ou mercado fechado) ficam fora do placar.",
        )
        auto_refresh = st.checkbox(f"Auto-atualizar ({MACRO_REFRESH_S}s)", value=True)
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
            for key_t in DEFAULT_RSS_WEIGHTS:  # todos os ativos com peso padrão (inclui SPY e QQQ)
                rss_weights[key_t] = st.number_input(
                    f"Peso {label(key_t)}",
                    min_value=0.0,
                    max_value=5.0,
                    step=0.25,
                    value=float(DEFAULT_RSS_WEIGHTS[key_t]),
                    key=f"w_{key_t}",
                )

        st.header("GEX")
        gex_symbols = st.multiselect("Ativos", GEX_UNIVERSE, default=GEX_DEFAULT)
        gex_exp = st.slider("Vencimentos (1 = 0DTE / mais próximo)", min_value=1, max_value=6, value=1)
        gex_weight = st.radio("Ponderação", ["Volume intradiário", "Open Interest"], index=0)
        gex_window = st.slider("Janela de strikes (± % do spot)", min_value=3, max_value=20, value=10)
        gex_rate = st.number_input("Taxa livre de risco (% a.a.)", 0.0, 15.0, gex.DEFAULT_RATE * 100, step=0.25) / 100.0
        gex_auto = st.checkbox(f"Auto-atualizar GEX ({GEX_REFRESH_S}s)", value=False)

        if stretch(st.button, "Atualizar Agora"):
            st.cache_data.clear()

    macro_args = (
        int(rsi_len), int(ma_len), include_extended, closed_only,
        candles_chart, ncols, rss_weights, float(max_delay),
    )
    gex_args = (gex_symbols, int(gex_exp), gex_weight, gex_window / 100.0, float(gex_rate))

    tab_macro, tab_gex = st.tabs(["📊 Viés Macro 15M", "🧲 GEX"])
    with tab_macro:
        _fragment(lambda: render_dashboard(*macro_args), MACRO_REFRESH_S if auto_refresh else None)()
    with tab_gex:
        _fragment(lambda: render_gex(*gex_args), GEX_REFRESH_S if gex_auto else None)()


if __name__ == "__main__":
    main()"""
Viés Macro 15M — RSI vs SMA, Risk Sentiment Score (RSS), BOP/RSI 5m e GEX intradiário.

Abas:
  1. Viés Macro 15M : RSI(14) vs SMA(20) em 15m, EMA8 30m, VWAP RTH 1m, Z-Scores, RSS_t,
                      BOP(14) 5m, RSI(14) 5m, EMA20 do BOP 5m e EMA20 do RSI 15m.
  2. GEX            : Gamma Exposure por volume/OI (Call Wall, Put Wall, Zero Gamma).

Placar estatístico (cards, placar 0-100 e RSS): considera SOMENTE ativos "ao vivo",
isto é, cuja última barra de 1 minuto do Yahoo tem no máximo MAX_DATA_DELAY_MIN de atraso.
Ativos com mercado fechado (ou feed atrasado) continuam na tabela/gráficos, mas ficam fora do placar.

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
        "^GSPC", "^DJI", "^NDX",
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

# Ativos fora do card de Z-Score. IEF e SHY ENTRAM no card, com leitura invertida
# (z de preço > 0 = bonds sobem = risk-off, logo contam como negativo).
Z_CARD_EXCLUDED = {"^VIX", "DX-Y.NYB"}

LABELS = {
    "^GSPC": "US500",
    "^DJI": "US30",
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

RSI_PERIOD = 14
RSI_MA_PERIOD = 20
EMA_30M_PERIOD = 8
BOP_PERIOD = 14
RSI_5M_PERIOD = 14
EMA_IND_PERIOD = 20   # EMA sobre o BOP (5m) e sobre o RSI (15m)
Z_WINDOW = 20
RTH_OPEN_ET = time(9, 30)
RTH_CLOSE_ET = time(16, 0)
MACRO_REFRESH_S = 30
GEX_REFRESH_S = 60

# Atraso máximo (min) da última barra de 1m para o ativo entrar no placar estatístico
MAX_DATA_DELAY_MIN = 1.0
BAR_DURATION_S = 60.0  # uma barra rotulada 10:00 só fecha às 10:01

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


def hl_live(v):
    if v == "SIM":
        return f"color: {UP}; font-weight: bold;"
    if v == "NÃO":
        return f"color: {DOWN}; font-weight: bold;"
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


def calculate_bop(df: pd.DataFrame, period: int = BOP_PERIOD) -> pd.Series:
    """BOP = (Close - Open) / (High - Low), suavizado por SMA(period). Range <= 0 => 0.
    Hipótese de definição: não há convenção única (algumas plataformas usam o BOP bruto)."""
    rng = (df["High"] - df["Low"]).astype(float)
    zero_rng = rng <= 0
    raw = ((df["Close"] - df["Open"]).astype(float) / rng.where(~zero_rng)).where(~zero_rng, 0.0)
    return raw.rolling(period, min_periods=period).mean()


def compute_5m_metrics(
    df_5m: pd.DataFrame, now_brt: pd.Timestamp, closed_only: bool, sign: float
) -> Tuple[float, float, float]:
    """Retorna (BOP14, EMA20 do BOP14, RSI14) do último candle de 5m.
    sign = -1 aplica a leitura invertida (VIX, DXY, IEF, SHY)."""
    nan3 = (np.nan, np.nan, np.nan)
    need = ["Open", "High", "Low", "Close"]
    if df_5m.empty or not set(need).issubset(df_5m.columns):
        return nan3
    d = df_5m.dropna(subset=need).copy()
    if d.empty:
        return nan3
    d = _normalize_tz(d, TIMEZONE_BRT)
    if closed_only:
        d = d[d.index < now_brt.floor("5min")]
    if d.empty:
        return nan3

    bop = calculate_bop(d, BOP_PERIOD) * sign
    bop_ema = bop.ewm(span=EMA_IND_PERIOD, adjust=False, min_periods=EMA_IND_PERIOD).mean()
    rsi5 = calculate_rsi_wilder(d["Close"], RSI_5M_PERIOD)
    if sign < 0:
        rsi5 = 100.0 - rsi5
    return float(bop.iloc[-1]), float(bop_ema.iloc[-1]), float(rsi5.iloc[-1])


def _vs(a, b) -> str:
    """'ACIMA' / 'ABAIXO' de a em relação a b; '-' se faltar dado ou houver empate."""
    if pd.isna(a) or pd.isna(b) or a == b:
        return "-"
    return "ACIMA" if a > b else "ABAIXO"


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


def data_age_seconds(last_ts, now_utc: pd.Timestamp) -> float:
    """Idade (s) da última barra de 1m, medida a partir do INÍCIO da barra. NaN se não há dado."""
    if last_ts is None or pd.isna(last_ts):
        return np.nan
    return max(0.0, float((now_utc - last_ts).total_seconds()))


def is_live(age_s: float, max_delay_min: float) -> bool:
    """Ativo ao vivo = última barra de 1m com no máximo `max_delay_min` de atraso
    (+ a duração da própria barra, pois ela só fecha 60 s após o rótulo)."""
    return bool(np.isfinite(age_s) and age_s <= max_delay_min * 60.0 + BAR_DURATION_S)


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
    # O pregão regular termina às 16:00 (última barra de 1m é 15:59).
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

    # Exclui a barra rotulada 16:00 (já é após o fechamento regular).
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


def _last_bar_utc(df_1m: pd.DataFrame):
    """Timestamp (UTC) do início da última barra de 1m com Close válido; NaT se não houver."""
    if df_1m is None or df_1m.empty or "Close" not in df_1m.columns:
        return pd.NaT
    d1 = df_1m.dropna(subset=["Close"])
    if d1.empty:
        return pd.NaT
    t_last = d1.index[-1]
    if t_last.tzinfo is None:
        return t_last.tz_localize("UTC")
    return t_last.tz_convert("UTC")


@st.cache_data(ttl=25, show_spinner=False)
def fetch_and_process_data(
    tickers: Tuple[str, ...],
    rsi_len: int,
    ma_len: int,
    include_extended: bool,
    closed_only: bool,
) -> Dict[str, pd.DataFrame]:
    raw_daily = _safe_download(list(tickers), period="60d", interval="1d")
    raw_intraday_15m = _safe_download(list(tickers), period="10d", interval="15m", prepost=include_extended)
    raw_intraday_30m = _safe_download(list(tickers), period="10d", interval="30m", prepost=include_extended)
    raw_intraday_5m = _safe_download(list(tickers), period="5d", interval="5m", prepost=include_extended)
    # 1m para TODOS os ativos: serve à VWAP (que já filtra RTH internamente) e à checagem de atraso.
    raw_intraday_1m = _safe_download(list(tickers), period="2d", interval="1m", prepost=include_extended)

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
            z_rets_closed, z_close_d1, z_ref_close = None, np.nan, np.nan
            df_d = _extract_ticker_df(raw_daily, ticker, len(tickers))
            if not df_d.empty and "Close" in df_d.columns:
                df_d = df_d.dropna(subset=["Close"]).copy()
                pct_live = df_d["Close"].pct_change() * 100.0
                if len(pct_live.dropna()) >= 1:
                    daily_change_pct = float(pct_live.dropna().iloc[-1])

                # A data da barra diária é tratada como data de calendário, sem converter
                # um índice naive de UTC para NY (o que deslocava a barra para o dia anterior
                # e deixava o pregão parcial de hoje entrar no Z-Score).
                df_z = df_d
                if closed_only:
                    idx = df_d.index
                    if idx.tz is not None:
                        idx = idx.tz_convert(TIMEZONE_NY)
                    session_dates = idx.tz_localize(None).normalize()
                    today_ny = now_ny.tz_localize(None).normalize()
                    df_z = df_d[session_dates < today_ny]

                # Z-Score de posição (sem média): onde o preço está em relação à distribuição
                # dos 20 retornos diários terminados ONTEM (barras estritamente anteriores a hoje).
                #   z = (P_agora / Close[D-2] - 1) / sigma_20d(retornos até D-1, ddof=1)
                # Se ontem fechou em +2σ, hoje abre ~+2σ (mesma referência e mesmo σ).
                idx_p = df_d.index
                if idx_p.tz is not None:
                    idx_p = idx_p.tz_convert(TIMEZONE_NY)
                prev_mask = idx_p.tz_localize(None).normalize() < now_ny.tz_localize(None).normalize()
                closes_prev = df_d.loc[prev_mask, "Close"].astype(float)
                rets_prev = closes_prev.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
                # σ ao vivo: 19 retornos diários fechados (até D-1) + retorno parcial de hoje
                # (preço atual / Close[D-1] - 1), formando a janela de 20 observações.
                if len(rets_prev) >= Z_WINDOW - 1 and len(closes_prev) >= 2:
                    z_rets_closed = rets_prev.iloc[-(Z_WINDOW - 1):].to_numpy(dtype=float)
                    z_close_d1 = float(closes_prev.iloc[-1])
                    z_ref_close = float(closes_prev.iloc[-2])  # Close[D-2]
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

            df_1m = _extract_ticker_df(raw_intraday_1m, ticker, len(tickers))
            last_1m_ts = _last_bar_utc(df_1m)
            vwap_rth, above_vwap_rth = calculate_rth_anchored_vwap(
                ticker, df_1m, now_ny=now_ny, closed_only=closed_only, is_inverted=is_inverted
            )

            # BOP(14), EMA20 do BOP e RSI(14) em 5m (com leitura invertida p/ VIX, DXY, IEF, SHY)
            df_5m = _extract_ticker_df(raw_intraday_5m, ticker, len(tickers))
            bop_5m, bop_ema_5m, rsi_5m = compute_5m_metrics(df_5m, now_brt, closed_only, sign)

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
            # EMA(20) do RSI em 15m (o rsi já vem invertido quando sign < 0)
            df["RSI_EMA"] = rsi.ewm(span=EMA_IND_PERIOD, adjust=False, min_periods=EMA_IND_PERIOD).mean()
            df = df.dropna(subset=["RSI", "RSI_MA"])
            if len(df) < 2:
                continue

            if (
                z_rets_closed is not None
                and np.isfinite(z_close_d1) and z_close_d1 > 0
                and np.isfinite(z_ref_close) and z_ref_close > 0
            ):
                p_now = float(df["Close"].iloc[-1])
                r_today = p_now / z_close_d1 - 1.0                      # retorno parcial de hoje
                sample = np.append(z_rets_closed, r_today)              # 19 fechados + hoje = 20
                sd_live = float(np.std(sample, ddof=1))
                if np.isfinite(sd_live) and sd_live > 0:
                    z_raw = (p_now / z_ref_close - 1.0) / sd_live       # numerador: vs Close[D-2]
                    z_ret = z_raw  # NÃO invertido na tabela (VIX, DXY, IEF, SHY incluídos)

            df["Spread"] = df["RSI"] - df["RSI_MA"]
            df["Acima_Media"] = df["RSI"] > df["RSI_MA"]
            df["Daily_Change_Pct"] = daily_change_pct
            df["Above_EMA8_30m"] = above_ema8_30m
            df["VWAP_RTH"] = vwap_rth
            df["Above_VWAP_RTH"] = above_vwap_rth
            df["Z_Raw_20d"] = z_raw
            df["Z_Score_20d"] = z_ret
            df["Z_Score_Amp_20d"] = z_amp
            df["Last_1m_UTC"] = last_1m_ts
            df["BOP_5m"] = bop_5m
            df["BOP_EMA_5m"] = bop_ema_5m
            df["RSI_5m"] = rsi_5m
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
    new_counts: Dict[str, List[int]],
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
        _breadth_card(
            "Z-Score retorno · 20d", "z direcional (IEF/SHY invertidos)",
            z_pos, z_neg, "Positivos", "Negativos",
        ),
        unsafe_allow_html=True,
    )

    # Cards de BOP / RSI (não entram no placar 0-100 nem no RSS)
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    n1, n2, n3, n4 = st.columns(4)
    cards = [
        (n1, "BOP(14) vs 0 · 5m", "BOP acima / abaixo de zero", "bop0"),
        (n2, "RSI(14) vs 50 · 5m", "RSI acima / abaixo de 50", "rsi50"),
        (n3, "BOP(14) vs EMA 20 · 5m", "BOP acima / abaixo da sua EMA", "bop_ema"),
        (n4, "RSI(14) vs EMA 20 · 15m", "RSI acima / abaixo da sua EMA", "rsi_ema"),
    ]
    for col, title, sub, key in cards:
        up, down = new_counts[key]
        col.markdown(
            _breadth_card(title, sub, up, down, "Positivos", "Negativos"),
            unsafe_allow_html=True,
        )


# ----------------------------------------------------------------------------
# Gráficos RSI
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
# Aba 1 — Dashboard Viés Macro
# ----------------------------------------------------------------------------
def render_dashboard(
    rsi_len: int,
    ma_len: int,
    include_extended: bool,
    closed_only: bool,
    candles_chart: int,
    ncols: int,
    rss_weights: Dict[str, float],
    max_delay: float,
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
    live_total = 0
    new_counts = {k: [0, 0] for k in ("bop0", "rsi50", "bop_ema", "rsi_ema")}
    now_utc = pd.Timestamp.now(tz="UTC")
    rsi_col, ma_col = f"RSI ({rsi_len})", f"Média RSI ({ma_len})"

    for ticker in TICKERS:
        df = data_map.get(ticker)
        if df is None:
            continue
        last, prev = df.iloc[-1], df.iloc[-2]

        # Atraso da última barra de 1m -> só ativos "ao vivo" entram no placar estatístico.
        age_s = data_age_seconds(last["Last_1m_UTC"], now_utc)
        live = is_live(age_s, max_delay)
        live_total += int(live)

        is_above, was_above = bool(last["Acima_Media"]), bool(prev["Acima_Media"])
        acima_count += int(is_above and live)

        above_30m = last["Above_EMA8_30m"]
        if pd.notna(above_30m):
            if live:
                if bool(above_30m):
                    ema30m_above_count += 1
                else:
                    ema30m_below_count += 1
            ema30m_status = "ACIMA" if bool(above_30m) else "ABAIXO"
        else:
            ema30m_status = "-"

        vwap_val = float(last["VWAP_RTH"]) if pd.notna(last["VWAP_RTH"]) else np.nan
        above_vwap = last["Above_VWAP_RTH"]
        if pd.notna(above_vwap):
            if live:
                if bool(above_vwap):
                    vwap_above_count += 1
                else:
                    vwap_below_count += 1
            vwap_status = "ACIMA" if bool(above_vwap) else "ABAIXO"
        else:
            vwap_status = "-"

        daily_chg = float(last["Daily_Change_Pct"]) if pd.notna(last["Daily_Change_Pct"]) else np.nan

        # BOP(14) / RSI(14) em 5m e EMA20 do RSI em 15m (já com leitura invertida p/ VIX, DXY, IEF, SHY)
        bop5, bop_ema5 = last["BOP_5m"], last["BOP_EMA_5m"]
        rsi5, rsi_ema15 = last["RSI_5m"], last["RSI_EMA"]
        st_bop0 = _vs(bop5, 0.0)
        st_rsi50 = _vs(rsi5, 50.0)
        st_bop_ema = _vs(bop5, bop_ema5)
        st_rsi_ema = _vs(last["RSI"], rsi_ema15)
        for key, stt in (("bop0", st_bop0), ("rsi50", st_rsi50),
                         ("bop_ema", st_bop_ema), ("rsi_ema", st_rsi_ema)):
            if live and stt != "-":
                new_counts[key][0 if stt == "ACIMA" else 1] += 1

        z_val = float(last["Z_Score_20d"]) if pd.notna(last["Z_Score_20d"]) else np.nan
        z_raw_val = float(last["Z_Raw_20d"]) if pd.notna(last["Z_Raw_20d"]) else np.nan
        # Card de Z-Score: exclui VIX e DXY. IEF e SHY entram com leitura invertida
        # (z de preço > 0 = bonds sobem = risk-off, logo contam como negativo).
        if live and pd.notna(z_val) and ticker not in Z_CARD_EXCLUDED:
            z_dir = -z_val if ticker in INVERTED_TICKERS else z_val
            z_pos += int(z_dir > 0)
            z_neg += int(z_dir < 0)
        if live and pd.notna(z_raw_val):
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
            "Ao vivo": "SIM" if live else "NÃO",
            "Atraso 1m (s)": age_s,
            "Último Candle (BRT)": df.index[-1].strftime("%d/%m %H:%M"),
            "Preço": fmt_price(ticker, float(last["Close"])),
            "VWAP RTH (1m)": fmt_price(ticker, vwap_val),
            "Status VWAP": vwap_status,
            "Var. Dia (%)": daily_chg,
            rsi_col: float(last["RSI"]),
            ma_col: float(last["RSI_MA"]),
            "Spread (RSI - MA)": float(last["Spread"]),
            "EMA 8 (30m)": ema30m_status,
            "BOP(14) 5m": float(bop5) if pd.notna(bop5) else np.nan,
            "BOP vs 0": st_bop0,
            "RSI(14) 5m": float(rsi5) if pd.notna(rsi5) else np.nan,
            "RSI 5m vs 50": st_rsi50,
            "BOP vs EMA20 (5m)": st_bop_ema,
            "RSI vs EMA20 (15m)": st_rsi_ema,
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
        int(acima_count), int(live_total),
        int(ema30m_above_count), int(ema30m_below_count),
        int(vwap_above_count), int(vwap_below_count),
        int(z_pos), int(z_neg),
        rss_val, rss_regime, rss_color,
        rss_eq_val, rss_eq_regime, rss_eq_color,
        new_counts,
    )
    st.caption(
        f"Placar e RSS usam apenas ativos ao vivo (última barra de 1m com ≤ {max_delay:g} min de atraso): "
        f"{live_total} de {total} ativos no momento. "
        "Os cards de BOP/RSI (5m) e EMA20 do RSI (15m) também contam só ativos ao vivo, "
        "mas não entram no placar 0–100 nem no RSS."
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

    styled = _style_map(
        summary_df.style, hl_status,
        ["Status 15m", "EMA 8 (30m)", "Status VWAP",
         "BOP vs 0", "RSI 5m vs 50", "BOP vs EMA20 (5m)", "RSI vs EMA20 (15m)"],
    )
    styled = _style_map(styled, hl_sign, ["Var. Dia (%)"])
    styled = _style_map(styled, hl_event, ["Sinal Último Candle"])
    styled = _style_map(styled, hl_z, ["Z-Score (20d)", "Z-Score Amp (20d)"])
    styled = _style_map(styled, hl_live, ["Ao vivo"])
    styled = styled.format({
        "Atraso 1m (s)": "{:.0f}",
        "Var. Dia (%)": "{:+.2f}%",
        rsi_col: "{:.2f}",
        ma_col: "{:.2f}",
        "Spread (RSI - MA)": "{:+.2f}",
        "BOP(14) 5m": "{:+.3f}",
        "RSI(14) 5m": "{:.2f}",
        "Z-Score (20d)": "{:+.2f}",
        "Z-Score Amp (20d)": "{:+.2f}",
    }, na_rep="-")

    stretch(st.dataframe, styled, hide_index=True)
    st.caption(
        "VWAP RTH (1m) ancorada em 09:30 ET calculada apenas para ETFs e Ações com volume positivo "
        "(Forex, índices e ativos sem volume confiável exibem '-'). "
        "VIX, DXY, IEF e SHY usam leitura invertida no RSI, EMA 8, VWAP, BOP/RSI 5m, EMA20 do RSI e no RSS_t (via s_i), "
        "o Z-Score (20d) é exibido SEM inversão na tabela; no card de Z-Score, IEF e SHY entram com sinal invertido, e VIX e DXY ficam de fora. "
        "Z-Score (20d) = (preço atual ÷ fechamento de D-2 − 1) ÷ σ ao vivo (19 retornos diários fechados + retorno parcial de hoje), sem subtrair média no numerador. "
        "Z-Score Amp = z-score do retorno logarítmico da amplitude diária contra os 20 pregões anteriores"
        + (" (apenas pregões completos)." if closed_only else " (inclui o dia em andamento).")
        + " 'Ao vivo' = idade da última barra de 1m do Yahoo dentro do limite da sidebar; "
        "ativos fechados ou com feed atrasado aparecem na tabela, mas não entram no placar. "
        "BOP(14) = SMA(14) de (Close − Open) ÷ (High − Low) em candles de 5m (barra com High = Low conta como 0). "
        "EMA20 do BOP é calculada sobre o BOP(14) em 5m; EMA20 do RSI é calculada sobre o RSI(14) em 15m."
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


# ----------------------------------------------------------------------------
# Aba 2 — GEX
# ----------------------------------------------------------------------------
@st.cache_data(ttl=GEX_REFRESH_S - 5, show_spinner=False)
def load_gex(
    symbols: Tuple[str, ...],
    max_expirations: int,
    weight_mode: str,
    window_pct: float,
    rate: float,
) -> Dict[str, dict]:
    return gex.calculate_many(
        list(symbols),
        r=rate,
        max_expirations=max_expirations,
        weight_mode=weight_mode,
        window_pct=window_pct,
    )


def _fmt_level(v: float) -> str:
    return f"{v:,.2f}" if np.isfinite(v) else "-"


def build_gex_figure(results: Dict[str, dict], ncols: int = 2) -> go.Figure:
    items = [(s, r) for s, r in results.items() if not r["by_strike"].empty]
    nrows = int(np.ceil(len(items) / ncols))

    def title(sym: str, r: dict) -> str:
        return (
            f"<b>{sym}</b> · Spot {r['spot']:,.2f} · CW {_fmt_level(r['call_wall'])} · "
            f"PW {_fmt_level(r['put_wall'])} · ZG {_fmt_level(r['zero_gamma'])}"
        )

    fig = make_subplots(
        rows=nrows, cols=ncols,
        subplot_titles=[title(s, r) for s, r in items],
        vertical_spacing=0.14 if nrows > 1 else 0.1, horizontal_spacing=0.07,
    )
    for i, (sym, r) in enumerate(items):
        row, col = i // ncols + 1, i % ncols + 1
        bs = r["by_strike"]
        strikes = bs.index.to_numpy(dtype=float)
        width = float(np.median(np.diff(strikes))) * 0.8 if len(strikes) > 1 else 1.0

        fig.add_trace(go.Bar(
            x=strikes, y=bs["call"] / 1e6, width=width, marker_color=UP, name="Calls",
            hovertemplate="Strike %{x:,.2f}<br>Calls %{y:,.1f} M<extra></extra>"), row=row, col=col)
        fig.add_trace(go.Bar(
            x=strikes, y=bs["put"] / 1e6, width=width, marker_color=DOWN, name="Puts",
            hovertemplate="Strike %{x:,.2f}<br>Puts %{y:,.1f} M<extra></extra>"), row=row, col=col)

        marks = (
            (r["spot"], "#ffffff", "dash", "Spot"),
            (r["call_wall"], UP, "dashdot", "CW"),
            (r["put_wall"], DOWN, "dashdot", "PW"),
            (r["zero_gamma"], AMBER, "dot", "ZG"),
        )
        for xv, colr, dash, txt in marks:
            if np.isfinite(xv):
                fig.add_vline(
                    x=xv, line_color=colr, line_dash=dash, line_width=1.4,
                    annotation_text=txt, annotation_position="top",
                    annotation_font_size=10, row=row, col=col,
                )
        fig.update_xaxes(tickfont=dict(size=10), showgrid=False, row=row, col=col)
        fig.update_yaxes(
            title_text="GEX (US$ M / 1%)" if col == 1 else None,
            tickfont=dict(size=10), gridcolor="rgba(255,255,255,0.06)", row=row, col=col,
        )

    fig.update_layout(
        height=360 * nrows,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.02)",
        margin=dict(l=10, r=10, t=55, b=10),
        barmode="relative",
        showlegend=False,
        hovermode="x unified",
        font=dict(size=11),
    )
    fig.update_annotations(font_size=11)
    return fig


def render_gex(
    symbols: List[str],
    max_expirations: int,
    weight_label: str,
    window_pct: float,
    rate: float,
) -> None:
    if not symbols:
        st.info("Selecione ao menos um ativo na barra lateral (seção GEX).")
        return

    weight_mode = gex.WEIGHT_VOLUME if weight_label.startswith("Volume") else gex.WEIGHT_OI
    with st.spinner("Calculando GEX (cadeia de opções)..."):
        results = load_gex(tuple(symbols), int(max_expirations), weight_mode, float(window_pct), float(rate))

    rows = []
    for sym, r in results.items():
        spot, zg = r["spot"], r["zero_gamma"]
        if r["error"] and r["by_strike"].empty:
            continue
        exps = r["expirations"]
        rows.append({
            "Ativo": sym,
            "Spot": spot,
            "Vencimentos": exps[0] if len(exps) == 1 else f"{exps[0]} → {exps[-1]}",
            "Contratos": r["n_contracts"],
            "GEX Total ($M)": r["gex_total"] / 1e6,
            "Regime": gex.gex_regime(r["gex_total"]),
            "Call Wall": r["call_wall"],
            "Put Wall": r["put_wall"],
            "Zero Gamma": zg,
            "Spot vs ZG": ("ACIMA" if spot > zg else "ABAIXO") if np.isfinite(zg) else "-",
        })

    errors = [f"{s}: {r['error']}" for s, r in results.items() if r["error"]]
    if not rows:
        st.warning("Sem dados de GEX no momento. " + (" | ".join(errors) if errors else ""))
        return

    table = pd.DataFrame(rows)
    styled = _style_map(table.style, hl_status, ["Spot vs ZG"])
    styled = _style_map(styled, hl_sign, ["GEX Total ($M)"])
    styled = styled.format({
        "Spot": "{:,.2f}", "Contratos": "{:,}", "GEX Total ($M)": "{:+,.1f}",
        "Call Wall": "{:,.1f}", "Put Wall": "{:,.1f}", "Zero Gamma": "{:,.2f}",
    }, na_rep="-")
    stretch(st.dataframe, styled, hide_index=True)

    stretch(
        st.plotly_chart, build_gex_figure(results), key="chart_gex",
        config={"displayModeBar": False},
    )

    if errors:
        st.caption("Avisos: " + " | ".join(errors))

    frames = [
        r["by_strike"].reset_index().assign(ticker=sym)
        for sym, r in results.items() if not r["by_strike"].empty
    ]
    if frames:
        st.download_button(
            "Baixar GEX por strike (CSV)",
            data=pd.concat(frames, ignore_index=True).to_csv(index=False).encode("utf-8"),
            file_name=f"gex_{datetime.now(TIMEZONE_NY):%Y%m%d_%H%M}.csv",
            mime="text/csv",
        )

    st.caption(
        f"GEX = ±Gamma(BSM) × {'Volume' if weight_mode == gex.WEIGHT_VOLUME else 'Open Interest'} × 100 × S² × 0,01 "
        "(US$ por 1% de movimento; calls +, puts −). CW/PW = strike de maior GEX de calls / puts; "
        "ZG = spot em que o GEX líquido muda de sinal. Vencimentos já encerrados (após 16:00 ET) são ignorados. "
        "É um proxy: não mede o posicionamento real dos dealers, e os dados do Yahoo têm atraso."
    )


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def _fragment(fn, every):
    """Fragmento com auto-refresh opcional (every=None => só reroda por interação)."""
    return st.fragment(run_every=every)(fn)


def main() -> None:
    st.title("VIÉS MACRO 15M")

    with st.sidebar:
        st.header("Parâmetros")
        rsi_len = st.number_input("Período RSI", min_value=2, max_value=50, value=RSI_PERIOD)
        ma_len = st.number_input("Média Móvel no RSI (SMA)", min_value=2, max_value=50, value=RSI_MA_PERIOD)
        include_extended = st.checkbox("Incluir Pré / After-Market", value=False)
        closed_only = st.checkbox("Somente candles fechados (sem repaint)", value=True)
        max_delay = st.number_input(
            "Atraso máx. p/ placar (min)", min_value=0.0, max_value=15.0,
            value=MAX_DATA_DELAY_MIN, step=0.5,
            help="Ativos cuja última barra de 1m tem mais atraso que isso (ou mercado fechado) ficam fora do placar.",
        )
        auto_refresh = st.checkbox(f"Auto-atualizar ({MACRO_REFRESH_S}s)", value=True)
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
            for key_t in DEFAULT_RSS_WEIGHTS:  # todos os ativos com peso padrão (inclui SPY e QQQ)
                rss_weights[key_t] = st.number_input(
                    f"Peso {label(key_t)}",
                    min_value=0.0,
                    max_value=5.0,
                    step=0.25,
                    value=float(DEFAULT_RSS_WEIGHTS[key_t]),
                    key=f"w_{key_t}",
                )

        st.header("GEX")
        gex_symbols = st.multiselect("Ativos", GEX_UNIVERSE, default=GEX_DEFAULT)
        gex_exp = st.slider("Vencimentos (1 = 0DTE / mais próximo)", min_value=1, max_value=6, value=1)
        gex_weight = st.radio("Ponderação", ["Volume intradiário", "Open Interest"], index=0)
        gex_window = st.slider("Janela de strikes (± % do spot)", min_value=3, max_value=20, value=10)
        gex_rate = st.number_input("Taxa livre de risco (% a.a.)", 0.0, 15.0, gex.DEFAULT_RATE * 100, step=0.25) / 100.0
        gex_auto = st.checkbox(f"Auto-atualizar GEX ({GEX_REFRESH_S}s)", value=False)

        if stretch(st.button, "Atualizar Agora"):
            st.cache_data.clear()

    macro_args = (
        int(rsi_len), int(ma_len), include_extended, closed_only,
        candles_chart, ncols, rss_weights, float(max_delay),
    )
    gex_args = (gex_symbols, int(gex_exp), gex_weight, gex_window / 100.0, float(gex_rate))

    tab_macro, tab_gex = st.tabs(["📊 Viés Macro 15M", "🧲 GEX"])
    with tab_macro:
        _fragment(lambda: render_dashboard(*macro_args), MACRO_REFRESH_S if auto_refresh else None)()
    with tab_gex:
        _fragment(lambda: render_gex(*gex_args), GEX_REFRESH_S if gex_auto else None)()


if __name__ == "__main__":
    main()v
