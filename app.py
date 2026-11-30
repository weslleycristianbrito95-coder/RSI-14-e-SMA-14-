"""
Painel GEX (Gamma Exposure) com Call Wall / Put Wall para o app "Viés Macro 15M".

Uso no app principal:
    from gex_panel import render_gex_panel
    ...
    render_gex_panel(gex_tickers, max_exp, window_pct, use_vol)

Metodologia (perspectiva de market makers):
    Gamma    = e^(-qT) * N'(d1) / (S * sigma * sqrt(T))
    Call GEX = +Gamma * OI * 100 * S^2 * 0.01
    Put GEX  = -Gamma * OI * 100 * S^2 * 0.01

Correções mantidas da versão original:
  1. T ancorado no fechamento (16:00 ET) do dia do vencimento (0DTE não zera).
  2. bs_gamma valida com np.isfinite.
  3. Dividend yield por ticker (best-effort), 0.0 para índices.
Ajustes para o app:
  - Piso de T = 1 minuto (o limiar antigo de 1e-5 ano ~ 5 min zerava o gamma 0DTE
    no fim do pregão); vencimentos já expirados hoje (após 16:00 ET) são ignorados.
  - Cálculo vetorizado (sem iterrows) e cache em st.cache_data.
  - Gráficos em Plotly, no mesmo tema do dashboard.
"""

from dataclasses import dataclass, field
from datetime import datetime, time as dtime
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import norm
import streamlit as st
import yfinance as yf

MARKET_TZ = ZoneInfo("America/New_York")
MARKET_CLOSE = dtime(16, 0, 0)
T_MIN = 1.0 / (365.0 * 24.0 * 60.0)  # piso de 1 minuto, em anos

UP, DOWN, AMBER = "#10b981", "#ef4444", "#f59e0b"

GEX_TICKERS_DEFAULT: Tuple[str, ...] = ("QQQ", "^NDX", "^SPX", "SPY")
GEX_LABELS = {"^NDX": "NDX", "^SPX": "SPX"}


def gex_label(ticker: str) -> str:
    return GEX_LABELS.get(ticker, ticker)


@dataclass
class AssetGEXMetrics:
    ticker: str
    spot_price: float
    gex_total: float
    call_wall_strike: float
    call_wall_gex: float
    put_wall_strike: float
    put_wall_gex: float
    expirations: Tuple[str, ...] = ()
    has_0dte: bool = False
    detail_df: pd.DataFrame = field(default_factory=pd.DataFrame)


# ----------------------------------------------------------------------------
# Black-Scholes-Merton (vetorizado)
# ----------------------------------------------------------------------------
def bs_gamma_vec(S: float, K: np.ndarray, T: float, r: float, sigma: np.ndarray, q: float) -> np.ndarray:
    """Gamma BSM vetorizado. Entradas inválidas / não finitas retornam 0.0."""
    K = np.asarray(K, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    out = np.zeros_like(K, dtype=float)
    valid = (T > 0) & (S > 0) & (K > 0) & (sigma > 1e-4)
    if not valid.any():
        return out
    k, s = K[valid], sigma[valid]
    sqrt_t = np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        d1 = (np.log(S / k) + (r - q + 0.5 * s**2) * T) / (s * sqrt_t)
        g = np.exp(-q * T) * norm.pdf(d1) / (S * s * sqrt_t)
    out[valid] = np.where(np.isfinite(g), g, 0.0)
    return out


# ----------------------------------------------------------------------------
# Dados
# ----------------------------------------------------------------------------
@st.cache_data(ttl=86400, show_spinner=False)
def get_dividend_yield(ticker: str) -> float:
    """Dividend yield anualizado (fração). Índices e falhas -> 0.0."""
    if ticker.startswith("^"):
        return 0.0
    try:
        info = yf.Ticker(ticker).info
        q = info.get("trailingAnnualDividendYield")  # fração (0.0044)
        if q is None:
            q = info.get("dividendYield")  # em versões novas vem em % (0.44)
            if q is not None and float(q) > 0.15:
                q = float(q) / 100.0
        q = float(q) if q is not None else 0.0
        return q if np.isfinite(q) and 0.0 <= q <= 0.25 else 0.0
    except Exception:
        return 0.0


def _get_spot(tk: "yf.Ticker") -> float:
    for period, interval in (("1d", "1m"), ("5d", "1d")):
        try:
            h = tk.history(period=period, interval=interval)
            if not h.empty and np.isfinite(h["Close"].iloc[-1]):
                return float(h["Close"].iloc[-1])
        except Exception:
            continue
    return np.nan


def calculate_asset_gex(
    ticker: str,
    r: float = 0.045,
    q: Optional[float] = None,
    max_expirations: int = 1,
    use_volume_weighting: bool = False,
) -> AssetGEXMetrics:
    empty = AssetGEXMetrics(ticker, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    tk = yf.Ticker(ticker)

    spot = _get_spot(tk)
    if not np.isfinite(spot):
        return empty
    empty.spot_price = spot

    try:
        all_exps = list(tk.options)
    except Exception:
        return empty
    if not all_exps:
        return empty

    if q is None:
        q = get_dividend_yield(ticker)

    now = datetime.now(MARKET_TZ)
    frames: List[pd.DataFrame] = []
    used: List[str] = []

    for exp in all_exps:
        if len(used) >= max_expirations:
            break
        exp_dt = datetime.combine(
            datetime.strptime(exp, "%Y-%m-%d").date(), MARKET_CLOSE, tzinfo=MARKET_TZ
        )
        seconds = (exp_dt - now).total_seconds()
        if seconds <= 0:  # já expirou (ex.: 0DTE após 16:00 ET)
            continue
        T = max(seconds / (365.0 * 86400.0), T_MIN)

        try:
            chain = tk.option_chain(exp)
        except Exception:
            continue

        for opt_type, side in (("call", chain.calls), ("put", chain.puts)):
            if side is None or side.empty:
                continue
            d = pd.DataFrame({
                "strike": pd.to_numeric(side["strike"], errors="coerce"),
                "iv": pd.to_numeric(side.get("impliedVolatility"), errors="coerce"),
                "oi": pd.to_numeric(side.get("openInterest"), errors="coerce").fillna(0),
                "volume": pd.to_numeric(side.get("volume"), errors="coerce").fillna(0),
            })
            d = d[(d["strike"] > 0) & (d["iv"] > 0.001) & (d["oi"] > 0)].copy()
            if d.empty:
                continue
            d["type"] = opt_type
            d["expiration"] = exp
            d["gamma"] = bs_gamma_vec(spot, d["strike"].to_numpy(), T, r, d["iv"].to_numpy(), q)
            frames.append(d[d["gamma"] > 0])
        used.append(exp)

    if not frames:
        empty.expirations = tuple(used)
        return empty

    df = pd.concat(frames, ignore_index=True)
    weight = df["volume"] * df["oi"] if use_volume_weighting else df["oi"]
    sign = np.where(df["type"] == "call", 1.0, -1.0)
    df["gex"] = sign * df["gamma"] * 0.01 * spot**2 * 100.0 * weight
    df["ticker"] = ticker

    by_type = df.groupby(["strike", "type"])["gex"].sum().unstack(fill_value=0.0)
    call_s = by_type["call"] if "call" in by_type else pd.Series(dtype=float)
    put_s = by_type["put"] if "put" in by_type else pd.Series(dtype=float)

    cw_k, cw_v = (float(call_s.idxmax()), float(call_s.max())) if not call_s.empty else (0.0, 0.0)
    pw_k, pw_v = (float(put_s.idxmin()), float(put_s.min())) if not put_s.empty else (0.0, 0.0)

    return AssetGEXMetrics(
        ticker=ticker,
        spot_price=spot,
        gex_total=float(df["gex"].sum()),
        call_wall_strike=cw_k,
        call_wall_gex=cw_v,
        put_wall_strike=pw_k,
        put_wall_gex=pw_v,
        expirations=tuple(used),
        has_0dte=bool(used) and used[0] == now.strftime("%Y-%m-%d"),
        detail_df=df,
    )


@st.cache_data(ttl=300, show_spinner=False)
def fetch_gex_data(
    tickers: Tuple[str, ...], r: float, max_expirations: int, use_volume_weighting: bool
) -> Dict[str, AssetGEXMetrics]:
    out: Dict[str, AssetGEXMetrics] = {}
    for t in tickers:
        try:
            out[t] = calculate_asset_gex(
                t, r=r, max_expirations=max_expirations, use_volume_weighting=use_volume_weighting
            )
        except Exception:
            out[t] = AssetGEXMetrics(t, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    return out


# ----------------------------------------------------------------------------
# Visualização
# ----------------------------------------------------------------------------
def build_gex_figure(metrics_map: Dict[str, AssetGEXMetrics], window_pct: float, ncols: int = 2) -> go.Figure:
    tickers = list(metrics_map)
    nrows = int(np.ceil(len(tickers) / ncols))
    fig = make_subplots(
        rows=nrows, cols=ncols,
        subplot_titles=[gex_label(t) for t in tickers],
        vertical_spacing=0.14 if nrows > 1 else 0.1, horizontal_spacing=0.06,
    )

    for i, t in enumerate(tickers):
        row, col = i // ncols + 1, i % ncols + 1
        m = metrics_map[t]
        if m.detail_df.empty or m.spot_price <= 0:
            continue

        lo, hi = m.spot_price * (1 - window_pct / 100), m.spot_price * (1 + window_pct / 100)
        g = m.detail_df.groupby("strike")["gex"].sum().sort_index()
        g = g[(g.index >= lo) & (g.index <= hi)] / 1e6  # $M
        if g.empty:
            continue

        step = np.median(np.diff(g.index)) if len(g) > 1 else 1.0
        fig.add_trace(go.Bar(
            x=g.index, y=g.values, width=step * 0.85,
            marker=dict(color=[UP if v >= 0 else DOWN for v in g.values], opacity=0.8),
            hovertemplate="Strike %{x:,.2f}<br>GEX %{y:,.2f} M<extra></extra>",
            showlegend=False,
        ), row=row, col=col)

        marks = [(m.spot_price, "#ffffff", "dash", "Spot")]
        if m.call_wall_strike > 0:
            marks.append((m.call_wall_strike, UP, "dashdot", "CW"))
        if m.put_wall_strike > 0:
            marks.append((m.put_wall_strike, DOWN, "dashdot", "PW"))
        for x0, color, dash, tag in marks:
            if lo <= x0 <= hi:
                fig.add_vline(
                    x=x0, line_color=color, line_dash=dash, line_width=1.4,
                    annotation_text=f"{tag} {x0:,.0f}", annotation_font_size=10,
                    annotation_position="top", row=row, col=col,
                )
        fig.update_xaxes(range=[lo, hi], tickfont=dict(size=10), showgrid=False, row=row, col=col)
        fig.update_yaxes(
            title_text="GEX ($M / 1%)", title_font_size=10, tickfont=dict(size=10),
            gridcolor="rgba(255,255,255,0.06)", zeroline=True,
            zerolinecolor="rgba(255,255,255,0.3)", row=row, col=col,
        )

    fig.update_layout(
        height=340 * nrows, template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.02)",
        margin=dict(l=10, r=10, t=50, b=10), bargap=0.05, font=dict(size=11),
    )
    fig.update_annotations(font_size=12)
    return fig


def _regime(gex_total: float) -> str:
    return "GAMMA POSITIVO (estabiliza)" if gex_total >= 0 else "GAMMA NEGATIVO (amplifica)"


def render_gex_panel(
    tickers: Tuple[str, ...] = GEX_TICKERS_DEFAULT,
    max_expirations: int = 1,
    window_pct: float = 3.0,
    use_volume_weighting: bool = False,
    r: float = 0.045,
    ncols: int = 2,
) -> None:
    """Renderiza tabela-resumo + gráficos de GEX por strike com Call/Put Wall."""
    with st.spinner("Calculando GEX..."):
        metrics_map = fetch_gex_data(tuple(tickers), float(r), int(max_expirations), bool(use_volume_weighting))

    rows = []
    for t, m in metrics_map.items():
        if m.spot_price <= 0 or m.detail_df.empty:
            rows.append({"Ativo": gex_label(t), "Spot": "-", "GEX Total ($M)": np.nan,
                         "Regime": "SEM DADOS", "Call Wall": np.nan, "Dist. CW (%)": np.nan,
                         "Put Wall": np.nan, "Dist. PW (%)": np.nan, "Vencimentos": "-"})
            continue
        rows.append({
            "Ativo": gex_label(t),
            "Spot": f"{m.spot_price:,.2f}",
            "GEX Total ($M)": m.gex_total / 1e6,
            "Regime": _regime(m.gex_total),
            "Call Wall": m.call_wall_strike,
            "Dist. CW (%)": (m.call_wall_strike / m.spot_price - 1) * 100,
            "Put Wall": m.put_wall_strike,
            "Dist. PW (%)": (m.put_wall_strike / m.spot_price - 1) * 100,
            "Vencimentos": ("0DTE + " if m.has_0dte and len(m.expirations) > 1 else "0DTE" if m.has_0dte else "")
                           + (", ".join(m.expirations[1:] if m.has_0dte else m.expirations)),
        })
    table = pd.DataFrame(rows)

    def hl_regime(v):
        if isinstance(v, str) and v.startswith("GAMMA POSITIVO"):
            return f"color: {UP}; font-weight: bold;"
        if isinstance(v, str) and v.startswith("GAMMA NEGATIVO"):
            return f"color: {DOWN}; font-weight: bold;"
        return ""

    styler = table.style
    fn = getattr(styler, "map", None) or styler.applymap
    styler = fn(hl_regime, subset=["Regime"]).format({
        "GEX Total ($M)": "{:+,.1f}", "Call Wall": "{:,.1f}", "Put Wall": "{:,.1f}",
        "Dist. CW (%)": "{:+.2f}%", "Dist. PW (%)": "{:+.2f}%",
    }, na_rep="-")

    try:
        st.dataframe(styler, hide_index=True, width="stretch")
    except TypeError:
        st.dataframe(styler, hide_index=True, use_container_width=True)

    plot_map = {t: m for t, m in metrics_map.items() if not m.detail_df.empty}
    if plot_map:
        key = "chart_gex"
        fig = build_gex_figure(plot_map, window_pct, ncols)
        try:
            st.plotly_chart(fig, key=key, config={"displayModeBar": False}, width="stretch")
        except TypeError:
            st.plotly_chart(fig, key=key, config={"displayModeBar": False}, use_container_width=True)
    else:
        st.info("Sem dados de opções disponíveis agora (mercado fechado ou Yahoo sem cadeia).")

    st.caption(
        "GEX pela perspectiva de market makers (calls +, puts −), em US$ M por 1% de movimento do spot. "
        "Call Wall = strike com maior GEX de calls; Put Wall = strike com maior GEX negativo de puts "
        "(agregados nos vencimentos selecionados). Open interest do Yahoo é atualizado só no dia seguinte, "
        "e a IV fora do pregão regular pode vir distorcida."
    )
