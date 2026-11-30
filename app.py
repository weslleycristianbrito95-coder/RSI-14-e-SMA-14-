from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pytz
from scipy.stats import norm
import streamlit as st
import yfinance as yf

TIMEZONE_NY = pytz.timezone("America/New_York")
UP, DOWN, AMBER = "#10b981", "#ef4444", "#f59e0b"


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
    return float(norm.pdf(d1) / (spot * sigma * sqrt_t))


def _spot_price_yf(tk: yf.Ticker, expiry_str: str) -> float:
    """Obtém o preço spot atual via fast_info ou histórico recente do Yahoo Finance."""
    try:
        val = tk.fast_info.get("lastPrice") or tk.fast_info.get("previousClose")
        if val is not None and np.isfinite(float(val)) and float(val) > 0:
            return float(val)
    except Exception:
        pass

    hist = tk.history(period="5d", interval="1d", auto_adjust=False)
    if not hist.empty and "Close" in hist.columns:
        closes = hist["Close"].dropna()
        if not closes.empty:
            return float(closes.iloc[-1])
    raise ValueError(f"Sem preço spot válido para {expiry_str}")


def _realized_vol_yf(tk: yf.Ticker, window: int = 20) -> float:
    """Fallback de volatilidade anualizada caso impliedVolatility venha zerada/nula."""
    hist = tk.history(period="2mo", interval="1d", auto_adjust=False)
    if hist.empty or "Close" not in hist.columns:
        return 0.20
    rets = np.log(hist["Close"]).diff().dropna().tail(window)
    if len(rets) < 5:
        return 0.20
    vol = float(rets.std(ddof=1) * np.sqrt(252))
    return vol if np.isfinite(vol) and vol > 0 else 0.20


@st.cache_data(ttl=60, show_spinner=False)
def fetch_intraday_net_gex_yf(
    ticker: str,
    risk_free_rate: float = 0.045,
    max_expiries: int = 4,
) -> Tuple[pd.DataFrame, float]:
    """Busca a cadeia de opções no Yahoo Finance, calcula o Net GEX e o acumulado
    ao longo do dia (ordenado por tempo/vencimento intradiário da sessão atual).
    """
    tk = yf.Ticker(ticker)
    spot = _spot_price_yf(tk, ticker)
    fallback_vol = _realized_vol_yf(tk)

    expirations = list(tk.options or [])
    if not expirations:
        return pd.DataFrame(columns=["Net_GEX", "Cum_Net_GEX", "Call_GEX", "Put_GEX"]), spot

    now_ny = datetime.now(TIMEZONE_NY)
    today_str = now_ny.strftime("%Y-%m-%d")

    # Prioriza vencimento de hoje (0DTE) se existir, senão usa os próximos vencimentos
    ordered_exps = sorted(expirations)
    if today_str in ordered_exps:
        selected_exps = [today_str] + [e for e in ordered_exps if e > today_str][: max_expiries - 1]
    else:
        selected_exps = ordered_exps[:max_expiries]

    rows: List[Dict[str, object]] = []

    for exp_str in selected_exps:
        try:
            chain = tk.option_chain(exp_str)
        except Exception:
            continue

        exp_dt = datetime.strptime(exp_str, "%Y-%m-%d").replace(
            hour=16, minute=0, second=0, tzinfo=TIMEZONE_NY
        )
        t_years = max((exp_dt - now_ny).total_seconds() / (365.0 * 24 * 3600), 1.0 / (365.0 * 24))

        for side, df_opt, sign in (("call", chain.calls, 1.0), ("put", chain.puts, -1.0)):
            if df_opt is None or df_opt.empty:
                continue

            for _, row in df_opt.iterrows():
                strike = float(row.get("strike", np.nan))
                oi = float(row.get("openInterest", 0.0) or 0.0)
                iv = float(row.get("impliedVolatility", 0.0) or 0.0)
                if not np.isfinite(strike) or oi <= 0:
                    continue

                sigma = iv if iv > 0.005 else fallback_vol
                gamma = bs_gamma(spot, strike, t_years, risk_free_rate, sigma)

                # Convenção clássica de GEX em dólares por 1% de movimento no spot:
                # gamma * OI * 100 * (spot^2) * 0.01
                gex_val = sign * gamma * oi * 100.0 * (spot**2) * 0.01

                # Usa o timestamp da última atualização do contrato dentro da sessão de hoje,
                # ou o horário de referência em NY se não houver timestamp intradiário válido.
                last_trade = row.get("lastTradeDate")
                ts_ny = now_ny
                if pd.notna(last_trade):
                    ts_pd = pd.Timestamp(last_trade)
                    if ts_pd.tzinfo is None:
                        ts_pd = ts_pd.tz_localize("UTC")
                    ts_ny = ts_pd.tz_convert(TIMEZONE_NY).to_pydatetime()

                rows.append({
                    "timestamp": ts_ny,
                    "date_ny": ts_ny.strftime("%Y-%m-%d"),
                    "strike": strike,
                    "side": side,
                    "gex": gex_val,
                })

    if not rows:
        return pd.DataFrame(columns=["Net_GEX", "Cum_Net_GEX", "Call_GEX", "Put_GEX"]), spot

    df_raw = pd.DataFrame(rows)

    # Filtra apenas registros do dia atual em NY (se houver); caso contrário, usa o dia mais recente
    today_df = df_raw[df_raw["date_ny"] == today_str]
    if today_df.empty:
        latest_day = df_raw["date_ny"].max()
        today_df = df_raw[df_raw["date_ny"] == latest_day]

    # Agrupa por intervalos de 15 minutos ao longo do dia para acompanhar a soma no tempo
    s = today_df.copy()
    s["bucket"] = pd.to_datetime(s["timestamp"]).dt.floor("15min")

    calls_bucket = s[s["side"] == "call"].groupby("bucket")["gex"].sum()
    puts_bucket = s[s["side"] == "put"].groupby("bucket")["gex"].sum()

    all_buckets = sorted(s["bucket"].unique())
    out = pd.DataFrame(index=pd.DatetimeIndex(all_buckets, name="timestamp"))
    out["Call_GEX"] = out.index.map(calls_bucket).fillna(0.0)
    out["Put_GEX"] = out.index.map(puts_bucket).fillna(0.0)
    out["Net_GEX"] = out["Call_GEX"] + out["Put_GEX"]
    out["Cum_Net_GEX"] = out["Net_GEX"].cumsum()

    return out, spot


def build_net_gex_cumulative_figure(df_gex: pd.DataFrame, ticker: str, spot: float) -> go.Figure:
    """Plota o Net GEX por intervalo (barras no eixo esquerdo) e o Net GEX acumulado
    ao longo do dia em linha âmbar em degraus (eixo direito).
    """
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    x_labels = df_gex.index.strftime("%H:%M")
    net_vals = df_gex["Net_GEX"].to_numpy()
    cum_vals = df_gex["Cum_Net_GEX"].to_numpy()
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

    fig.update_layout(
        title=f"{ticker} — Net GEX e Acumulado no Dia (Spot: {spot:,.2f})",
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
