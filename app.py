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
    max_expiries: int = 4,
) -> Tuple[pd.DataFrame, float]:
    """Busca a cadeia de opções no Yahoo Finance, calcula o Net GEX e o acumulado
    ao longo do dia (ordenado cronologicamente pelos buckets intradiários).
    """
    tk = yf.Ticker(ticker)
    spot = _spot_price_yf(tk, ticker)
    fallback_vol = _realized_vol_yf(tk)

    expirations = list(tk.options or [])
    if not expirations:
        return pd.DataFrame(columns=["Call_GEX", "Put_GEX", "Net_GEX", "Cum_Net_GEX"]), spot

    now_ny = datetime.now(TIMEZONE_NY)
    today_str = now_ny.strftime("%Y-%m-%d")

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

        exp_dt = TIMEZONE_NY.localize(datetime.strptime(f"{exp_str} 16:00:00", "%Y-%m-%d %H:%M:%S"))
        t_years = max((exp_dt - now_ny).total_seconds() / (365.0 * 24 * 3600), 1.0 / (365.0 * 24))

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
        return pd.DataFrame(columns=["Call_GEX", "Put_GEX", "Net_GEX", "Cum_Net_GEX"]), spot

    df_raw = pd.DataFrame(rows)

    today_df = df_raw[df_raw["date_ny"] == today_str]
    if today_df.empty:
        latest_day = df_raw["date_ny"].max()
        today_df = df_raw[df_raw["date_ny"] == latest_day]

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
            title=f"{ticker} — Net GEX e Acumulado no Dia (Sem dados intradiários)",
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
