"""
Aplica a integração AVPT (5m, 7 perfis, Auto-Optimize, plano de trade) no app.py.

Uso (na pasta do app.py, com avpt.py ao lado):
    python patch_app_avpt.py [caminho/para/app.py]

Cria app.py.bak e aborta SEM alterar nada se algum trecho-âncora não for encontrado
(ex.: se você já editou aquele trecho do app.py).
"""
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "app.py")
src = path.read_text(encoding="utf-8")
EDITS = []  # (nome, antigo, novo)


def edit(name, old, new):
    EDITS.append((name, old, new))


# ---------------------------------------------------------------- docstring
edit("doc-9-breadths",
     "média simples de 8 breadths:",
     "média simples de 9 breadths:")
edit("doc-avwap",
     "BOP vs EMA20 (5m) e RSI vs EMA20 (15m). O RSS usa apenas os Z-Scores.",
     "BOP vs EMA20 (5m), RSI vs EMA20 (15m) e preço vs AVWAP estrutural AVPT (5m).\n"
     "O RSS usa apenas os Z-Scores. A aba AVPT 5m roda 7 perfis em paralelo (Auto-Optimize por win rate).")

# ---------------------------------------------------------------- import
edit("import-avpt",
     "import gex\n\nst.set_page_config(",
     "import avpt\nimport gex\n\nst.set_page_config(")

# ---------------------------------------------------------------- constantes
edit("const-avpt-modes",
     "GEX_REFRESH_S = 60\n",
     r'''GEX_REFRESH_S = 60

# AVPT: rótulo da sidebar -> modo do motor (avpt.py)
AVPT_MODES: Dict[str, str] = {
    "Auto-Optimize (melhor win rate)": "auto",
    "Balanced (1.0σ · 26% Eff)": "balanced",
    "Conservative (0.8σ · 35% Eff)": "conservative",
    "Aggressive (1.25σ · 18% Eff)": "aggressive",
    "Shallow Pullback (0.65σ · 30%)": "shallow",
    "Deep Value Reclaim (1.45σ)": "deep",
    "Volume Climax (1.0σ + 1.25x Vol)": "volclimax",
    "Custom Thresholds": "custom",
}
''')

# ---------------------------------------------------------------- estilo
edit("style-hl_bias",
     '''def hl_live(v):
    if v == "SIM":
        return f"color: {UP}; font-weight: bold;"
    if v == "NÃO":
        return f"color: {DOWN}; font-weight: bold;"
    return ""
''',
     '''def hl_live(v):
    if v == "SIM":
        return f"color: {UP}; font-weight: bold;"
    if v == "NÃO":
        return f"color: {DOWN}; font-weight: bold;"
    return ""


def hl_bias(v):
    if not isinstance(v, str):
        return ""
    if v.startswith(("BULL", "BUY")):
        return f"color: {UP}; font-weight: bold;"
    if v.startswith(("BEAR", "SELL")):
        return f"color: {DOWN}; font-weight: bold;"
    if v.startswith("SKIP"):
        return "color: #888888;"
    return ""
''')

# ---------------------------------------------------------------- helper 5m
edit("helper-prepare-5m",
     "def _vs(a, b) -> str:",
     r'''def prepare_5m_bars(df_5m: pd.DataFrame, now_brt: pd.Timestamp, closed_only: bool) -> pd.DataFrame:
    """OHLCV de 5m em BRT, só com candles fechados (se closed_only) — entrada do motor AVPT."""
    need = ["Open", "High", "Low", "Close"]
    if df_5m is None or df_5m.empty or not set(need).issubset(df_5m.columns):
        return pd.DataFrame()
    cols = need + (["Volume"] if "Volume" in df_5m.columns else [])
    d = df_5m[cols].dropna(subset=need).copy()
    if d.empty:
        return d
    d = _normalize_tz(d, TIMEZONE_BRT)
    if closed_only:
        d = d[d.index < now_brt.floor("5min")]
    return d


def _vs(a, b) -> str:''')

# ---------------------------------------------------------------- fetch
edit("fetch-signature",
     '''    include_extended: bool,
    closed_only: bool,
) -> Dict[str, pd.DataFrame]:
    raw_daily = _safe_download(list(tickers), period="60d", interval="1d")''',
     '''    include_extended: bool,
    closed_only: bool,
    avpt_cfg: avpt.AvptConfig,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, avpt.AvptResult]]:
    raw_daily = _safe_download(list(tickers), period="60d", interval="1d")''')

edit("fetch-5m-10d",
     'raw_intraday_5m = _safe_download(list(tickers), period="5d", interval="5m", prepost=include_extended)',
     'raw_intraday_5m = _safe_download(list(tickers), period="10d", interval="5m", prepost=include_extended)')

edit("fetch-avpt-dict",
     "    processed: Dict[str, pd.DataFrame] = {}\n",
     "    processed: Dict[str, pd.DataFrame] = {}\n    avpt_results: Dict[str, avpt.AvptResult] = {}\n")

edit("fetch-avpt-run",
     "            bop_5m, bop_ema_5m, rsi_5m = compute_5m_metrics(df_5m, now_brt, closed_only, sign)\n",
     r'''            bop_5m, bop_ema_5m, rsi_5m = compute_5m_metrics(df_5m, now_brt, closed_only, sign)

            # AVPT: 7 perfis em paralelo sobre candles de 5m (roda no preço real; a leitura
            # risk-on/off dos ativos invertidos é aplicada na tabela). Isolado: falha aqui não derruba o resto.
            try:
                d5 = prepare_5m_bars(df_5m, now_brt, closed_only)
                if len(d5):
                    res_avpt = avpt.run_avpt(d5, avpt_cfg, avpt.guess_mintick(float(d5["Close"].iloc[-1])))
                    if res_avpt is not None:
                        avpt_results[ticker] = res_avpt
            except Exception:
                pass
''')

edit("fetch-return",
     '''    if not processed:
        raise RuntimeError("Yahoo Finance retornou dados vazios")
    return processed
''',
     '''    if not processed:
        raise RuntimeError("Yahoo Finance retornou dados vazios")
    return processed, avpt_results
''')

# ---------------------------------------------------------------- painel
edit("summary-placar-key",
     'for key in ("bop0", "rsi50", "bop_ema", "rsi_ema"):',
     'for key in ("bop0", "rsi50", "bop_ema", "rsi_ema", "avwap"):')

edit("summary-avpt-cards",
     '''    for col, title, sub, key in cards:
        up, down = new_counts[key]
        col.markdown(
            _breadth_card(title, sub, up, down, "Positivos", "Negativos"),
            unsafe_allow_html=True,
        )''',
     '''    for col, title, sub, key in cards:
        up, down = new_counts[key]
        col.markdown(
            _breadth_card(title, sub, up, down, "Positivos", "Negativos"),
            unsafe_allow_html=True,
        )

    # AVPT 5m: preço vs AVWAP entra no placar 0-100; o viés BULL/BEAR é informativo
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    a1, a2, _a3, _a4 = st.columns(4)
    a1.markdown(
        _breadth_card("Preço vs AVWAP estrutural · 5m", "AVWAP ancorado em pivô (AVPT)",
                      *new_counts["avwap"], "Acima", "Abaixo"),
        unsafe_allow_html=True,
    )
    a2.markdown(
        _breadth_card("Viés estrutural AVPT · 5m", "BULL vs BEAR (informativo, fora do placar)",
                      *new_counts["avpt_bias"], "Bull", "Bear"),
        unsafe_allow_html=True,
    )''')

# ---------------------------------------------------------------- dashboard
edit("dash-signature-fetch",
     '''    max_delay: float,
) -> None:
    try:
        with st.spinner("Atualizando cotações..."):
            data_map = fetch_and_process_data(
                tuple(TICKERS), int(rsi_len), int(ma_len), include_extended, closed_only
            )''',
     '''    max_delay: float,
    avpt_cfg: avpt.AvptConfig,
) -> None:
    try:
        with st.spinner("Atualizando cotações..."):
            data_map, avpt_map = fetch_and_process_data(
                tuple(TICKERS), int(rsi_len), int(ma_len), include_extended, closed_only, avpt_cfg
            )''')

edit("dash-new-counts",
     '    new_counts = {k: [0, 0] for k in ("bop0", "rsi50", "bop_ema", "rsi_ema")}\n',
     '    new_counts = {k: [0, 0] for k in ("bop0", "rsi50", "bop_ema", "rsi_ema", "avwap", "avpt_bias")}\n')

edit("dash-avpt-row",
     '                new_counts[key][0 if stt == "ACIMA" else 1] += 1\n',
     r'''                new_counts[key][0 if stt == "ACIMA" else 1] += 1

        # AVPT 5m: viés estrutural e preço vs AVWAP (leitura risk-on/off; invertida p/ VIX, DXY, IEF, SHY)
        avpt_cols = {
            "Viés AVPT": "-", "Preço vs AVWAP": "-", "AVWAP (5m)": "-", "Eff 5m (%)": np.nan,
            "Perfil AVPT": "-", "Win Rate AVPT": "-", "Sinal AVPT": "-", "Plano AVPT": "-",
        }
        ares = avpt_map.get(ticker)
        if ares is not None:
            s_av = -1 if ticker in INVERTED_TICKERS else 1
            eff_bias = ares.bias * s_av
            st_avwap = _vs(ares.last_close, ares.avwap)
            if st_avwap != "-" and s_av < 0:
                st_avwap = "ABAIXO" if st_avwap == "ACIMA" else "ACIMA"
            if live and st_avwap != "-":
                new_counts["avwap"][0 if st_avwap == "ACIMA" else 1] += 1
            if live and eff_bias != 0:
                new_counts["avpt_bias"][0 if eff_bias > 0 else 1] += 1

            sel_row = ares.engines[ares.sel_idx]
            ap = ares.active_plan
            if ap is not None and ap.status == 0:
                plano = (
                    f"{'LONG' if ap.dir == 1 else 'SHORT'} @ {fmt_price(ticker, ap.entry)} · "
                    f"SL {fmt_price(ticker, ap.active_sl)} · TP1 {fmt_price(ticker, ap.tp1)} ({ap.state_tag})"
                )
            else:
                plano = "sem plano aberto"
            sinal = "-"
            if ares.last_sig_text != "NONE":
                sinal = ares.last_sig_text + (
                    f" · há {ares.bars_since_sig} barras" if ares.bars_since_sig >= 0 else ""
                )
            avpt_cols = {
                "Viés AVPT": "BULL" if eff_bias > 0 else "BEAR" if eff_bias < 0 else "NEUTRO",
                "Preço vs AVWAP": st_avwap,
                "AVWAP (5m)": fmt_price(ticker, ares.avwap),
                "Eff 5m (%)": ares.er_pct,
                "Perfil AVPT": ares.sel_name + (" (auto)" if ares.auto else ""),
                "Win Rate AVPT": (
                    f"{sel_row['Win Rate (%)']:.0f}% ({sel_row['W']}W/{sel_row['L']}L)"
                    if sel_row["Trades"] > 0 else "0 trades"
                ),
                "Sinal AVPT": sinal,
                "Plano AVPT": plano,
            }
''')

edit("dash-rows-avpt",
     '''            "RSI vs EMA20 (15m)": st_rsi_ema,
            "Z-Score (20d)": z_val,''',
     '''            "RSI vs EMA20 (15m)": st_rsi_ema,
            **avpt_cols,
            "Z-Score (20d)": z_val,''')

edit("dash-caption-9",
     "de 8 breadths (RSI vs média 15m",
     "de 9 breadths (RSI vs média 15m")
edit("dash-caption-avwap",
     'RSI vs EMA20 15m); os cards de BOP/RSI não entram no RSS."',
     'RSI vs EMA20 15m, Preço vs AVWAP 5m); os cards de BOP/RSI/AVPT não entram no RSS."')

edit("dash-style-status",
     '         "BOP vs 0", "RSI 5m vs 50", "BOP vs EMA20 (5m)", "RSI vs EMA20 (15m)"],',
     '         "BOP vs 0", "RSI 5m vs 50", "BOP vs EMA20 (5m)", "RSI vs EMA20 (15m)",\n'
     '         "Preço vs AVWAP"],')
edit("dash-style-bias",
     '    styled = _style_map(styled, hl_live, ["Ao vivo"])\n',
     '    styled = _style_map(styled, hl_live, ["Ao vivo"])\n'
     '    styled = _style_map(styled, hl_bias, ["Viés AVPT", "Sinal AVPT"])\n')
edit("dash-format-eff",
     '        "RSI(14) 5m": "{:.2f}",\n',
     '        "RSI(14) 5m": "{:.2f}",\n        "Eff 5m (%)": "{:.0f}",\n')

edit("dash-caption-avpt-text",
     '''    stretch(st.dataframe, styled, hide_index=True)
    st.caption(
        "VWAP RTH (1m) ancorada''',
     '''    stretch(st.dataframe, styled, hide_index=True)
    st.caption(
        "AVPT 5m: AVWAP ancorado no último pivô estrutural (swing), banda em σ ponderado, 7 perfis em paralelo "
        "e perfil escolhido conforme o modo da sidebar (Auto = maior win rate TP1+). 'Viés AVPT' e 'Preço vs AVWAP' "
        "seguem a leitura risk-on/off (invertida em VIX, DXY, IEF, SHY); 'Sinal AVPT' e 'Plano AVPT' são BUY/SELL "
        "e LONG/SHORT no preço REAL do ativo. Detalhes e gráfico na aba AVPT 5m."
    )
    st.caption(
        "VWAP RTH (1m) ancorada''')

# ---------------------------------------------------------------- aba AVPT
AVPT_TAB = r'''# Aba 3 — AVPT 5m (Anchored VWAP Pullback & Target Zones)
# ----------------------------------------------------------------------------
def _fmt_tp(ticker: str, p, k: int) -> str:
    val = (p.tp1, p.tp2, p.tp3)[k]
    r = (p.tp1_r, p.tp2_r, p.tp3_r)[k]
    mag = p.tp_is_mag and ((k == 1 and p.tp2_r != 2.0) or (k == 2 and p.tp2_r == 2.0))
    return f"{fmt_price(ticker, val)} ({r:g}R{'·MAG' if mag else ''})"


def build_avpt_figure(ticker: str, res, n_bars: int) -> go.Figure:
    b = res.bars.tail(n_bars)
    off = res.n - len(b)
    x = np.array(b.index.strftime("%d/%m %H:%M"))
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=x, open=b["Open"], high=b["High"], low=b["Low"], close=b["Close"],
        increasing_line_color=UP, decreasing_line_color=DOWN, name="Preço", showlegend=False))

    # banda de valor + AVWAP (quebra limpa quando a âncora muda)
    fig.add_trace(go.Scatter(x=x, y=b["TOP"], mode="lines", line=dict(width=0),
                             hoverinfo="skip", showlegend=False, connectgaps=False))
    fig.add_trace(go.Scatter(x=x, y=b["BOT"], mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(96,165,250,0.14)", hoverinfo="skip",
                             showlegend=False, connectgaps=False))
    fig.add_trace(go.Scatter(x=x, y=b["AVWAP"], mode="lines", name="AVWAP", connectgaps=False,
                             line=dict(color="#60a5fa", width=2),
                             hovertemplate="AVWAP %{y:,.4f}<extra></extra>"))

    # sinais do perfil selecionado
    for dirn, sym, col, txt in ((1, "triangle-up", UP, "BUY"), (-1, "triangle-down", DOWN, "SELL")):
        pts = [p for p in res.plans if p.dir == dirn and p.entry_bar >= off]
        if pts:
            fig.add_trace(go.Scatter(
                x=[x[p.entry_bar - off] for p in pts], y=[p.signal_y for p in pts],
                mode="markers+text", text=[f"{txt} {p.qual:.0f}%" for p in pts],
                textposition="bottom center" if dirn == 1 else "top center",
                textfont=dict(size=10, color=col), marker=dict(symbol=sym, size=11, color=col),
                hoverinfo="skip", showlegend=False))

    # âncora estrutural
    if res.anchor_bar >= off and np.isfinite(res.anchor_price):
        fig.add_trace(go.Scatter(
            x=[x[res.anchor_bar - off]], y=[res.anchor_price], mode="markers+text", text=["⚓ AVWAP"],
            textposition="bottom center" if res.bias >= 0 else "top center",
            marker=dict(symbol="diamond", size=9, color="#60a5fa"), textfont=dict(size=10),
            hoverinfo="skip", showlegend=False))

    # plano de trade mais recente do perfil selecionado
    lp = res.plans[-1] if res.plans else None
    if lp is not None and (lp.status == 0 or lp.end_bar >= off):
        x0 = x[max(lp.entry_bar - off, 0)]
        x1 = x[-1] if lp.status == 0 else x[min(max(lp.end_bar - off, 0), len(x) - 1)]
        be = " (BE)" if (lp.tp1_hit and lp.active_sl == lp.entry) else ""
        levels = (
            (f"ENTRY {fmt_price(ticker, lp.entry)}", lp.entry, "#e5e7eb", "solid"),
            (f"SL {fmt_price(ticker, lp.init_sl)}{be}{' ✗' if lp.sl_hit else ''}", lp.init_sl, DOWN, "solid"),
            ("TP1 " + _fmt_tp(ticker, lp, 0) + (" ✓" if lp.tp1_hit else ""), lp.tp1, UP, "dot"),
            ("TP2 " + _fmt_tp(ticker, lp, 1) + (" ✓" if lp.tp2_hit else ""), lp.tp2, UP, "dash"),
            ("TP3 " + _fmt_tp(ticker, lp, 2) + (" ✓" if lp.tp3_hit else ""), lp.tp3, UP, "solid"),
        )
        for txt, val, col, dash in levels:
            fig.add_trace(go.Scatter(x=[x0, x1], y=[val, val], mode="lines", hoverinfo="skip",
                                     line=dict(color=col, width=1.2, dash=dash), showlegend=False))
            fig.add_annotation(x=x1, y=val, text=txt, showarrow=False, xanchor="left",
                               font=dict(size=10, color=col))

    vals, texts = tick_config(x, 8)
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=list(x),
                     tickmode="array", tickvals=vals, ticktext=texts, showgrid=False,
                     rangeslider_visible=False)
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.06)")
    fig.update_layout(
        height=580, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.02)", margin=dict(l=10, r=150, t=30, b=10),
        hovermode="x unified", showlegend=False, font=dict(size=11),
    )
    return fig


def render_avpt(
    rsi_len: int,
    ma_len: int,
    include_extended: bool,
    closed_only: bool,
    avpt_cfg: avpt.AvptConfig,
    n_bars: int,
) -> None:
    try:
        with st.spinner("Calculando AVPT (5m)..."):
            _, avpt_map = fetch_and_process_data(
                tuple(TICKERS), int(rsi_len), int(ma_len), include_extended, closed_only, avpt_cfg
            )
    except RuntimeError:
        st.error("Não foi possível obter dados do Yahoo Finance no momento. Tente novamente em instantes.")
        return

    options = [t for t in TICKERS if t in avpt_map]
    if not options:
        st.info("Sem dados suficientes para o AVPT agora (são necessárias ao menos ~40 barras de 5m).")
        return

    ticker = st.selectbox(
        "Ativo", options, index=options.index("SPY") if "SPY" in options else 0,
        format_func=label, key="avpt_ticker",
    )
    res = avpt_map[ticker]
    inv = ticker in INVERTED_TICKERS
    bias_txt = "BULL" if res.bias > 0 else "BEAR" if res.bias < 0 else "NEUTRO"
    sel_row = res.engines[res.sel_idx]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Viés estrutural (preço real)", bias_txt)
    c2.metric("AVWAP ancorado", fmt_price(ticker, res.avwap),
              delta=None if not np.isfinite(res.avwap) else f"preço {fmt_price(ticker, res.last_close)}",
              delta_color="off")
    c3.metric("Trend Efficiency", f"{res.er_pct:.0f}%")
    c4.metric("Perfil" + (" (auto)" if res.auto else ""), res.sel_name.split(" (")[0])
    c5.metric(
        "Win rate TP1+",
        f"{sel_row['Win Rate (%)']:.0f}%" if sel_row["Trades"] > 0 else "-",
        delta=f"{sel_row['W']}W/{sel_row['L']}L · {sel_row['Net R']:+.1f}R", delta_color="off",
    )

    sig = res.last_sig_text if res.last_sig_text != "NONE" else "sem sinal ainda"
    if res.bars_since_sig >= 0:
        sig += f" · há {res.bars_since_sig} barras (5m)"
    ap = res.active_plan
    plano = (
        f"{'LONG' if ap.dir == 1 else 'SHORT'} @ {fmt_price(ticker, ap.entry)} ({ap.state_tag})"
        if ap is not None and ap.status == 0 else "sem plano aberto"
    )
    st.markdown(f"**Último sinal:** {sig} &nbsp;|&nbsp; **Plano:** {plano}")
    if inv:
        st.caption(
            f"{label(ticker)}: o motor roda no preço real (BULL = ativo em tendência de alta). "
            "Na tabela principal e no placar, o viés é exibido na leitura risk-on/off (invertida)."
        )

    stretch(st.plotly_chart, build_avpt_figure(ticker, res, int(n_bars)),
            key="chart_avpt", config={"displayModeBar": False})

    st.subheader("Perfis em paralelo")
    prof = pd.DataFrame(res.engines).drop(columns="id")
    prof.insert(0, "Sel.", ["◀" if i == res.sel_idx else "" for i in range(len(prof))])
    stretch(
        st.dataframe,
        prof.style.format({"Win Rate (%)": "{:.1f}", "Net R": "{:+.2f}"}, na_rep="-"),
        hide_index=True,
    )

    st.subheader("Planos de trade do perfil selecionado")
    if res.plans:
        rows = []
        for p in reversed(res.plans):
            rows.append({
                "Entrada (BRT)": res.bars.index[p.entry_bar].strftime("%d/%m %H:%M"),
                "Lado": "LONG" if p.dir == 1 else "SHORT",
                "Entry": fmt_price(ticker, p.entry),
                "SL": fmt_price(ticker, p.init_sl),
                "TP1": _fmt_tp(ticker, p, 0),
                "TP2": _fmt_tp(ticker, p, 1),
                "TP3": _fmt_tp(ticker, p, 2),
                "Qualidade (%)": p.qual,
                "Status": p.state_tag,
            })
        stretch(
            st.dataframe,
            _style_map(pd.DataFrame(rows).style.format({"Qualidade (%)": "{:.0f}"}), hl_bias, ["Lado"]),
            hide_index=True,
        )
    else:
        st.info("Nenhum plano gerado no histórico carregado para este perfil.")

    st.caption(
        "AVPT = AVWAP ancorado no último pivô estrutural (swing), com banda em σ ponderado por volume (ou por "
        "atividade, se o ativo não tem volume). Um pullback à banda seguido de reclaim do AVWAP, com Trend "
        "Efficiency, qualidade do candle e profundidade dentro dos limites do perfil, gera o plano: SL além do "
        "pullback, TP1/TP2/TP3 em 1R/2R/3R (modo híbrido encaixa TP2/TP3 na máx./mín. do impulso, marcado MAG) e "
        "stop movido para o breakeven após o TP1. Win rate e Net R valem para as últimas ~1000 barras de 5m "
        "carregadas (~10 dias úteis em ETFs/ações, ~3,5 dias em cripto/forex) e contam como vitória qualquer saída "
        "com TP1 atingido. O Auto-Optimize usa a mesma regra do Pine (inclusive a preferência por perfis core com "
        "poucos trades), então a amostra pequena exige cautela. Ferramenta de leitura, não recomendação."
    )


# ----------------------------------------------------------------------------
# Aba 2 — GEX'''
edit("avpt-tab-code", "# Aba 2 — GEX", AVPT_TAB)

# ---------------------------------------------------------------- main
edit("main-sidebar",
     '        gex_auto = st.checkbox(f"Auto-atualizar GEX ({GEX_REFRESH_S}s)", value=False)\n',
     r'''        gex_auto = st.checkbox(f"Auto-atualizar GEX ({GEX_REFRESH_S}s)", value=False)

        st.header("AVPT (5m)")
        avpt_mode_lbl = st.selectbox("Modo de filtro", list(AVPT_MODES), index=0)
        avpt_swing = st.number_input("Swing lookback (âncora)", min_value=3, max_value=40, value=10)
        avpt_max_pb = st.number_input("Máx. pullbacks por âncora", min_value=1, max_value=4, value=2)
        avpt_imp = st.number_input("Impulso mínimo (ATR)", min_value=0.6, max_value=3.5, value=1.4, step=0.1)
        avpt_target = st.radio("Alvos", ["Híbrido (R + ímã do impulso)", "R fixo (1R/2R/3R)"], index=0)
        avpt_sl = st.number_input("Buffer do SL (ATR)", min_value=0.05, max_value=1.0, value=0.20, step=0.05)
        avpt_be = st.checkbox("Stop para breakeven após TP1", value=True)
        avpt_c_er = st.number_input("Custom: Eff. mínima (%)", min_value=10.0, max_value=70.0, value=26.0, step=2.0)
        avpt_c_band = st.number_input("Custom: banda (σ)", min_value=0.4, max_value=2.2, value=1.0, step=0.05)
        avpt_bars = st.slider("Candles no gráfico AVPT", min_value=60, max_value=400, value=200)
        avpt_cfg = avpt.AvptConfig(
            swing_len=int(avpt_swing), max_pb=int(avpt_max_pb), min_impulse_atr=float(avpt_imp),
            mode=AVPT_MODES[avpt_mode_lbl], custom_er=float(avpt_c_er), custom_band=float(avpt_c_band),
            target_mode="hybrid" if avpt_target.startswith("Híbrido") else "r",
            sl_buffer_atr=float(avpt_sl), be_ratchet=bool(avpt_be),
        )
''')

edit("main-macro-args",
     "        candles_chart, ncols, rss_weights, float(max_delay),\n    )",
     "        candles_chart, ncols, rss_weights, float(max_delay), avpt_cfg,\n    )")

edit("main-avpt-args",
     "    gex_args = (gex_symbols, int(gex_exp), gex_weight, gex_window / 100.0, float(gex_rate))\n",
     "    gex_args = (gex_symbols, int(gex_exp), gex_weight, gex_window / 100.0, float(gex_rate))\n"
     "    avpt_args = (int(rsi_len), int(ma_len), include_extended, closed_only, avpt_cfg, int(avpt_bars))\n")

edit("main-tabs",
     '    tab_macro, tab_gex = st.tabs(["📊 Viés Macro 15M", "🧲 GEX"])',
     '    tab_macro, tab_gex, tab_avpt = st.tabs(["📊 Viés Macro 15M", "🧲 GEX", "🎯 AVPT 5m"])')

edit("main-tab-avpt-body",
     "        _fragment(lambda: render_gex(*gex_args), GEX_REFRESH_S if gex_auto else None)()",
     "        _fragment(lambda: render_gex(*gex_args), GEX_REFRESH_S if gex_auto else None)()\n"
     "    with tab_avpt:\n"
     "        _fragment(lambda: render_avpt(*avpt_args), MACRO_REFRESH_S if auto_refresh else None)()")

# ---------------------------------------------------------------- aplica
missing = [(n, src.count(o)) for n, o, _ in EDITS if src.count(o) != 1]
if missing:
    print("ABORTADO — âncoras não encontradas (ou ambíguas), nada foi alterado:")
    for n, c in missing:
        print(f"  - {n}: {c} ocorrência(s)")
    sys.exit(1)

for _, old, new in EDITS:
    src = src.replace(old, new, 1)

path.with_name(path.name + ".bak").write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
path.write_text(src, encoding="utf-8")
print(f"OK: {len(EDITS)} edições aplicadas em {path} (backup em {path.name}.bak)")
