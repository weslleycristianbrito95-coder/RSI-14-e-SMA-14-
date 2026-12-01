# Viés Macro 15M + GEX

Dashboard Streamlit com duas abas:

1. **Viés Macro 15M** — RSI(14) vs SMA(20) em 15m, preço vs EMA8 30m, VWAP RTH ancorada (1m), Z-Scores (retorno e amplitude, 20d) e Risk Sentiment Score (RSS_t) ponderado / sem ponderação.
2. **GEX** — Gamma Exposure por **Volume × Open Interest** (ou só volume / só OI), com **Call Wall**, **Put Wall** e **Zero Gamma** para QQQ, SPY, ^NDX, ^SPX (e outros). Padrão: apenas o vencimento mais próximo (0DTE).

Dados: [yfinance](https://github.com/ranaroussi/yfinance) (Yahoo Finance, com atraso).

## Rodar localmente

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)

1. Suba o repositório no GitHub.
2. Em share.streamlit.io, aponte para `app.py` (branch `main`). Nenhum secret é necessário.

## Estrutura

| Arquivo | Função |
|---|---|
| `app.py` | Interface Streamlit e indicadores do Viés Macro |
| `gex.py` | Cálculo de GEX (sem Streamlit; testável) |
| `tests/test_gex.py` | Testes do gamma e do GEX |

## Metodologia do GEX

- Gamma Black-Scholes-Merton vetorizado em NumPy (equivalente a `py_vollib.black_scholes_merton.greeks.analytical.gamma`, validado nos testes quando `py_vollib` está instalado).
- `GEX_k = Σ sinal × Gamma × Volume × OI × S² × 0,01 × 100` (calls +, puts −). `Net GEX = Call GEX − Put GEX`; Call/Put Wall = strike de maior GEX de calls / de maior GEX (em módulo) de puts.
- Zero Gamma: reprecifica a cadeia numa grade de ±8% ao redor do spot e acha o cruzamento do GEX líquido por zero.
- Vencimentos já encerrados (após 16:00 ET) são ignorados; piso de 1h de tempo até o vencimento para evitar gamma explosivo.

> **Aviso:** GEX por volume/OI com convenção calls +/puts − é um *proxy*; não representa o posicionamento real dos dealers. Material educacional, não é recomendação de investimento.

## Testes

```bash
pip install -r requirements-dev.txt
pytest
```
