# Viés Macro 15M + GEX

Dashboard Streamlit com duas abas:

1. **Viés Macro 15M** — RSI(14) vs SMA(20) em 15m, preço vs EMA8 30m, VWAP RTH ancorada (1m), Z-Scores (retorno e amplitude, 20d) e Risk Sentiment Score (RSS_t) ponderado / sem ponderação.
2. **GEX / DEX** — Gamma e Delta Exposure por **Volume × Open Interest** (ou só volume / só OI), com **Call Wall**, **Put Wall**, **Gamma Flip** e **Zero Gamma** para QQQ, SPY, ^NDX, ^SPX (e outros). Padrão: apenas o vencimento mais próximo (0DTE).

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
| `gex.py` | Cálculo de GEX/DEX (sem Streamlit; testável) |
| `tests/test_gex.py` | Testes das fórmulas, filtros, walls, flip e zero gamma |

## Metodologia do GEX / DEX

Mesmo método do dashboard de opções (`gex_engine_v4`), com o peso trocado para Volume × OI:

- **Black-Scholes sem dividendos**, taxa livre de risco 5% (ajustável) e `T = max(dte/365, 0,001)`, com `dte` em dias inteiros.
- `k = peso × 100 / 1e6`, com `peso = Volume × OI` (padrão), só volume ou só OI. Unidade: **US$ milhões**.
- `GEX = sinal × φ(d1) / (S·σ·√T) × S² × k` (calls +, puts −).
- `DEX = delta × S × k` (delta de call = N(d1); de put = N(d1) − 1).
- `Net GEX = Call GEX + Put GEX`, com o Put GEX já negativo. O Net DEX segue a mesma lógica.
- **Call Wall / Put Wall**: strike de maior GEX de calls / de menor (mais negativo) GEX de puts.
- **Gamma Flip**: primeiro cruzamento de sinal do GEX líquido por strike.
- **Zero Gamma**: reprecifica a cadeia numa grade de 0,94 a 1,06 do spot (49 pontos) e acha o cruzamento do GEX total por zero mais próximo do spot.
- **Filtros**: OI ≥ 50, peso > 0, IV > 5%, strikes dentro de ±10% do spot (ajustável) e dte ≤ 120. IV zerada (comum fora do pregão) é recalculada pelo último preço negociado.
- Vencimentos já encerrados (após 16:00 ET) são ignorados.

> **Fora do pregão** o Yahoo devolve volume zero, então o modo Volume × OI fica sem contratos. Nesse caso use a ponderação **Open Interest**.

> **Aviso:** GEX por volume/OI com convenção calls +/puts − é um *proxy*; não representa o posicionamento real dos dealers. Material educacional, não é recomendação de investimento.

## Testes

```bash
pip install -r requirements-dev.txt
pytest
```
