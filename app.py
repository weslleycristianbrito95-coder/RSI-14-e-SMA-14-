"""
Viés Macro 15M — RSI vs SMA, Risk Sentiment Score (RSS), BOP/RSI 5m,
alinhamento de médias 1m e GEX intradiário. ARQUIVO ÚNICO.

Abas:
  1. Viés Macro 15M : RSI(14) vs SMA(20) 15m, EMA8 30m, VWAP RTH 1m, Z-Scores,
                      RSS, BOP(14) 5m, RSI(14) 5m, EMA20 do BOP 5m, EMA20 do RSI 15m,
                      alinhamento SMA 34/89/179 (1m) + EMA8 30m com alarme.
  2. GEX / DEX      : Gamma e Delta Exposure por volume/OI (Call Wall, Put Wall,
                    Zero Gamma, DEX total/calls/puts). Atualização a cada 5 min.
                    Cálculo GEX no formato original; se o yfinance retornar
                    vencimentos vazios, usa a API direta do Yahoo (cookie+crumb).

Placar 0-100 = média de 8 breadths, só com ativos "ao vivo" (última barra de 1m
dentro do atraso máximo configurável; padrão 3 min). RSS usa só os Z-Scores.

Z-Score (29 retornos): sigma = desvio (ddof=1) dos 29 retornos log diários
COMPLETOS até D-1 (congelado durante o pregão), igual à planilha
DESVIO-SAZIONAL QQQ; z = log(preço atual / Close[D-1]) / sigma.
Sem subtrair média no numerador (leitura de "quantos sigmas andou hoje").

Executar: streamlit run app.py
Dependências: streamlit, yfinance, pandas, numpy, plotly, pytz (scipy opcional).
"""
from __future__ import annotations

import http.cookiejar
import io
import json
import math
import random
import threading
import urllib.error
import urllib.parse
import urllib.request
import time as _time
import wave
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pytz
import streamlit as st
import yfinance as yf

try:  # requests vem com yfinance/streamlit; sem ele usamos urllib (stdlib)
    import requests as _requests
except Exception:  # pragma: no cover
    _requests = None

try:
    from scipy.special import ndtr as _ndtr
except Exception:
    _erf = np.frompyfunc(math.erf, 1, 1)

    def _ndtr(x):
        x = np.asarray(x, dtype=float)
        return 0.5 * (1.0 + _erf(x / math.sqrt(2.0)).astype(float))


st.set_page_config(page_title="Viés Macro 15M — RSI vs SMA + GEX", layout="wide",
                   initial_sidebar_state="expanded")

# ----------------------------------------------------------------------------
# Tema / CSS
# ----------------------------------------------------------------------------
UP, DOWN, AMBER = "#10b981", "#ef4444", "#f59e0b"
BG, CARD, BORDER, MUTED = "#0b1220", "rgba(255,255,255,.035)", "rgba(255,255,255,.10)", "rgba(230,237,247,.62)"

st.markdown(f"""
<style>
.stApp {{ background: radial-gradient(1200px 600px at 20% -10%, #12233f 0%, {BG} 55%); color:#e6edf7; }}
[data-testid="stSidebar"] {{ background:#0d1626; border-right:1px solid {BORDER}; }}
[data-testid="stMetricValue"] {{ font-size:1.35rem !important; }}
[data-testid="stMetricLabel"] {{ font-size:.82rem !important; color:{MUTED}; }}
h1 {{ font-size:1.9rem !important; letter-spacing:.02em; }}
.vm-hero{{border:1px solid {BORDER};border-radius:16px;padding:18px 22px;margin-bottom:12px;
  background:linear-gradient(135deg,rgba(255,255,255,.06),rgba(255,255,255,.015));
  box-shadow:0 10px 30px rgba(0,0,0,.35)}}
.vm-hero-top{{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:14px}}
.vm-kicker{{font-size:.7rem;letter-spacing:.09em;text-transform:uppercase;color:{MUTED}}}
.vm-verdict{{font-size:1.75rem;font-weight:800;line-height:1.1}}
.vm-score{{font-size:2.2rem;font-weight:800;line-height:1}}
.vm-score small{{font-size:.72rem;font-weight:500;color:{MUTED};display:block;letter-spacing:.05em}}
.vm-gauge{{position:relative;height:12px;border-radius:8px;margin:14px 0 4px;
  background:linear-gradient(90deg,{DOWN} 0%,{AMBER} 50%,{UP} 100%)}}
.vm-marker{{position:absolute;top:-5px;width:4px;height:22px;background:#fff;border-radius:2px;
  box-shadow:0 0 0 2px rgba(0,0,0,.45);transform:translateX(-50%)}}
.vm-scale{{display:flex;justify-content:space-between;font-size:.68rem;color:{MUTED}}}
.vm-badge{{display:inline-block;padding:3px 10px;border-radius:999px;border:1px solid {BORDER};
  background:rgba(255,255,255,.05);font-size:.75rem;margin:2px 4px 8px 0}}
.vm-card{{border:1px solid {BORDER};border-radius:14px;padding:13px 15px;background:{CARD};
  box-shadow:0 6px 18px rgba(0,0,0,.28);height:100%}}
.vm-card-title{{font-size:.8rem;font-weight:650}}
.vm-card-sub{{font-size:.67rem;color:{MUTED};margin-bottom:6px}}
.vm-pct{{font-size:1.9rem;font-weight:800;line-height:1.1}}
.vm-count{{font-size:.75rem;color:{MUTED};margin-left:6px}}
.vm-bar{{display:flex;height:8px;border-radius:6px;overflow:hidden;margin:8px 0 4px;background:rgba(255,255,255,.08)}}
.vm-legend{{display:flex;justify-content:space-between;font-size:.68rem}}
</style>""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Universo e constantes
# ----------------------------------------------------------------------------
TICKER_GROUPS: Dict[str, list] = {
    "Índices & ETFs": ["^GSPC", "^DJI", "^NDX", "SPY", "QQQ", "SMH", "IGV", "XLK", "XLC", "XLY", "HYG", "IEF", "SHY"],
    "Bancos & Financeiro": ["KBE", "KRE", "KBWB", "XLF"],
    "Ações": ["AAPL", "NVDA", "MSFT", "AMZN", "MU", "AMD", "TSLA"],
    "Forex": ["EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X", "NZDUSD=X", "AUDJPY=X", "NZDJPY=X", "USDCHF=X", "MXNUSD=X"],
    "Cripto": ["BTC-USD", "ETH-USD", "SOL-USD", "ICP-USD", "RENDER-USD", "FET-USD", "NEAR-USD"],
    "Volatilidade & Macro": ["^VIX", "DX-Y.NYB"],
}
TICKERS = [t for g in TICKER_GROUPS.values() for t in g]
GROUP_OF = {t: g for g, ts in TICKER_GROUPS.items() for t in ts}
VWAP_ELIGIBLE_TICKERS = {"SPY", "QQQ", "SMH", "IGV", "XLK", "XLC", "XLY", "XLF", "KBE", "KRE", "KBWB",
                         "HYG", "IEF", "SHY", "AAPL", "NVDA", "MSFT", "AMZN", "MU", "AMD", "TSLA"}
INVERTED_TICKERS = set()  # função de invertido removida a pedido dele
Z_CARD_EXCLUDED = {"^VIX", "DX-Y.NYB"}
LABELS = {"^GSPC": "US500", "^DJI": "US30", "^NDX": "USTECH100", "^VIX": "VIX", "DX-Y.NYB": "DXY", "IEF": "IEF", "SHY": "SHY"}
DEFAULT_RSS_WEIGHTS = {"^GSPC": 1.50, "^NDX": 1.50, "^VIX": 1.50, "DX-Y.NYB": 1.25,
                       "SPY": 1.25, "QQQ": 1.25, "HYG": 1.25, "XLF": 1.25}
GEX_UNIVERSE = ["QQQ", "SPY", "^NDX", "^SPX", "IWM", "DIA", "NVDA", "TSLA", "AAPL", "MSFT", "AMZN"]
GEX_DEFAULT = ["QQQ", "SPY", "^NDX", "^SPX"]

RSI_PERIOD, RSI_MA_PERIOD, EMA_30M_PERIOD = 14, 20, 8
BOP_PERIOD, RSI_5M_PERIOD, EMA_IND_PERIOD, Z_WINDOW = 14, 14, 20, 29
RTH_OPEN_ET, RTH_CLOSE_ET = time(9, 30), time(16, 0)
MACRO_REFRESH_S, GEX_REFRESH_S = 30, 300  # GEX/DEX: atualização a cada 5 minutos
SMA_FAST, SMA_MID, SMA_SLOW = 34, 89, 179
MA_TOL_DEFAULT = 25.0
MAX_DATA_DELAY_MIN = 3.0   # Yahoo atrasa; 1.0 zerava o placar com frequência
BAR_DURATION_S = 60.0
TIMEZONE_BRT = pytz.timezone("America/Sao_Paulo")
TIMEZONE_NY = pytz.timezone("America/New_York")
# Aquecimento mínimo: RSI Wilder precisa de >>14 barras p/ estabilizar; EMA20 idem.
# Usamos caudas generosas (mas limitadas) em vez do histórico inteiro.
TAIL_15M, TAIL_30M, TAIL_5M, TAIL_1M = 500, 300, 600, 900


def label(ticker: str) -> str:
    return LABELS.get(ticker, ticker.replace("=X", ""))


def stretch(fn, *args, **kwargs):
    try:
        return fn(*args, width="stretch", **kwargs)
    except TypeError:
        return fn(*args, use_container_width=True, **kwargs)


def _style_map(styler, func, subset):
    fn = getattr(styler, "map", None) or styler.applymap
    return fn(func, subset=subset)


# ============================================================================
# MÓDULO GEX
# ============================================================================
WEIGHT_VOLUME, WEIGHT_OI, DEFAULT_RATE = "volume", "oi", 0.045
SQRT_2PI = math.sqrt(2.0 * math.pi)
YEAR_S = 365.0 * 24.0 * 3600.0
T_FLOOR = 15.0 * 60.0 / YEAR_S
MIN_IV, MAX_IV, GRID_POINTS = 0.02, 3.0, 161
MAX_SYMBOL_WORKERS, MAX_CHAIN_WORKERS = 3, 3
YF_RETRIES, YF_BACKOFF, YF_MIN_GAP = 4, 0.8, 0.15
_YF_LOCK = threading.Lock()
GEX_DIVIDEND_YIELD = {"SPY": 0.013, "^SPX": 0.013, "^GSPC": 0.013, "QQQ": 0.006, "^NDX": 0.007,
                      "IWM": 0.012, "DIA": 0.017, "NVDA": 0.0003, "TSLA": 0.0,
                      "AAPL": 0.005, "MSFT": 0.007, "AMZN": 0.0}


def bsm_gamma(S, K, T, sigma, r, q):
    vol_t = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / vol_t
    return np.exp(-q * T) * np.exp(-0.5 * d1 ** 2) / (SQRT_2PI * S * vol_t)


def bsm_delta(S, K, T, sigma, r, q, is_call):
    """Delta BSM com dividend yield: call = e^{-qT} N(d1); put = -e^{-qT} N(-d1).
    Já vem com sinal (call +, put -), pronto para o DEX."""
    vol_t = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / vol_t
    disc_q = np.exp(-q * T)
    return np.where(is_call, disc_q * _ndtr(d1), -disc_q * _ndtr(-d1))


def bsm_price(S, K, T, sigma, r, q, is_call):
    vol_t = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / vol_t
    d2 = d1 - vol_t
    disc_q, disc_r = np.exp(-q * T), np.exp(-r * T)
    call = S * disc_q * _ndtr(d1) - K * disc_r * _ndtr(d2)
    put = K * disc_r * _ndtr(-d2) - S * disc_q * _ndtr(-d1)
    return np.where(is_call, call, put)


def implied_vol(price, S, K, T, r, q, is_call, iters: int = 50) -> np.ndarray:
    """IV por bisseção vetorizada (50 iterações, como no código original).
    NaN quando o preço está fora dos limites do BSM."""
    price = np.asarray(price, dtype=float)
    K = np.asarray(K, dtype=float)
    is_call = np.asarray(is_call, dtype=bool)
    lo = np.full(price.shape, MIN_IV)
    hi = np.full(price.shape, MAX_IV)
    valid = np.isfinite(price) & (price >= bsm_price(S, K, T, lo, r, q, is_call)) \
        & (price <= bsm_price(S, K, T, hi, r, q, is_call))
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        too_high = bsm_price(S, K, T, mid, r, q, is_call) > price
        hi = np.where(too_high, mid, hi)
        lo = np.where(too_high, lo, mid)
    return np.where(valid, 0.5 * (lo + hi), np.nan)


def years_to_close(expiry: str, now_ny: pd.Timestamp) -> float:
    exp_close = pd.Timestamp(expiry).tz_localize(TIMEZONE_NY) + pd.Timedelta(hours=16)
    return max((exp_close - now_ny).total_seconds() / YEAR_S, T_FLOOR)


def gex_regime(gex_total: float) -> str:
    if gex_total is None or not np.isfinite(gex_total) or abs(gex_total) < 1e5:
        return "NEUTRO"
    return "GAMMA POSITIVO (estabiliza)" if gex_total > 0 else "GAMMA NEGATIVO (amplifica)"


def _gex_get_spot(tk: yf.Ticker) -> float:
    try:
        fi = tk.fast_info
        try:
            v = float(fi["last_price"])
        except Exception:
            v = float(getattr(fi, "last_price"))
        if np.isfinite(v) and v > 0:
            return v
    except Exception:
        pass
    for kwargs in ({"period": "1d", "interval": "1m"}, {"period": "5d", "interval": "1d"}):
        try:
            h = tk.history(**kwargs).dropna(subset=["Close"])
            if not h.empty:
                v = float(h["Close"].iloc[-1])
                if np.isfinite(v) and v > 0:
                    return v
        except Exception:
            continue
    return float("nan")


# ---- Yahoo direto (fallback quando tk.options vem vazio) --------------------
# O yfinance às vezes retorna lista vazia de vencimentos (mudança de
# cookie/crumb ou rate limit). Este caminho fala direto com a API pública do
# Yahoo: cookie em fc.yahoo.com + crumb + query2.../v7/finance/options.
_YAHOO_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
             "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
_EXP_CACHE: Dict[str, Tuple[float, Tuple[str, ...], Dict[str, int]]] = {}
_EXP_CACHE_TTL_S = 900.0          # vencimentos mudam pouco: cache de 15 min
_DIRECT_CHAIN_CACHE: Dict[Tuple[str, str], Tuple[pd.DataFrame, pd.DataFrame, float]] = {}


class _YahooDirect:
    """Sessão com cookie+crumb para a API de opções do Yahoo.

    Usa requests se disponível; senão urllib + http.cookiejar (stdlib).
    429/5xx: backoff maior (2, 4, 8, 16s + jitter). 401/403: renova o crumb.
    """

    def __init__(self):
        self._crumb: Optional[str] = None
        self._lock = threading.Lock()
        if _requests is not None:
            self._session = _requests.Session()
            self._session.headers.update({"User-Agent": _YAHOO_UA})
            self._opener = None
        else:
            self._session = None
            jar = http.cookiejar.CookieJar()
            self._opener = urllib.request.build_opener(
                urllib.request.HTTPCookieProcessor(jar))

    def _http_get(self, url: str) -> Tuple[int, str]:
        if self._session is not None:
            resp = self._session.get(url, timeout=20)
            return resp.status_code, resp.text
        req = urllib.request.Request(url, headers={"User-Agent": _YAHOO_UA})
        try:
            with self._opener.open(req, timeout=20) as resp:
                return resp.status, resp.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode("utf-8", "replace")

    def _ensure_crumb(self, force: bool = False) -> str:
        with self._lock:
            if self._crumb and not force:
                return self._crumb
            # 1) cookie de sessão (a resposta em si não importa, só o Set-Cookie)
            try:
                self._http_get("https://fc.yahoo.com")
            except Exception:
                pass
            # 2) crumb
            status, text = self._http_get(
                "https://query1.finance.yahoo.com/v1/test/getcrumb")
            if status == 429:
                _time.sleep(5.0)
                status, text = self._http_get(
                    "https://query2.finance.yahoo.com/v1/test/getcrumb")
            crumb = (text or "").strip()
            if status != 200 or not crumb or "<" in crumb:
                raise RuntimeError(f"crumb do Yahoo falhou (HTTP {status})")
            self._crumb = crumb
            return crumb

    def get_options_json(self, symbol: str, date_ts: Optional[int] = None) -> dict:
        """JSON bruto de query2.../v7/finance/options/{symbol}[?date=ts]."""
        last_err = ""
        for attempt in range(YF_RETRIES):
            crumb = self._ensure_crumb(force=attempt > 0)
            url = ("https://query2.finance.yahoo.com/v7/finance/options/"
                   + urllib.parse.quote(symbol, safe="")
                   + "?crumb=" + urllib.parse.quote(crumb, safe=""))
            if date_ts:
                url += f"&date={int(date_ts)}"
            status, text = self._http_get(url)
            if status == 200:
                try:
                    return json.loads(text)
                except Exception as exc:
                    raise RuntimeError(f"resposta do Yahoo não é JSON válido: {exc}")
            last_err = f"HTTP {status}"
            if status in (401, 403):
                self._crumb = None       # força renovar cookie/crumb
            if status == 429 or status >= 500:
                _time.sleep(2.0 * (2 ** attempt) + random.uniform(0, 0.5))
                continue
            break
        raise RuntimeError(f"API direta do Yahoo falhou ({last_err})"
                           + (" — rate limit (429), tente em alguns minutos"
                              if "429" in last_err else ""))


_YAHOO_DIRECT = _YahooDirect()


def _exp_ts_to_str(ts: int) -> str:
    return pd.Timestamp(int(ts), unit="s", tz="UTC").tz_convert(TIMEZONE_NY).strftime("%Y-%m-%d")


def _exp_str_to_ts(exp: str) -> int:
    """Timestamp que o Yahoo espera em ?date= (meia-noite UTC do vencimento)."""
    return int(pd.Timestamp(exp, tz="UTC").timestamp())


def parse_yahoo_options_json(payload: dict) -> dict:
    """Extrai do JSON da API do Yahoo: vencimentos, spot e cadeias por vencimento.

    Retorna {"expirations": [str], "exp_ts": {exp: ts}, "spot": float,
             "chains": {exp: (calls_df, puts_df)}} com as mesmas colunas que o
    yfinance entrega (strike/bid/ask/lastPrice/volume/openInterest/
    impliedVolatility), para reaproveitar gex_prepare_expiry sem mudanças.
    """
    result = ((payload or {}).get("optionChain") or {}).get("result") or []
    if not result:
        err = ((payload or {}).get("optionChain") or {}).get("error")
        raise RuntimeError(f"API do Yahoo sem resultado de opções: {err}")
    node = result[0] or {}
    exp_ts: Dict[str, int] = {}
    for ts in node.get("expirationDates") or []:
        exp_ts[_exp_ts_to_str(int(ts))] = int(ts)
    spot = float("nan")
    quote = node.get("quote") or {}
    for key in ("regularMarketPrice", "postMarketPrice", "preMarketPrice"):
        try:
            v = float(quote.get(key))
        except (TypeError, ValueError):
            continue
        if np.isfinite(v) and v > 0:
            spot = v
            break
    chains: Dict[str, Tuple[pd.DataFrame, pd.DataFrame]] = {}
    for opt in node.get("options") or []:
        ts = opt.get("expirationDate")
        if not ts:
            continue
        exp = _exp_ts_to_str(int(ts))
        exp_ts.setdefault(exp, int(ts))

        def _df(rows):
            rows = rows or []
            cols = ("strike", "bid", "ask", "lastPrice", "volume",
                    "openInterest", "impliedVolatility")
            return pd.DataFrame([{c: r.get(c) for c in cols} for r in rows],
                                columns=list(cols))

        chains[exp] = (_df(opt.get("calls")), _df(opt.get("puts")))
    return {"expirations": sorted(exp_ts), "exp_ts": exp_ts,
            "spot": spot, "chains": chains}


def _gex_get_expirations(tk: yf.Ticker, symbol: str):
    """Vencimentos: cache -> yfinance -> API direta do Yahoo.

    Retorna (vencimentos, exp_ts, spot_direto, fonte, erro). A cadeia do
    primeiro vencimento vinda da API direta fica em _DIRECT_CHAIN_CACHE.
    """
    now = _time.time()
    cached = _EXP_CACHE.get(symbol)
    if cached and now - cached[0] < _EXP_CACHE_TTL_S and cached[1]:
        return cached[1], cached[2], float("nan"), "cache", ""
    # Cache vencido: guarda para usar se o Yahoo limitar (429) — a lista de
    # vencimentos muda pouco e a cadeia ainda é buscada ao vivo.
    stale = cached if cached and cached[1] else None

    erros = []
    # 1) yfinance (2 tentativas: se vier vazio, o fallback é mais rápido
    #    do que insistir no caminho que já falhou)
    for attempt in range(2):
        try:
            with _YF_LOCK:
                opts = tuple(tk.options or ())
                _time.sleep(YF_MIN_GAP)
            if opts:
                exp_ts = {e: _exp_str_to_ts(e) for e in opts}
                _EXP_CACHE[symbol] = (now, opts, exp_ts)
                return opts, exp_ts, float("nan"), "yfinance", ""
            erros.append("yfinance: lista vazia de vencimentos")
        except Exception as exc:
            erros.append(f"yfinance: {type(exc).__name__}: {exc}")
        for attr in ("_expirations", "_options"):
            try:
                setattr(tk, attr, {})
            except Exception:
                pass
        _time.sleep(YF_BACKOFF * (2 ** attempt) + random.uniform(0, 0.3))

    # 2) API direta do Yahoo (cookie + crumb)
    try:
        with _YF_LOCK:
            parsed = parse_yahoo_options_json(_YAHOO_DIRECT.get_options_json(symbol))
            _time.sleep(YF_MIN_GAP)
        exps = tuple(parsed["expirations"])
        if not exps:
            raise RuntimeError("API direta retornou zero vencimentos")
        for exp, chain in parsed["chains"].items():
            _DIRECT_CHAIN_CACHE[(symbol, exp)] = (chain[0], chain[1], parsed["spot"])
        _EXP_CACHE[symbol] = (now, exps, parsed["exp_ts"])
        return exps, parsed["exp_ts"], parsed["spot"], "api-direta", ""
    except Exception as exc:
        erros.append(f"api-direta: {exc}")
    if stale is not None:
        return stale[1], stale[2], float("nan"), "cache-vencido", ""
    return (), {}, float("nan"), "", " | ".join(erros)[:220]


def _gex_open_expirations(options, now_ny) -> List[str]:
    out = []
    for e in options:
        try:
            if pd.Timestamp(e).tz_localize(TIMEZONE_NY) + pd.Timedelta(hours=16) > now_ny:
                out.append(e)
        except Exception:
            continue
    return out


def _gex_fetch_chain(tk, symbol: str, exp: str, exp_ts: Dict[str, int]):
    """Cadeia de um vencimento: cache direto -> yfinance -> API direta."""
    cached = _DIRECT_CHAIN_CACHE.pop((symbol, exp), None)
    if cached is not None:
        return exp, cached[0], cached[1]
    last = None
    for attempt in range(2):
        try:
            ch = tk.option_chain(exp)
            if ch is not None and (not ch.calls.empty or not ch.puts.empty):
                return exp, ch.calls, ch.puts
            last = RuntimeError("yfinance retornou cadeia vazia")
        except Exception as exc:
            last = exc
        _time.sleep(YF_BACKOFF * (2 ** attempt) + random.uniform(0, 0.3))
    try:
        with _YF_LOCK:
            parsed = parse_yahoo_options_json(
                _YAHOO_DIRECT.get_options_json(symbol, exp_ts.get(exp) or _exp_str_to_ts(exp)))
            _time.sleep(YF_MIN_GAP)
        chain = parsed["chains"].get(exp)
        if chain is None and parsed["chains"]:
            chain = next(iter(parsed["chains"].values()))
        if chain is not None:
            return exp, chain[0], chain[1]
        raise RuntimeError("API direta sem cadeia para o vencimento")
    except Exception as exc:
        raise RuntimeError(f"cadeia {exp}: yfinance falhou ({last}); api-direta falhou ({exc})")


_NUM_COLS = ("strike", "bid", "ask", "lastPrice", "volume", "openInterest", "impliedVolatility")


def gex_prepare_expiry(calls, puts, spot, T, r, q, window_pct) -> pd.DataFrame:
    frames = []
    for is_call, df in ((True, calls), (False, puts)):
        if df is None or df.empty:
            continue
        d = df.copy()
        for c in _NUM_COLS:
            if c not in d.columns:
                d[c] = np.nan
            d[c] = pd.to_numeric(d[c], errors="coerce")
        d["volume"] = d["volume"].fillna(0.0)
        d["openInterest"] = d["openInterest"].fillna(0.0)
        d = d[d["strike"].notna() & (d["strike"] > 0)]
        d = d[(d["strike"] / spot).between(1 - window_pct, 1 + window_pct)]
        d = d[(d["bid"].fillna(0) > 0) | (d["ask"].fillna(0) > 0)]
        if d.empty:
            continue
        two_sided = (d["bid"] > 0) & (d["ask"] >= d["bid"])
        mid = ((d["bid"] + d["ask"]) / 2.0).where(two_sided)
        iv_mid = implied_vol(mid.to_numpy(dtype=float), spot, d["strike"].to_numpy(dtype=float),
                             T, r, q, np.full(len(d), is_call))
        iv_yahoo = d["impliedVolatility"].where(d["impliedVolatility"].between(MIN_IV, MAX_IV))
        iv = pd.Series(iv_mid, index=d.index).fillna(iv_yahoo)
        out = pd.DataFrame({"strike": d["strike"].astype(float), "is_call": is_call, "iv": iv,
                            "volume": d["volume"].astype(float),
                            "oi": d["openInterest"].astype(float)}).dropna(subset=["iv"])
        frames.append(out)
    if not frames:
        return pd.DataFrame(columns=["strike", "is_call", "iv", "volume", "oi"])
    return pd.concat(frames, ignore_index=True)


def zero_gamma_from_profile(grid, prof, spot) -> float:
    s = np.sign(prof)
    idx = np.where(s[:-1] * s[1:] < 0)[0]
    if len(idx) == 0:
        return float("nan")
    i = idx[np.argmin(np.abs(grid[idx] - spot))]
    return float(grid[i] - prof[i] * (grid[i + 1] - grid[i]) / (prof[i + 1] - prof[i]))


def gex_aggregate(contracts, spot, r, q, window_pct) -> dict:
    K = contracts["strike"].to_numpy(dtype=float)
    iv = contracts["iv"].to_numpy(dtype=float)
    T = contracts["T"].to_numpy(dtype=float)
    sign = np.where(contracts["is_call"].to_numpy(dtype=bool), 1.0, -1.0)
    sw = sign * contracts["w"].to_numpy(dtype=float) * 100.0
    # GEX (original): ±Gamma × peso × 100 × S² × 0,01  (calls +, puts -)
    gex_c = bsm_gamma(spot, K, T, iv, r, q) * sw * spot ** 2 * 0.01
    # DEX: delta BSM já com sinal (call +, put -) × peso × 100 × spot (US$)
    is_call = contracts["is_call"].to_numpy(dtype=bool)
    dex_c = (bsm_delta(spot, K, T, iv, r, q, is_call)
             * contracts["w"].to_numpy(dtype=float) * 100.0 * spot)
    tab = contracts.assign(gex=gex_c, dex=dex_c)
    by_strike = (tab.assign(side=np.where(tab["is_call"], "call", "put"))
                 .pivot_table(index="strike", columns="side", values="gex", aggfunc="sum", fill_value=0.0)
                 .reindex(columns=["call", "put"], fill_value=0.0).sort_index())
    dex_by_strike = (tab.assign(side=np.where(tab["is_call"], "dex_call", "dex_put"))
                     .pivot_table(index="strike", columns="side", values="dex", aggfunc="sum", fill_value=0.0)
                     .reindex(columns=["dex_call", "dex_put"], fill_value=0.0).sort_index())
    by_strike = by_strike.join(dex_by_strike, how="outer").fillna(0.0).sort_index()
    by_expiry = tab.groupby("exp")["gex"].sum().to_dict()
    calls_up = by_strike.loc[by_strike.index >= spot, "call"]
    puts_dn = by_strike.loc[by_strike.index <= spot, "put"]
    call_wall = float(calls_up.idxmax()) if (not calls_up.empty and calls_up.max() > 0) else float("nan")
    put_wall = float(puts_dn.idxmin()) if (not puts_dn.empty and puts_dn.min() < 0) else float("nan")

    # Varredura de spot em blocos: limita a matriz a (bloco x contratos),
    # em vez de alocar grid inteiro x contratos de uma vez.
    w = max(window_pct, 0.02)
    grid = np.linspace(spot * (1 - w), spot * (1 + w), GRID_POINTS)
    prof = np.empty_like(grid)
    block = 32
    for start in range(0, len(grid), block):
        S = grid[start:start + block, None]
        prof[start:start + block] = (
            bsm_gamma(S, K[None, :], T[None, :], iv[None, :], r, q) * sw[None, :] * S ** 2 * 0.01
        ).sum(axis=1)
    return {"by_strike": by_strike,
            "by_expiry": {k: float(v) for k, v in by_expiry.items()},
            "call_wall": call_wall, "put_wall": put_wall,
            "zero_gamma": zero_gamma_from_profile(grid, prof, spot),
            "gex_total": float(gex_c.sum()),
            "dex_total": float(dex_c.sum()),
            "dex_call_total": float(dex_c[is_call].sum()),
            "dex_put_total": float(dex_c[~is_call].sum()),
            "profile": pd.DataFrame({"spot": grid, "gex": prof})}


def _gex_empty(symbol, error="") -> dict:
    return {"symbol": symbol, "spot": float("nan"), "call_wall": float("nan"),
            "put_wall": float("nan"), "zero_gamma": float("nan"), "gex_total": 0.0,
            "by_strike": pd.DataFrame(columns=["call", "put", "dex_call", "dex_put"]),
            "expirations": [], "n_contracts": 0, "error": error, "by_expiry": {},
            "dex_total": 0.0, "dex_call_total": 0.0, "dex_put_total": 0.0, "source": "",
            "profile": pd.DataFrame(columns=["spot", "gex"]), "weight_used": "",
            "dte_days": float("nan")}


def gex_calculate_one(symbol, r=DEFAULT_RATE, max_expirations=1, weight_mode=WEIGHT_VOLUME,
                      window_pct=0.10, pool=None) -> dict:
    res = _gex_empty(symbol)
    try:
        tk = yf.Ticker(symbol)
        now_ny = pd.Timestamp.now(tz=TIMEZONE_NY)
        all_exps, exp_ts, spot_direto, fonte, exp_err = _gex_get_expirations(tk, symbol)
        if not all_exps:
            res["error"] = exp_err or "Yahoo não retornou vencimentos"
            return res
        open_exps = _gex_open_expirations(all_exps, now_ny)
        if not open_exps:
            res["error"] = "todos os vencimentos retornados já expiraram"
            return res
        exps = open_exps[:max(1, int(max_expirations))]
        # spot da API direta (se veio) evita uma chamada extra ao Yahoo
        spot = spot_direto if np.isfinite(spot_direto) and spot_direto > 0 else _gex_get_spot(tk)
        if not np.isfinite(spot) or spot <= 0:
            res["error"] = "spot indisponível"
            return res
        own_pool = pool is None
        ex = pool or ThreadPoolExecutor(max_workers=MAX_CHAIN_WORKERS)
        try:
            chains = list(ex.map(lambda e: _gex_fetch_chain(tk, symbol, e, exp_ts), exps))
        finally:
            if own_pool:
                ex.shutdown(wait=False)
        q = GEX_DIVIDEND_YIELD.get(symbol, 0.0)
        pieces = []
        for exp, calls, puts in chains:
            T = years_to_close(exp, now_ny)
            d = gex_prepare_expiry(calls, puts, spot, T, r, q, window_pct)
            if d.empty:
                continue
            d["T"], d["exp"] = T, exp
            pieces.append(d)
        if not pieces:
            res.update(spot=spot, error="cadeia vazia após filtros (sem cotação/IV válida)")
            return res
        contracts = pd.concat(pieces, ignore_index=True)
        notes = []
        if fonte == "api-direta":
            notes.append("vencimentos via API direta do Yahoo (yfinance retornou vazio)")
        weight_used = WEIGHT_OI if weight_mode == WEIGHT_OI else WEIGHT_VOLUME
        if weight_used == WEIGHT_VOLUME and contracts["volume"].sum() <= 0:
            weight_used = WEIGHT_OI
            notes.append("volume zerado; usando Open Interest")
        contracts["w"] = contracts["volume"] if weight_used == WEIGHT_VOLUME else contracts["oi"]
        contracts = contracts[contracts["w"] > 0]
        if contracts.empty:
            res.update(spot=spot, expirations=exps, error="sem volume/OI nos strikes da janela")
            return res
        agg = gex_aggregate(contracts, spot, r, q, window_pct)
        used = sorted(contracts["exp"].unique())
        first = pd.Timestamp(used[0]).tz_localize(TIMEZONE_NY) + pd.Timedelta(hours=16)
        dte = max((first - now_ny).total_seconds() / 86400.0, 0.0)
        if dte > 1.5:
            notes.append(f"vencimento mais próximo é {used[0]} (não é 0DTE)")
        res.update(agg)
        res.update(spot=spot, expirations=used, n_contracts=int(len(contracts)),
                   weight_used=weight_used, dte_days=float(dte), source=fonte,
                   error=" / ".join(notes))
        return res
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {exc}"[:160]
        return res


def gex_calculate_many(symbols, r=DEFAULT_RATE, max_expirations=1,
                       weight_mode=WEIGHT_VOLUME, window_pct=0.10) -> Dict[str, dict]:
    symbols = list(dict.fromkeys(symbols))
    if not symbols:
        return {}
    with ThreadPoolExecutor(max_workers=MAX_SYMBOL_WORKERS) as outer, \
            ThreadPoolExecutor(max_workers=MAX_CHAIN_WORKERS) as inner:
        futs = {s: outer.submit(gex_calculate_one, s, r, max_expirations, weight_mode, window_pct, inner)
                for s in symbols}
        return {s: f.result() for s, f in futs.items()}


# ============================================================================
# Estilos de tabela
# ============================================================================
def hl_status(v):
    if v in ("ACIMA DA MÉDIA", "ACIMA"):
        return f"background-color: rgba(16,185,129,0.25); color: {UP}; font-weight: bold;"
    if v in ("ABAIXO DA MÉDIA", "ABAIXO"):
        return f"background-color: rgba(239,68,68,0.25); color: {DOWN}; font-weight: bold;"
    return ""


def hl_sign(v):
    if pd.isna(v):
        return ""
    return f"color: {UP}; font-weight: bold;" if v > 0 else (f"color: {DOWN}; font-weight: bold;" if v < 0 else "")


def hl_event(v):
    if "CIMA" in str(v):
        return f"color: {UP}; font-weight: bold;"
    if "BAIXO" in str(v):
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
    return f"color: {UP}; font-weight: bold;" if v == "SIM" else (f"color: {DOWN}; font-weight: bold;" if v == "NÃO" else "")


def hl_signal(v):
    if v == "ALTA":
        return f"background-color: rgba(16,185,129,0.25); color: {UP}; font-weight: bold;"
    if v == "BAIXA":
        return f"background-color: rgba(239,68,68,0.25); color: {DOWN}; font-weight: bold;"
    return ""


# ============================================================================
# Cálculos do dashboard macro
# ============================================================================
def calculate_rsi_wilder(series: pd.Series, period: int = 14) -> pd.Series:
    """RSI de Wilder com seed correto: média simples dos primeiros `period`
    ganhos/perdas e, a partir daí, suavização de Wilder
    avg = (avg*(period-1) + atual)/period. (ewm desde o início subestima o
    aquecimento e desloca os primeiros valores.)"""
    values = series.astype(float).to_numpy()
    out = np.full(len(values), np.nan)
    if len(values) <= period:
        return pd.Series(out, index=series.index)
    delta = np.diff(values)
    gains = np.where(delta > 0, delta, 0.0)
    losses = np.where(delta < 0, -delta, 0.0)
    avg_gain = gains[:period].mean()
    avg_loss = losses[:period].mean()

    def rsi_from(ag, al):
        if al == 0:
            return 50.0 if ag == 0 else 100.0
        return 100.0 - 100.0 / (1.0 + ag / al)

    out[period] = rsi_from(avg_gain, avg_loss)
    for i in range(period, len(delta)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        out[i + 1] = rsi_from(avg_gain, avg_loss)
    return pd.Series(out, index=series.index)


def calculate_bop(df: pd.DataFrame, period: int = BOP_PERIOD) -> pd.Series:
    rng = (df["High"] - df["Low"]).astype(float)
    zero_rng = rng <= 0
    raw = ((df["Close"] - df["Open"]).astype(float) / rng.where(~zero_rng)).where(~zero_rng, 0.0)
    return raw.rolling(period, min_periods=period).mean()


def _normalize_tz(df: pd.DataFrame, tz=TIMEZONE_BRT) -> pd.DataFrame:
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(tz)
    else:
        df.index = df.index.tz_convert(tz)
    return df


def compute_5m_metrics(df_5m, now_brt, closed_only, sign):
    nan3 = (np.nan, np.nan, np.nan)
    need = ["Open", "High", "Low", "Close"]
    if df_5m is None or df_5m.empty or not set(need).issubset(df_5m.columns):
        return nan3
    d = df_5m.dropna(subset=need).tail(TAIL_5M).copy()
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


def compute_sma_stack_1m(df_1m, now_ny, closed_only):
    nan4 = (np.nan, np.nan, np.nan, np.nan)
    if df_1m is None or df_1m.empty or "Close" not in df_1m.columns:
        return nan4
    d = df_1m.dropna(subset=["Close"]).tail(TAIL_1M).copy()
    if d.empty:
        return nan4
    d = _normalize_tz(d, TIMEZONE_NY)
    if closed_only:
        d = d[d.index < now_ny.floor("min")]
    closes = d["Close"].astype(float)
    if len(closes) < SMA_SLOW:
        return nan4
    tail = closes.to_numpy()
    return (float(tail[-1]), float(tail[-SMA_FAST:].mean()),
            float(tail[-SMA_MID:].mean()), float(tail[-SMA_SLOW:].mean()))


def classify_ma_alignment(price, s34, s89, s179, ema30, tol_pct) -> Dict[str, object]:
    out: Dict[str, object] = {"signal": "SEM DADOS", "order": "-", "spacing": "-", "ema": "-",
                              "g1": np.nan, "g2": np.nan, "dev": np.nan}
    if not np.all(np.isfinite([price, s34, s89, s179, ema30])):
        return out
    g1, g2 = s34 - s89, s89 - s179
    out.update(g1=g1, g2=g2)
    if price > s34 > s89 > s179:
        side = "ALTA"
    elif price < s34 < s89 < s179:
        side = "BAIXA"
    else:
        out.update(signal="-", order="✗")
        return out
    mean_gap = (abs(g1) + abs(g2)) / 2.0
    dev = abs(abs(g1) - abs(g2)) / mean_gap * 100.0
    levels = [price, s34, s89, s179]
    ema_ok = min(levels) > ema30 if side == "ALTA" else max(levels) < ema30
    spacing_ok = dev <= tol_pct
    out.update(order=side, dev=dev, spacing="✓" if spacing_ok else "✗",
               ema="✓" if ema_ok else "✗",
               signal=side if (spacing_ok and ema_ok) else "-")
    return out


def _beep_wav(freq=880.0, dur=0.22, repeats=3, sr=22050) -> bytes:
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    tone = (0.5 * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)
    gap = np.zeros(int(sr * 0.12), dtype=np.int16)
    pcm = np.concatenate([np.concatenate([tone, gap]) for _ in range(repeats)])
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def _vs(a, b) -> str:
    if pd.isna(a) or pd.isna(b) or a == b:
        return "-"
    return "ACIMA" if a > b else "ABAIXO"


def zscore_last(series: pd.Series, window: int = Z_WINDOW) -> float:
    """Z da última observação contra as `window` anteriores (sem incluí-la)."""
    s = series.replace([np.inf, -np.inf], np.nan).dropna()
    if len(s) < window + 1:
        return np.nan
    base = s.iloc[-(window + 1):-1]
    sd = base.std(ddof=1)
    if not np.isfinite(sd) or sd <= 0:
        return np.nan
    return float((s.iloc[-1] - base.mean()) / sd)


def zscore_today(price_now: float, closes_prev: pd.Series, window: int = Z_WINDOW) -> float:
    """Z clássico e estável: sigma dos `window` retornos diários COMPLETOS até
    D-1 (congelado no pregão); z = retorno de hoje vs Close[D-1] / sigma.
    Sem subtrair média. Retorna NaN sem histórico suficiente."""
    closes = closes_prev.astype(float).dropna()
    if len(closes) < window + 1 or not np.isfinite(price_now) or price_now <= 0:
        return np.nan
    rets = np.log(closes / closes.shift(1)).replace([np.inf, -np.inf], np.nan).dropna()
    if len(rets) < window:
        return np.nan
    sigma = float(rets.iloc[-window:].std(ddof=1))
    close_d1 = float(closes.iloc[-1])
    if not np.isfinite(sigma) or sigma <= 0 or close_d1 <= 0:
        return np.nan
    return float(np.log(price_now / close_d1) / sigma)


def log_range_return(high, low) -> pd.Series:
    rng = (high - low).where(lambda s: s > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(rng / rng.shift(1))


def data_age_seconds(last_ts, now_utc) -> float:
    if last_ts is None or pd.isna(last_ts):
        return np.nan
    return max(0.0, float((now_utc - last_ts).total_seconds()))


def is_live(age_s, max_delay_min) -> bool:
    return bool(np.isfinite(age_s) and age_s <= max_delay_min * 60.0 + BAR_DURATION_S)


def _rss_regime(rss) -> Tuple[str, str]:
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


def calculate_risk_sentiment_score(contributions):
    valid = [(a, float(z), float(s), float(w)) for a, z, s, w in contributions
             if np.isfinite(z) and np.isfinite(s) and np.isfinite(w) and w > 0]
    if not valid:
        return np.nan, "SEM DADOS", "#888888", pd.DataFrame()
    weights = np.array([i[3] for i in valid]); signs = np.array([i[2] for i in valid])
    z_dir = signs * np.array([i[1] for i in valid])
    total_w = float(weights.sum()); n = len(valid)
    rss = float((weights * z_dir).sum() / total_w)
    regime, color = _rss_regime(rss)
    detail = pd.DataFrame([{
        "Ativo": i[0], "s_i": int(i[2]), "w_i": i[3], "Z_raw": i[1],
        "s_i * Z_i": i[2] * i[1],
        "Contrib. Pond.": i[3] * i[2] * i[1] / total_w,
        "Contrib. s/ Pond.": i[2] * i[1] / n,
    } for i in valid]).sort_values("Contrib. Pond.", ascending=False)
    return rss, regime, color, detail


def calculate_unweighted_rss(detail_df):
    if detail_df.empty:
        return np.nan, "SEM DADOS", "#888888"
    rss_eq = float(detail_df["s_i * Z_i"].mean())
    regime, color = _rss_regime(rss_eq)
    return rss_eq, regime, color


def _center_out_order(detail_df) -> List[str]:
    negatives = detail_df.loc[detail_df["s_i * Z_i"] < 0].sort_values("s_i * Z_i")["Ativo"].tolist()
    zeros = detail_df.loc[detail_df["s_i * Z_i"] == 0, "Ativo"].tolist()
    positives = detail_df.loc[detail_df["s_i * Z_i"] > 0].sort_values(
        "s_i * Z_i", ascending=False)["Ativo"].tolist()
    return negatives + zeros + positives


def build_rss_contribution_figure(detail_df, value_col="Contrib. Pond.") -> go.Figure:
    names = _center_out_order(detail_df)
    ordered = detail_df.set_index("Ativo").loc[names].reset_index()
    axis_title = ("Contribuição Ponderada para RSS_t" if value_col == "Contrib. Pond."
                  else "Contribuição sem Ponderação para RSS_t")
    colors = [UP if v >= 0 else DOWN for v in ordered[value_col]]
    fig = go.Figure(go.Bar(
        x=ordered["Ativo"], y=ordered[value_col], marker=dict(color=colors),
        text=[f"{z:+.2f}" for z in ordered["s_i * Z_i"]], textposition="outside",
        cliponaxis=False,
        customdata=np.column_stack([ordered["s_i * Z_i"], ordered["Z_raw"], ordered["w_i"]]),
        hovertemplate=("<b>%{x}</b><br>Contribuição RSS: %{y:+.4f}<br>"
                       "Z direcional (s_i·Z): %{customdata[0]:+.2f}<br>"
                       "Z bruto: %{customdata[1]:+.2f}<br>Peso w_i: %{customdata[2]:.2f}<extra></extra>")))
    fig.add_hline(y=0, line_width=1, line_dash="dash", line_color="rgba(255,255,255,0.25)")
    fig.update_layout(height=430, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(255,255,255,0.02)", margin=dict(l=10, r=10, t=30, b=10),
                      xaxis=dict(title="", type="category", categoryorder="array",
                                 categoryarray=names, tickangle=-45, tickfont=dict(size=10)),
                      yaxis=dict(title=axis_title, gridcolor="rgba(255,255,255,0.06)"),
                      font=dict(size=11), showlegend=False)
    return fig


def _is_ny_rth_open(now_ny) -> bool:
    return now_ny.weekday() < 5 and RTH_OPEN_ET <= now_ny.time() < RTH_CLOSE_ET


def calculate_rth_anchored_vwap(ticker, df_1m, now_ny, closed_only, is_inverted):
    if ticker not in VWAP_ELIGIBLE_TICKERS:
        return np.nan, np.nan
    required = {"High", "Low", "Close", "Volume"}
    if df_1m is None or df_1m.empty or not required.issubset(df_1m.columns):
        return np.nan, np.nan
    d = df_1m.dropna(subset=list(required)).tail(TAIL_1M).copy()
    if d.empty:
        return np.nan, np.nan
    d = _normalize_tz(d, TIMEZONE_NY)
    if closed_only and _is_ny_rth_open(now_ny):
        d = d[d.index < now_ny.floor("min")]
    if d.empty:
        return np.nan, np.nan
    rth = d[(d.index.time >= RTH_OPEN_ET) & (d.index.time < RTH_CLOSE_ET)]
    if rth.empty:
        return np.nan, np.nan
    session = rth[rth.index.date == rth.index[-1].date()]
    session = session[session["Volume"] > 0]
    if session.empty:
        return np.nan, np.nan
    vol = session["Volume"].astype(float)
    cum_vol = vol.sum()
    if not np.isfinite(cum_vol) or cum_vol <= 0:
        return np.nan, np.nan
    tp = (session["High"].astype(float) + session["Low"].astype(float)
          + session["Close"].astype(float)) / 3.0
    vwap_val = float((tp * vol).sum() / cum_vol)
    last_close = float(session["Close"].iloc[-1])
    if not np.isfinite(vwap_val) or not np.isfinite(last_close):
        return np.nan, np.nan
    raw_above = bool(last_close > vwap_val)
    return vwap_val, (not raw_above) if is_inverted else raw_above


def _extract_ticker_df(raw_data, ticker, total_tickers) -> pd.DataFrame:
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


def _safe_download(tickers, **kwargs) -> pd.DataFrame:
    if not tickers:
        return pd.DataFrame()
    try:
        return yf.download(tickers=tickers, group_by="ticker", threads=True,
                           progress=False, auto_adjust=False, **kwargs)
    except Exception:
        return pd.DataFrame()


def _last_bar_utc(df_1m):
    if df_1m is None or df_1m.empty or "Close" not in df_1m.columns:
        return pd.NaT
    d1 = df_1m.dropna(subset=["Close"])
    if d1.empty:
        return pd.NaT
    t_last = d1.index[-1]
    return t_last.tz_localize("UTC") if t_last.tzinfo is None else t_last.tz_convert("UTC")


@st.cache_data(ttl=MACRO_REFRESH_S - 5, show_spinner=False)
def fetch_and_process_data(tickers, rsi_len, ma_len, include_extended, closed_only):
    """Downloads dos 5 intervalos EM PARALELO (antes sequenciais)."""
    jobs = {
        "daily": dict(period="60d", interval="1d"),
        "15m": dict(period="10d", interval="15m", prepost=include_extended),
        "30m": dict(period="10d", interval="30m", prepost=include_extended),
        "5m": dict(period="5d", interval="5m", prepost=include_extended),
        "1m": dict(period="2d", interval="1m", prepost=include_extended),
    }
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = {k: pool.submit(_safe_download, list(tickers), **kw) for k, kw in jobs.items()}
        raw = {k: f.result() for k, f in futures.items()}

    if raw["15m"].empty:
        raise RuntimeError("Falha ao baixar dados do Yahoo Finance")

    processed: Dict[str, pd.DataFrame] = {}
    now_brt = pd.Timestamp.now(tz=TIMEZONE_BRT)
    now_ny = pd.Timestamp.now(tz=TIMEZONE_NY)
    today_ny = now_ny.tz_localize(None).normalize()

    for ticker in tickers:
        try:
            is_inverted = ticker in INVERTED_TICKERS
            sign = -1.0 if is_inverted else 1.0
            daily_change_pct = np.nan
            z_amp = np.nan
            closes_prev = pd.Series(dtype=float)

            df_d = _extract_ticker_df(raw["daily"], ticker, len(tickers))
            if not df_d.empty and "Close" in df_d.columns:
                df_d = df_d.dropna(subset=["Close"]).copy()
                pct_live = df_d["Close"].pct_change() * 100.0
                if len(pct_live.dropna()) >= 1:
                    daily_change_pct = float(pct_live.dropna().iloc[-1])
                idx = df_d.index
                if idx.tz is not None:
                    idx = idx.tz_convert(TIMEZONE_NY)
                session_dates = idx.tz_localize(None).normalize()
                prev_mask = session_dates < today_ny
                closes_prev = df_d.loc[prev_mask, "Close"].astype(float)
                df_z = df_d[prev_mask] if closed_only else df_d
                if {"High", "Low"}.issubset(df_z.columns):
                    z_amp = zscore_last(log_range_return(df_z["High"], df_z["Low"]), 20)

            above_ema8_30m, ema8_30m_level = np.nan, np.nan
            df_30m = _extract_ticker_df(raw["30m"], ticker, len(tickers))
            if not df_30m.empty and "Close" in df_30m.columns:
                df_30m = df_30m.dropna(subset=["Close"]).tail(TAIL_30M).copy()
                if not df_30m.empty:
                    df_30m = _normalize_tz(df_30m, TIMEZONE_BRT)
                    if closed_only:
                        df_30m = df_30m[df_30m.index < now_brt.floor("30min")]
                    if len(df_30m) >= EMA_30M_PERIOD:
                        ema8 = df_30m["Close"].ewm(span=EMA_30M_PERIOD, adjust=False,
                                                    min_periods=EMA_30M_PERIOD).mean().iloc[-1]
                        last_close_30m = df_30m["Close"].iloc[-1]
                        if pd.notna(ema8):
                            ema8_30m_level = float(ema8)
                        if pd.notna(ema8) and pd.notna(last_close_30m):
                            raw_above = bool(last_close_30m > ema8)
                            above_ema8_30m = (not raw_above) if is_inverted else raw_above

            df_1m = _extract_ticker_df(raw["1m"], ticker, len(tickers))
            last_1m_ts = _last_bar_utc(df_1m)
            vwap_rth, above_vwap_rth = calculate_rth_anchored_vwap(
                ticker, df_1m, now_ny=now_ny, closed_only=closed_only, is_inverted=is_inverted)
            px_1m, sma34_1m, sma89_1m, sma179_1m = compute_sma_stack_1m(df_1m, now_ny, closed_only)

            df_5m = _extract_ticker_df(raw["5m"], ticker, len(tickers))
            bop_5m, bop_ema_5m, rsi_5m = compute_5m_metrics(df_5m, now_brt, closed_only, sign)

            df = _extract_ticker_df(raw["15m"], ticker, len(tickers))
            if df.empty or "Close" not in df.columns:
                continue
            df = df.dropna(subset=["Close"]).tail(TAIL_15M).copy()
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
            df["RSI_EMA"] = rsi.ewm(span=EMA_IND_PERIOD, adjust=False,
                                    min_periods=EMA_IND_PERIOD).mean()
            df = df.dropna(subset=["RSI", "RSI_MA"])
            if len(df) < 2:
                continue

            # Z igual à planilha DESVIO-SAZIONAL QQQ: 29 retornos log completos até D-1, sem média
            z_raw = zscore_today(float(df["Close"].iloc[-1]), closes_prev, Z_WINDOW)
            # Z da abertura (gap): abertura de hoje vs base D-1, mesmo sigma29
            # congelado. É o z do backtest de viés (QQQ desde 1999).
            z_open, base_d1, sigma29, open_hoje = np.nan, np.nan, np.nan, np.nan
            if not df_d.empty and {"Open", "Close"}.issubset(df_d.columns) \
                    and len(closes_prev) >= Z_WINDOW + 1:
                idx_d = df_d.index
                if idx_d.tz is not None:
                    idx_d = idx_d.tz_convert(TIMEZONE_NY)
                datas_d = idx_d.tz_localize(None).normalize()
                hoje_d = df_d[datas_d == today_ny]
                rets_d = np.log(closes_prev / closes_prev.shift(1)).dropna()
                if not hoje_d.empty and len(rets_d) >= Z_WINDOW:
                    open_hoje = float(hoje_d["Open"].iloc[0])
                    base_d1 = float(closes_prev.iloc[-1])
                    sigma29 = float(rets_d.iloc[-Z_WINDOW:].std(ddof=1))
                    if open_hoje > 0 and base_d1 > 0 and sigma29 > 0:
                        z_open = float(np.log(open_hoje / base_d1) / sigma29)

            df["Spread"] = df["RSI"] - df["RSI_MA"]
            df["Acima_Media"] = df["RSI"] > df["RSI_MA"]
            df["Daily_Change_Pct"] = daily_change_pct
            df["Above_EMA8_30m"] = above_ema8_30m
            df["VWAP_RTH"] = vwap_rth
            df["Above_VWAP_RTH"] = above_vwap_rth
            df["Z_Open"] = z_open
            df["Base_D1"] = base_d1
            df["Sigma29"] = sigma29
            df["Open_Hoje"] = open_hoje
            df["Z_Raw_20d"] = z_raw
            df["Z_Score_20d"] = z_raw
            df["Z_Score_Amp_20d"] = z_amp
            df["Last_1m_UTC"] = last_1m_ts
            df["BOP_5m"], df["BOP_EMA_5m"], df["RSI_5m"] = bop_5m, bop_ema_5m, rsi_5m
            df["Px_1m"], df["SMA34_1m"] = px_1m, sma34_1m
            df["SMA89_1m"], df["SMA179_1m"] = sma89_1m, sma179_1m
            df["EMA8_30m_Lvl"] = ema8_30m_level
            processed[ticker] = df
        except Exception:
            continue

    if not processed:
        raise RuntimeError("Yahoo Finance retornou dados vazios")
    return processed


# ============================================================================
# Painel de resumo
# ============================================================================
def _tone(pct):
    if pct is None or not np.isfinite(pct):
        return "#888888"
    return UP if pct >= 60 else (DOWN if pct <= 40 else AMBER)


def _verdict(score):
    if score >= 70:
        return "RISK-ON FORTE", UP
    if score >= 55:
        return "RISK-ON", UP
    if score > 45:
        return "NEUTRO / DIVIDIDO", AMBER
    if score > 30:
        return "RISK-OFF", DOWN
    return "RISK-OFF FORTE", DOWN


def _breadth_card(title, subtitle, up, down, up_lbl="Acima", down_lbl="Abaixo") -> str:
    total = up + down
    if total == 0:
        return (f'<div class="vm-card"><div class="vm-card-title">{title}</div>'
                f'<div class="vm-card-sub">{subtitle}</div><div class="vm-pct">–</div></div>')
    pct = up / total * 100.0
    color = _tone(pct)
    return (f'<div class="vm-card"><div class="vm-card-title">{title}</div>'
            f'<div class="vm-card-sub">{subtitle}</div>'
            f'<div><span class="vm-pct" style="color:{color}">{pct:.0f}%</span>'
            f'<span class="vm-count">{up} de {total}</span></div>'
            f'<div class="vm-bar"><div style="width:{pct:.1f}%;background:{UP}"></div>'
            f'<div style="width:{100 - pct:.1f}%;background:{DOWN}"></div></div>'
            f'<div class="vm-legend"><span style="color:{UP}">▲ {up_lbl} {up}</span>'
            f'<span style="color:{DOWN}">▼ {down_lbl} {down}</span></div></div>')


BREADTH_KEYS = ["rsi_ma", "ema30", "vwap", "z", "bop0", "rsi50", "bop_ema", "rsi_ema"]


def breadth_pcts(signals: List[dict], group_equal: bool) -> Dict[str, float]:
    """signals: [{group, live, rsi_ma: True/False/None, ...}]. Só ativos ao vivo.
    group_equal=True: média das % por grupo (cada grupo pesa igual), reduzindo
    dupla contagem de ativos correlacionados (índices + SPY + QQQ etc.)."""
    out = {}
    live = [s for s in signals if s["live"]]
    for key in BREADTH_KEYS:
        vals = [(s["group"], s[key]) for s in live if s.get(key) is not None]
        if not vals:
            continue
        if not group_equal:
            out[key] = np.mean([1.0 if v else 0.0 for _, v in vals]) * 100.0
        else:
            by_group: Dict[str, list] = {}
            for g, v in vals:
                by_group.setdefault(g, []).append(1.0 if v else 0.0)
            out[key] = float(np.mean([np.mean(vs) for vs in by_group.values()])) * 100.0
    return out


def render_summary_panel(counts, score, rss_value, rss_regime, rss_color,
                         rss_eq_value, rss_eq_regime, rss_eq_color,
                         live_total, total, median_age_s):
    verdict, vcolor = _verdict(score)
    now = datetime.now(TIMEZONE_BRT).strftime("%H:%M:%S")
    rss_txt = f"{rss_value:+.2f}" if np.isfinite(rss_value) else "–"
    rss_eq_txt = f"{rss_eq_value:+.2f}" if np.isfinite(rss_eq_value) else "–"
    age_txt = f"{median_age_s:.0f}s" if np.isfinite(median_age_s) else "–"
    fresh_color = UP if live_total >= max(1, total * 0.6) else (AMBER if live_total > 0 else DOWN)

    st.markdown(
        f'<span class="vm-badge" style="color:{fresh_color}">● {live_total}/{total} ativos ao vivo</span>'
        f'<span class="vm-badge">atraso mediano da barra de 1m: {age_txt}</span>'
        f'<span class="vm-badge">atualizado {now} BRT</span>',
        unsafe_allow_html=True)

    hero = (
        '<div class="vm-hero"><div class="vm-hero-top">'
        '<div><div class="vm-kicker">Viés agregado do mercado</div>'
        f'<div class="vm-verdict" style="color:{vcolor}">{verdict}</div></div>'
        f'<div style="text-align:center"><div class="vm-kicker">RSS ponderado</div>'
        f'<div class="vm-score" style="color:{rss_color}">{rss_txt}<small>{rss_regime}</small></div></div>'
        f'<div style="text-align:center"><div class="vm-kicker">RSS sem ponderação</div>'
        f'<div class="vm-score" style="color:{rss_eq_color}">{rss_eq_txt}<small>{rss_eq_regime}</small></div></div>'
        f'<div style="text-align:right"><div class="vm-kicker">Placar 0–100</div>'
        f'<div class="vm-score" style="color:{vcolor}">{score:.0f}<small>de 100</small></div></div></div>'
        f'<div class="vm-gauge"><div class="vm-marker" style="left:{score:.1f}%"></div></div>'
        '<div class="vm-scale"><span>Risk-off</span><span>Neutro</span><span>Risk-on</span></div></div>')
    st.markdown(hero, unsafe_allow_html=True)

    # Divergência placar x RSS
    if np.isfinite(rss_value) and ((score >= 55 and rss_value <= -0.5) or (score <= 45 and rss_value >= 0.5)):
        st.warning(
            f"⚠️ Divergência: placar {score:.0f}/100 ({verdict}) contra RSS {rss_value:+.2f} "
            f"({rss_regime}). Breadth intradiário e z-scores diários apontam direções opostas — "
            "reduza o tamanho / exija confirmação extra.")

    cards = [
        ("RSI vs Média · 15m", "RSI acima da sua média", "rsi_ma", "Acima", "Abaixo"),
        ("Preço vs EMA 8 · 30m", "Fechamento acima da EMA", "ema30", "Acima", "Abaixo"),
        ("Preço vs VWAP RTH · 1m", "Ancorada 09:30 ET (ETFs/ações)", "vwap", "Acima", "Abaixo"),
        ("Z-Score retorno · 20d", "z direcional (IEF/SHY invertidos)", "z", "Positivos", "Negativos"),
        ("BOP(14) vs 0 · 5m", "BOP acima / abaixo de zero", "bop0", "Positivos", "Negativos"),
        ("RSI(14) vs 50 · 5m", "RSI acima / abaixo de 50", "rsi50", "Positivos", "Negativos"),
        ("BOP(14) vs EMA 20 · 5m", "BOP acima / abaixo da sua EMA", "bop_ema", "Positivos", "Negativos"),
        ("RSI(14) vs EMA 20 · 15m", "RSI acima / abaixo da sua EMA", "rsi_ema", "Positivos", "Negativos"),
    ]
    for row_start in (0, 4):
        cols = st.columns(4)
        for col, (title, sub, key, ul, dl) in zip(cols, cards[row_start:row_start + 4]):
            up, down = counts[key]
            col.markdown(_breadth_card(title, sub, up, down, ul, dl), unsafe_allow_html=True)
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)


# ============================================================================
# Alinhamento de médias
# ============================================================================
def render_ma_alignment_panel(ma_df, sound, tol_pct):
    live_sig = ma_df[(ma_df["Ao vivo"] == "SIM") & (ma_df["Sinal"].isin(["ALTA", "BAIXA"]))]
    current = set(zip(live_sig["Ativo"], live_sig["Sinal"]))
    prev = st.session_state.get("ma_alarm_active", set())
    new_events = sorted(current - prev)
    st.session_state["ma_alarm_active"] = current

    st.subheader(f"Alinhamento de médias · SMA {SMA_FAST}/{SMA_MID}/{SMA_SLOW} (1m) + EMA {EMA_30M_PERIOD} (30m)")
    ca, cb = st.columns(2)
    for col, side, color in ((ca, "ALTA", UP), (cb, "BAIXA", DOWN)):
        names = live_sig.loc[live_sig["Sinal"] == side, "Ativo"].tolist()
        col.markdown(
            f'<div class="vm-card"><div class="vm-card-title">Alinhamento de {side}</div>'
            f'<div class="vm-pct" style="color:{color}">{len(names)}</div>'
            f'<div class="vm-card-sub">{", ".join(names) if names else "nenhum ativo ao vivo"}</div></div>',
            unsafe_allow_html=True)

    if new_events:
        for asset, side in new_events:
            st.toast(f"{asset}: alinhamento de {side}", icon="🟢" if side == "ALTA" else "🔴")
        if sound:
            try:
                st.audio(_beep_wav(), format="audio/wav", autoplay=True)
            except TypeError:
                st.audio(_beep_wav(), format="audio/wav")

    with st.expander("Detalhe por ativo (todos)", expanded=bool(len(live_sig))):
        styled = _style_map(ma_df.style, hl_signal, ["Sinal"])
        styled = _style_map(styled, hl_live, ["Ao vivo"])
        styled = styled.format({
            "Preço 1m": "{:,.4f}", f"SMA {SMA_FAST}": "{:,.4f}", f"SMA {SMA_MID}": "{:,.4f}",
            f"SMA {SMA_SLOW}": "{:,.4f}", f"EMA {EMA_30M_PERIOD} (30m)": "{:,.4f}",
            f"Gap {SMA_FAST}-{SMA_MID}": "{:+,.4f}", f"Gap {SMA_MID}-{SMA_SLOW}": "{:+,.4f}",
            "Dif. espaçamento (%)": "{:.1f}"}, na_rep="-")
        stretch(st.dataframe, styled, hide_index=True, height=min(640, 38 + 35 * len(ma_df)))

    st.caption(
        f"ALTA = preço > SMA{SMA_FAST} > SMA{SMA_MID} > SMA{SMA_SLOW} (1m), espaçamentos ~iguais "
        f"(diferença ≤ {tol_pct:g}%, ajustável na sidebar) e tudo acima da EMA {EMA_30M_PERIOD} 30m. "
        "BAIXA = espelho. Leitura sem inversão. Alarme só na transição, ativos ao vivo.")


# ============================================================================
# Gráficos RSI
# ============================================================================
def fmt_price(ticker, price) -> str:
    if pd.isna(price):
        return "-"
    if ticker.endswith("=X") or ticker == "DX-Y.NYB":
        return f"{price:.{3 if 'JPY' in ticker else 4}f}"
    if ticker.startswith("^"):
        return f"{price:,.2f}"
    return f"${price:.4f}" if price < 1 else f"${price:,.2f}"


def chart_title(ticker, df) -> str:
    last = df.iloc[-1]
    above = bool(last["Acima_Media"])
    color, status = (UP, "▲ ACIMA") if above else (DOWN, "▼ ABAIXO")
    z_amp = last["Z_Score_Amp_20d"]
    z_txt = f"{z_amp:+.1f}" if pd.notna(z_amp) else "–"
    return f"<b>{label(ticker)}</b>  <span style=\"color:{color}\">{status}</span> · RSI {last['RSI']:.0f} · ZAmp {z_txt}"


def tick_config(x_labels, n_ticks=5):
    idx = np.unique(np.linspace(0, len(x_labels) - 1, n_ticks).round().astype(int))
    vals, texts, prev_day = [], [], None
    for i in idx:
        day, hm = x_labels[i].split(" ")
        texts.append(f"{day}<br>{hm}" if day != prev_day else hm)
        vals.append(x_labels[i]); prev_day = day
    return vals, texts


def build_group_figure(tickers, data_map, candles, ncols) -> go.Figure:
    n = len(tickers)
    nrows = int(np.ceil(n / ncols))
    v_spacing = 0.12 if nrows == 1 else min(0.08, 0.7 / (nrows - 1))
    fig = make_subplots(rows=nrows, cols=ncols,
                        subplot_titles=[chart_title(t, data_map[t]) for t in tickers],
                        vertical_spacing=v_spacing, horizontal_spacing=0.05)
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
            fig.add_hline(y=lvl, line_dash=dash, line_width=1,
                          line_color="rgba(255,255,255,0.18)", row=row, col=col)
        fig.add_trace(go.Scatter(x=x, y=ma, mode="lines", name="SMA",
                                 line=dict(color=AMBER, width=1.4, dash="dot"),
                                 hovertemplate="SMA %{y:.1f}<extra></extra>"), row=row, col=col)
        fig.add_trace(go.Scatter(x=x, y=np.where(above, rsi, ma), mode="lines", line=dict(width=0),
                                 fill="tonexty", fillcolor="rgba(16,185,129,0.28)", hoverinfo="skip"), row=row, col=col)
        fig.add_trace(go.Scatter(x=x, y=ma, mode="lines", line=dict(width=0), hoverinfo="skip"), row=row, col=col)
        fig.add_trace(go.Scatter(x=x, y=np.where(above, ma, rsi), mode="lines", line=dict(width=0),
                                 fill="tonexty", fillcolor="rgba(239,68,68,0.28)", hoverinfo="skip"), row=row, col=col)
        for state, seg_color in ((True, UP), (False, DOWN)):
            seg = above[1:] == state
            k = int(seg.sum())
            if k == 0:
                continue
            xs = np.empty(3 * k, dtype=object); ys = np.full(3 * k, np.nan)
            xs[0::3], xs[1::3], xs[2::3] = x[:-1][seg], x[1:][seg], x[1:][seg]
            ys[0::3], ys[1::3] = rsi[:-1][seg], rsi[1:][seg]
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", connectgaps=False,
                                     line=dict(color=seg_color, width=2), hoverinfo="skip"), row=row, col=col)
        fig.add_trace(go.Scatter(x=x, y=rsi, mode="markers", name="RSI",
                                 marker=dict(size=1, opacity=0),
                                 hovertemplate="RSI %{y:.1f}<extra></extra>"), row=row, col=col)
        fig.add_trace(go.Scatter(x=[x[-1]], y=[rsi[-1]], mode="markers", hoverinfo="skip",
                                 marker=dict(size=8, color=color, line=dict(color="#fff", width=1.2))), row=row, col=col)
        vals, texts = tick_config(x)
        fig.update_xaxes(type="category", categoryorder="array", categoryarray=list(x),
                         tickmode="array", tickvals=vals, ticktext=texts,
                         tickfont=dict(size=10), showgrid=False, row=row, col=col)
        fig.update_yaxes(range=[0, 100], tickvals=[30, 50, 70], tickfont=dict(size=10),
                         gridcolor="rgba(255,255,255,0.05)", zeroline=False, row=row, col=col)
    fig.update_layout(height=max(260, 275 * nrows), template="plotly_dark",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.02)",
                      margin=dict(l=10, r=10, t=45, b=10), hovermode="x unified",
                      showlegend=False, font=dict(size=11))
    fig.update_annotations(font_size=12)
    return fig


# ============================================================================
# Painel IV x desvio (z-score): probabilidade por desvio e "chance nula"
# ============================================================================
@st.cache_data(ttl=300, show_spinner=False)
def _iv_inputs():
    """IV de 1 dia (VIX1D p/ QQQ e NQ) e sigma histórico de 29 retornos.

    Quem precifica quem (VIX1D de 1 dia): o fechamento da véspera precifica
    o pregão de hoje; o VIX1D de hoje (intradiário ou fechamento) precifica
    o próximo pregão. Antes da abertura ainda não existe VIX1D de hoje, logo
    o último fechamento é a precificação de HOJE e a de amanhã ainda não
    existe -- trocar isso inverte os dias justamente na leitura pré-abertura.
    """
    out = {}
    agora_ny = pd.Timestamp.now(tz=TIMEZONE_NY)
    today_ny = agora_ny.tz_localize(None).normalize()
    pos_pregao = agora_ny.weekday() >= 5 or agora_ny.time() >= RTH_CLOSE_ET
    for ativo, iv_ticker in (("QQQ", "^VIX1D"), ("^NDX", "^VIX1D"),
                             ("^GSPC", "^VIX1D"), ("SPY", "^VIX1D")):
        try:
            iv_hist = yf.Ticker(iv_ticker).history(period="5d", interval="1d")["Close"].dropna()
            ohlc = yf.Ticker(ativo).history(period="60d", interval="1d").dropna(subset=["Close"])
            if len(iv_hist) < 2 or len(ohlc) < 32:
                raise ValueError("histórico insuficiente")
            def _datas(idx):
                if idx.tz is not None:
                    idx = idx.tz_convert(TIMEZONE_NY).tz_localize(None)
                return idx.normalize()
            iv_datas = _datas(iv_hist.index)
            datas = _datas(ohlc.index)
            closes = pd.Series(ohlc["Close"].to_numpy(dtype=float), index=datas)
            rets = np.log(closes / closes.shift(1)).dropna()
            bar_date = datas[-1]
            iv_date = iv_datas[-1]
            if pos_pregao:
                # Último pregão encerrado (hoje após o fechamento, ou sexta
                # no fim de semana): realizado dele contra a véspera, e o
                # VIX1D dele precificando o próximo pregão.
                # Sessão é o último dia útil até hoje, mesmo se a barra
                # diária do Yahoo ainda não virou para ela.
                if ativo.endswith("=F"):
                    sessao = bar_date  # MNQ estava certo: não mexer
                else:
                    sessao = today_ny
                    while sessao.weekday() >= 5:
                        sessao -= pd.Timedelta(days=1)
                iv_hoje = float(iv_hist.iloc[-2]) / 100.0
                iv_amanha = float(iv_hist.iloc[-1]) / 100.0
                data_amanha = sessao + pd.tseries.offsets.BDay(1)
                if data_amanha <= today_ny:
                    data_amanha = today_ny + pd.tseries.offsets.BDay(1)
            elif iv_date < today_ny:
                # Pré-abertura: último VIX1D é o fechamento da véspera e
                # precifica HOJE; amanhã só sai do VIX1D de hoje.
                sessao = today_ny
                iv_hoje = float(iv_hist.iloc[-1]) / 100.0
                iv_amanha = None
                data_amanha = today_ny + pd.tseries.offsets.BDay(1)
            else:
                # Intradiário: véspera precificou hoje; VIX1D de agora
                # precifica o próximo pregão.
                sessao = today_ny
                iv_hoje = float(iv_hist.iloc[-2]) / 100.0
                iv_amanha = float(iv_hist.iloc[-1]) / 100.0
                data_amanha = today_ny + pd.tseries.offsets.BDay(1)
            # Régua da sessão: 29 retornos log completos ANTES dela (planilha
            # DESVIO-SAZIONAL QQQ, sem média); base = fechamento da véspera.
            rets_antes = rets[rets.index < sessao]
            closes_antes = closes[closes.index < sessao]
            if len(rets_antes) < 29 or len(closes_antes) < 1:
                raise ValueError("histórico insuficiente até D-1")
            sigma_hist = float(rets_antes.iloc[-29:].std(ddof=1))
            # Régua do painel (dia que o último VIX1D precifica): após o
            # fechamento ela já inclui o retorno da sessão encerrada.
            if pos_pregao:
                rets_painel = rets[rets.index <= sessao]
                sigma_painel = float(rets_painel.iloc[-29:].std(ddof=1))
            else:
                sigma_painel = sigma_hist
            tem_barra = bar_date == sessao
            barra = ohlc.iloc[-1] if tem_barra else None
            # MNQ: realizado da barra diária, como estava. Só o QQQ usa o
            # intradiário de 5m, porque a barra diária dele atrasa a virada.
            realizado = None if ativo.endswith("=F") else _realizado_5m(ativo, sessao)
            if realizado is None and tem_barra:
                realizado = (float(barra["High"]), float(barra["Low"]),
                             float(barra["Close"]))
            out[ativo] = {"iv": float(iv_hist.iloc[-1]) / 100.0,
                          "iv_hoje": iv_hoje, "iv_amanha": iv_amanha,
                          "data_sessao": sessao, "data_amanha": data_amanha,
                          "spot": float(closes.iloc[-1]),
                          # Centro da faixa do dia precificado: fechamento
                          # da véspera dele. Pós-fechamento, mesmo antes da
                          # meia-noite, já é o fechamento de hoje.
                          # Centro da faixa: fechamento do último candle
                          # de 5m do último dia útil (hoje, mesmo antes da
                          # meia-noite), p/ QQQ e MNQ.
                          "centro_faixa": _fechamento_5m(
                              ativo,
                              (today_ny - pd.tseries.offsets.BDay(
                                  0 if today_ny.weekday() < 5 else today_ny.weekday() - 4)),
                              closes, pos_pregao, iv_amanha, closes_antes),
                          "base": float(closes_antes.iloc[-1]),
                          "high": realizado[0] if realizado else float("nan"),
                          "low": realizado[1] if realizado else float("nan"),
                          "spot_sessao": realizado[2] if realizado else float("nan"),
                          "sigma_hist": sigma_hist, "sigma_painel": sigma_painel}
        except Exception:
            out[ativo] = None
    return out


def _realizado_5m(ativo, sessao):
    """Máxima, mínima e último preço da sessão pelos candles de 5 minutos
    do Yahoo (a barra diária pode ainda não ter virado para a sessão)."""
    try:
        intr = yf.Ticker(ativo).history(period="5d", interval="5m").dropna(subset=["Close"])
        idx = intr.index
        if idx.tz is not None:
            idx = idx.tz_convert(TIMEZONE_NY).tz_localize(None)
        intr = intr.assign(_t=idx)
        corte = time(17, 0) if ativo.endswith("=F") else RTH_CLOSE_ET
        do_dia = intr[(intr["_t"].dt.normalize() == sessao)
                      & (intr["_t"].dt.time >= RTH_OPEN_ET)
                      & (intr["_t"].dt.time < corte)]
        if do_dia.empty:
            return None
        return (float(do_dia["High"].max()), float(do_dia["Low"].min()),
                float(do_dia["Close"].iloc[-1]))
    except Exception:
        return None


def _fechamento_5m(ativo, sessao, closes, pos_pregao, iv_amanha, closes_antes) -> float:
    """Fechamento do dia = close do último candle de 5 minutos do pregão
    (último candle iniciado antes das 16:00 ET da sessão), direto do Yahoo.
    Pré-abertura, o centro é o fechamento da véspera."""
    if iv_amanha is None and not pos_pregao:
        return float(closes_antes.iloc[-1])
    try:
        intr = yf.Ticker(ativo).history(period="5d", interval="5m").dropna(subset=["Close"])
        idx = intr.index
        if idx.tz is not None:
            idx = idx.tz_convert(TIMEZONE_NY).tz_localize(None)
        intr = intr.assign(_t=idx)
        # QQQ fecha 16:00 ET; futuro (MNQ) fecha 17:00 ET.
        corte = time(17, 0) if ativo.endswith("=F") else RTH_CLOSE_ET
        do_dia = intr[(intr["_t"].dt.normalize() == sessao)
                      & (intr["_t"].dt.time < corte)]
        if not do_dia.empty:
            return float(do_dia["Close"].iloc[-1])
    except Exception:
        pass
    return float(closes.iloc[-1])


def _iv_barra(d) -> str:
    """Régua visual -2σ..+2σ: faixa precificada (verde), realizado do dia
    (máx/mín) e preço atual, para ver de relance se respeitou o limite."""
    sh = d["sigma_hist"]
    impl_hoje = d["iv_hoje"] / math.sqrt(252)
    limite = impl_hoje / sh
    def pos(z):
        return max(0.0, min(100.0, (z + 2) / 4 * 100))
    # A régua é da sessão (precificado da véspera vs realizado dela); os
    # números grandes do cartão são do próximo pregão. Sem o título com a
    # data, os dois dias se misturam na leitura.
    if np.isfinite(d["high"]) and d["base"] > 0:
        z_max = math.log(d["high"]/d["base"])/sh
        z_min = math.log(d["low"]/d["base"])/sh
        if z_max <= limite and z_min >= -limite:
            veredito = '<span style="color:#10b981;font-weight:700">✓ dentro da faixa</span>'
        else:
            lado = "para cima" if z_max > limite else "para baixo"
            veredito = f'<span style="color:#f59e0b;font-weight:700">rompeu a faixa {lado}</span>'
    else:
        veredito = "pregão ainda não abriu"
    html = (f'<div class="vm-card-sub" style="margin-top:10px">Hoje '
            f'({d["data_sessao"].strftime("%d/%m")}) — precificado vs realizado · {veredito}</div>')
    html += ('<div style="position:relative;height:34px;margin:4px 0 2px;'
            'background:rgba(255,255,255,.06);border-radius:8px">')
    # faixa precificada
    html += (f'<div style="position:absolute;left:{pos(-limite):.1f}%;'
             f'width:{pos(limite)-pos(-limite):.1f}%;top:0;height:100%;'
             f'background:rgba(16,185,129,.35);border-radius:8px"></div>')
    # marcas -2 -1 0 +1 +2
    for z in (-2,-1,0,1,2):
        html += (f'<div style="position:absolute;left:{pos(z):.1f}%;top:0;height:100%;'
                 f'width:1px;background:rgba(255,255,255,.35)"></div>'
                 f'<div style="position:absolute;left:{pos(z):.1f}%;bottom:-16px;'
                 f'transform:translateX(-50%);font-size:.65rem;color:#9fb3c8">'
                 f'{"0" if z==0 else f"{z:+d}σ"}</div>')
    if np.isfinite(d["high"]) and d["base"] > 0:
        z_max = math.log(d["high"]/d["base"])/sh
        z_min = math.log(d["low"]/d["base"])/sh
        z_at = math.log(d.get("spot_sessao", d["spot"])/d["base"])/sh
        html += (f'<div style="position:absolute;left:{pos(z_min):.1f}%;'
                 f'width:{max(pos(z_max)-pos(z_min),1):.1f}%;top:13px;height:8px;'
                 f'background:#f59e0b;border-radius:4px"></div>')
        html += (f'<div style="position:absolute;left:{pos(z_at):.1f}%;top:4px;'
                 f'width:4px;height:26px;background:#fff;border-radius:2px;'
                 f'transform:translateX(-50%)"></div>')
    html += '</div><div style="height:16px"></div>'
    html += ('<div style="font-size:.68rem;color:#9fb3c8">verde = faixa precificada '
             f'(±{limite:.2f}σ) · laranja = máxima/mínima do dia · branco = preço atual</div>')
    return html


def _iv_hoje_amanha(d, sigma_impl, razao) -> str:
    """Precificação da sessão (VIX1D da véspera) vs realizado, e a do
    próximo pregão. sigma_impl/razao são os do último VIX1D (painel)."""
    sh = d["sigma_hist"]
    partes = []
    impl_hoje = d["iv_hoje"] / math.sqrt(252)
    rotulo = f'Hoje ({d["data_sessao"].strftime("%d/%m")}) precificado'
    if np.isfinite(d["high"]) and d["base"] > 0:
        z_max = math.log(d["high"] / d["base"]) / sh
        z_min = math.log(d["low"] / d["base"]) / sh
        z_fec = math.log(d.get("spot_sessao", d["spot"]) / d["base"]) / sh
        realizado = (f'máx {z_max:+.2f}σ · mín {z_min:+.2f}σ · '
                     f'atual {z_fec:+.2f}σ')
    else:
        realizado = "pregão ainda não abriu"
    partes.append(
        f'<br><b>{rotulo}:</b> σ {impl_hoje*100:.2f}% '
        f'(±{impl_hoje/sh:.2f}σ histórico) · <b>realizado:</b> {realizado}')
    if d["iv_amanha"] is None:
        partes.append(
            f'<br><b>Amanhã ({d["data_amanha"].strftime("%d/%m")}) '
            f'precificado:</b> ainda não — sai do VIX1D de hoje')
    else:
        impl_amanha = d["iv_amanha"] / math.sqrt(252)
        partes.append(
            f'<br><b>Amanhã ({d["data_amanha"].strftime("%d/%m")}) '
            f'precificado:</b> σ {impl_amanha*100:.2f}% '
            f'(±{impl_amanha/d["sigma_painel"]:.2f}σ histórico, '
            f'±{d["spot"]*impl_amanha:,.1f} pontos)')
    return "".join(partes)

# Leitura FX -> NQ: para cada par, RSI 15m acima/abaixo da média é bom ou
# ruim para o NQ. sinal=+1: par subindo (RSI acima da média) ajuda o NQ;
# sinal=-1: par subindo atrapalha. USDJPY subindo = iene fraco/carry vivo
# (ajuda); EURUSD/GBPUSD caindo = dólar forte (atrapalha).
FX_NQ = {
    "EURUSD=X": (+1, "dólar fraco contra o euro ajuda; dólar forte pressiona"),
    "GBPUSD=X": (+1, "dólar fraco contra a libra ajuda; dólar forte pressiona"),
    "USDJPY=X": (+1, "iene fraco = carry vivo, sustenta; iene forte = desmonte"),
    "AUDUSD=X": (+1, "moeda de risco subindo = apetite a risco"),
    "NZDUSD=X": (+1, "moeda de risco subindo = apetite a risco"),
    "AUDJPY=X": (+1, "carry AUD/JPY vivo sustenta risco"),
    "NZDJPY=X": (+1, "carry NZD/JPY vivo sustenta risco"),
    "USDCHF=X": (-1, "franco fraco/dólar forte pressiona; franco forte alivia"),
    "MXNUSD=X": (+1, "peso forte = risco emergente comprado"),
}

def render_fx_nq_panel(summary_df, rsi_col):
    """Painel: cada par de moedas é positivo ou negativo para o NQ agora
    (RSI 15m vs média), com a soma e o veredito de força."""
    linhas, pontos = [], 0
    for ticker, (sinal, porque) in FX_NQ.items():
        nome = ticker.replace("=X", "")
        row = summary_df[summary_df["Ativo"] == nome]
        if row.empty:
            linhas.append((nome, "sem dados", 0, porque, None))
            continue
        r = row.iloc[0]
        acima = str(r["Status 15m"]).startswith("ACIMA")
        voto = sinal if acima else -sinal
        pontos += voto
        linhas.append((nome, "acima da média" if acima else "abaixo da média",
                       voto, porque, float(r[rsi_col])))
    n = sum(1 for l in linhas if l[2] != 0)
    if n == 0:
        return
    if pontos >= 5:
        veredito, cor = "FORTE PARA ALTA", UP
    elif pontos >= 2:
        veredito, cor = "positivo para alta, sem força", UP
    elif pontos <= -5:
        veredito, cor = "FORTE PARA BAIXA", DOWN
    elif pontos <= -2:
        veredito, cor = "negativo para alta, sem força", DOWN
    else:
        veredito, cor = "neutro / dividido", AMBER
    with st.expander("Pares de moedas → leitura para o NQ (RSI 15m vs média)",
                     expanded=True):
        st.markdown(
            f'<div style="font-size:1.4rem;font-weight:800;color:{cor}">'
            f'Mercado FX: {veredito} '
            f'<span style="font-size:1rem">({pontos:+d} de {n} pares)</span></div>',
            unsafe_allow_html=True)
        for nome, status, voto, porque, rsi in linhas:
            if voto > 0:
                selo, c = "POSITIVO para o NQ", UP
            elif voto < 0:
                selo, c = "NEGATIVO para o NQ", DOWN
            else:
                selo, c = "sem leitura", AMBER
            rsi_txt = f" · RSI {rsi:.0f}" if rsi is not None else ""
            st.markdown(
                f'**{nome}** {status}{rsi_txt} → '
                f'<span style="color:{c};font-weight:700">{selo}</span> '
                f'<span class="vm-card-sub">({porque})</span>',
                unsafe_allow_html=True)
        st.caption("Soma dos votos dos pares: +5 ou mais = forte para alta; "
                   "-5 ou menos = forte para baixa; entre -1 e +1 = neutro. "
                   "Leitura de pano de fundo, não sinal de entrada.")


def render_iv_panel():
    """De acordo com a IV do dia: chance de fechar além de cada desvio
    histórico e o desvio onde a chance fica praticamente nula (<1% e <0,1%)."""
    with st.expander("Volatilidade implícita × desvios do z-score (QQQ / NDX / SPX / SPY)", expanded=True):
        _render_iv_cards()


def _render_iv_cards():
    dados = _iv_inputs()
    cols = st.columns(2) + st.columns(2)
    for col, ativo in zip(cols, ("QQQ", "^NDX", "^GSPC", "SPY")):
        d = dados.get(ativo)
        with col:
            if not d or not np.isfinite(d["sigma_hist"]) or d["sigma_hist"] <= 0:
                st.info(f"{ativo}: IV indisponível agora.")
                continue
            sigma_impl = d["iv"] / math.sqrt(252)
            razao = sigma_impl / d["sigma_painel"]
            linhas = []
            for z in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
                # Probabilidades DE UM LADO (+zσ ou -zσ), que é como o nível
                # é usado no gráfico. z histórico convertido p/ régua implícita.
                z_impl = z / razao
                # Fechar além desse lado: cauda de um lado só.
                prob_alem = (1 - float(_ndtr(z_impl))) * 100
                # Toque intradiário nesse lado (princípio da reflexão):
                # P(tocar o nível) = 2 x P(fechar além dele). Tocar e voltar
                # ao centro é o comportamento normal, não exceção.
                prob_toque = min(2 * prob_alem, 100.0)
                linhas.append(
                    f'<tr><td style="padding:2px 8px">{z:.1f}σ</td>'
                    f'<td style="padding:2px 8px;text-align:right">{prob_toque:.0f}%</td>'
                    f'<td style="padding:2px 8px;text-align:right">{prob_alem:.1f}%</td></tr>')
            # "chance nula" de um lado: P(fechar além) < 1% => 2,33σ implícito;
            # < 0,1% => 3,09σ implícito.
            z_nulo_1 = 2.33 * razao
            z_nulo_01 = 3.09 * razao
            # Dia que o último VIX1D precifica: pré-abertura é hoje (fechamento
            # da véspera); intradiário/pós-fechamento é o próximo pregão.
            dia_precificado = (d["data_sessao"] if d["iv_amanha"] is None
                               else d["data_amanha"])
            leitura = ("1σ é nível fraco; alvo realista 1,5–2σ" if razao >= 1.2 else
                       "1σ é defesa forte" if razao <= 0.8 else "1σ faixa normal, 2σ extremo")
            nome = {"^GSPC": "SPX"}.get(ativo, ativo.replace("=F", "").replace("^", ""))
            cor = UP if razao <= 0.8 else (DOWN if razao >= 1.2 else AMBER)
            st.markdown(
                f'<div class="vm-card">'
                f'<div style="display:flex;justify-content:space-between;align-items:baseline">'
                f'<span style="font-size:1.3rem;font-weight:800">{nome}</span>'
                f'<span style="color:{cor};font-weight:700">{leitura}</span></div>'
                f'<div style="display:flex;gap:18px;margin:8px 0;flex-wrap:wrap">'
                f'<div><div class="vm-card-sub">Limite precificado {dia_precificado.strftime("%d/%m")}</div>'
                f'<div style="font-size:1.9rem;font-weight:800;color:{cor}">±{razao:.2f}σ</div></div>'
                f'<div><div class="vm-card-sub">Sigma do dia</div>'
                f'<div style="font-size:1.9rem;font-weight:800">±{d["spot"]*sigma_impl:,.0f} pts</div></div></div>'
                # Limite precificado e razão são o mesmo número; no lugar da
                # repetição, a faixa em preço, que é onde ele marca no gráfico.
                # Linha própria: em coluna estreita ela não quebra o cartão.
                f'<div style="font-size:1.05rem"><span class="vm-card-sub">Faixa precificada (preço):</span> '
                f'<b>{d["centro_faixa"]*(1-sigma_impl):,.{1 if d["spot"] < 2000 else 0}f} – '
                f'{d["centro_faixa"]*(1+sigma_impl):,.{1 if d["spot"] < 2000 else 0}f}</b></div>'
                + _iv_barra(d)
                + _iv_hoje_amanha(d, sigma_impl, razao)
                + f'<div style="margin-top:10px" class="vm-card-sub">Probabilidade de um lado (+σ ou −σ) em {dia_precificado.strftime("%d/%m")}</div>'
                + '<table style="width:100%;border-collapse:collapse;font-size:.85rem">'
                + '<tr style="color:#9fb3c8"><td style="padding:2px 8px">Desvio</td>'
                + '<td style="padding:2px 8px;text-align:right">Tocar no dia</td>'
                + '<td style="padding:2px 8px;text-align:right">Fechar além</td></tr>'
                + "".join(linhas) + '</table>'
                + f'<div style="margin-top:8px;font-size:.8rem;color:#9fb3c8">'
                + f'VIX1D {d["iv"]*100:.1f}% · σ implícito {sigma_impl*100:.2f}% · razão {razao:.2f} · '
                + f'σ histórico 29 retornos {d["sigma_painel"]*100:.2f}% · '
                + f'alcance típico ±{0.8*razao:.2f}σ · limite 90% ±{1.64*razao:.2f}σ · '
                + f'amplitude típica {1.6*sigma_impl*100:.2f}% · '
                + f'chance &lt;1% além de {z_nulo_1:.2f}σ</div></div>',
                unsafe_allow_html=True)
    st.caption("IV de 1 dia via VIX1D (QQQ e NQ), fonte gratuita do Yahoo; no backtest foi o melhor "
               "previsor do tamanho do dia seguinte. σ histórico = 29 retornos "
               "diários completos até D-1, congelado no pregão, mesma régua da "
               "planilha DESVIO-SAZIONAL QQQ (o z-score do app usa a mesma régua de 29 retornos, sem média). "
               "Probabilidades de um lado pela normal com a régua implícita: toque no dia "
               "= 2 × fechar além desse lado. Chance nula não existe em mercado real "
               "(caudas gordas); <1% e <0,1% são as referências práticas. "
               "Não é sinal de reversão: é probabilidade de passar do nível.")


# ============================================================================
# Aba 1 — Dashboard
# ============================================================================
# Viés do z da abertura — probabilidades EMPÍRICAS do backtest (não curva normal):
# QQQ desde 1999, 6.960 pregões, z = ln(abertura/base D-1)/sigma29 sem média,
# mesmo sigma congelado abertura/fechamento. "Continuidade" = fechar no mesmo
# sinal do gap. Viés a partir de meio sigma; não é gatilho na abertura
# (gap >= +0,5σ fechou acima da própria abertura em só 53,5%).
# (selo, prob. fechar no sinal %, n, prob. segurar além de 0,5σ %) por faixa,
# na ordem: >=+1, +0,5..1, +0,25..0,5, 0..+0,25, -0,25..0, -0,5..-0,25,
# -1..-0,5, <=-1. Backtest 22/12/2026, máximo de anos de cada ativo.
_Z_VIES_ATIVOS = {
    # Probabilidades da FAIXA EXATA do z da abertura (não acumuladas >= limiar):
    # ex. QQQ entre +0,5σ e +1,0σ fechou positivo em 78,9% (n=966); os 81,3%
    # são de todos os gaps >= +0,5σ juntos, incluindo os >= +1,0σ.
    "QQQ": ("QQQ", "desde 1999, 6.960 pregões", [
        ("VIÉS COMPRADOR FORTE", 90.2, 264, 81.8), ("VIÉS COMPRADOR", 78.9, 966, 61.7),
        ("INCLINAÇÃO COMPRADORA", 69.5, 1117, None), ("INCLINAÇÃO FRACA COMPRADORA", 60.3, 1488, None),
        ("INCLINAÇÃO FRACA VENDEDORA", 51.8, 1354, None), ("INCLINAÇÃO VENDEDORA", 67.2, 833, None),
        ("VIÉS VENDEDOR", 75.0, 659, 56.3), ("VIÉS VENDEDOR FORTE", 87.5, 279, 78.1)]),
    "^NDX": ("NDX", "desde 1985, 10.356 pregões", [
        ("VIÉS COMPRADOR FORTE", 91.0, 267, 82.4), ("VIÉS COMPRADOR", 79.7, 897, 61.8),
        ("INCLINAÇÃO COMPRADORA", 68.3, 1099, None), ("INCLINAÇÃO FRACA COMPRADORA", 62.2, 1736, None),
        ("INCLINAÇÃO FRACA VENDEDORA", 47.2, 4607, None), ("INCLINAÇÃO VENDEDORA", 67.4, 825, None),
        ("VIÉS VENDEDOR", 75.8, 645, 55.5), ("VIÉS VENDEDOR FORTE", 88.2, 280, 78.2)]),
    "^GSPC": ("SPX", "desde 1970, 14.335 pregões (abertura antiga falhada no Yahoo)", [
        ("VIÉS COMPRADOR FORTE", 90.4, 83, 85.5), ("VIÉS COMPRADOR", 84.4, 346, 70.2),
        ("INCLINAÇÃO COMPRADORA", 79.5, 599, None), ("INCLINAÇÃO FRACA COMPRADORA", 66.6, 2437, None),
        ("INCLINAÇÃO FRACA VENDEDORA", 50.5, 10085, None), ("INCLINAÇÃO VENDEDORA", 76.8, 439, None),
        ("VIÉS VENDEDOR", 81.8, 258, 62.4), ("VIÉS VENDEDOR FORTE", 95.5, 88, 86.4)]),
    "SPY": ("SPY", "desde 1993, 8.502 pregões", [
        ("VIÉS COMPRADOR FORTE", 90.1, 313, 82.4), ("VIÉS COMPRADOR", 81.2, 1189, 63.1),
        ("INCLINAÇÃO COMPRADORA", 69.5, 1416, None), ("INCLINAÇÃO FRACA COMPRADORA", 57.7, 1750, None),
        ("INCLINAÇÃO FRACA VENDEDORA", 52.7, 1686, None), ("INCLINAÇÃO VENDEDORA", 66.4, 1003, None),
        ("VIÉS VENDEDOR", 79.6, 776, 57.1), ("VIÉS VENDEDOR FORTE", 85.6, 369, 75.1)]),
}


def _z_vies_leitura(z_open, ticker="QQQ"):
    # Fronteiras do backtest: >= +0,5σ comprador; <= -0,5σ vendedor.
    tabela = _Z_VIES_ATIVOS[ticker][2]
    if z_open >= 1.0:
        return tabela[0]
    if z_open >= 0.5:
        return tabela[1]
    if z_open >= 0.25:
        return tabela[2]
    if z_open > 0:
        return tabela[3]
    if z_open > -0.25:
        return tabela[4]
    if z_open > -0.5:
        return tabela[5]
    if z_open > -1.0:
        return tabela[6]
    return tabela[7]


def render_z_bias_panel(data_map):
    st.subheader("Viés do z da abertura — probabilidade de continuidade")
    colunas = st.columns(4)
    votos = []
    for coluna, ticker in zip(colunas, ["QQQ", "^NDX", "^GSPC", "SPY"]):
        nome, periodo, _ = _Z_VIES_ATIVOS[ticker]
        df = data_map.get(ticker)
        with coluna:
            st.markdown(f"**{nome}**")
            if df is None or "Z_Open" not in df.columns:
                st.info("Sem dados.")
                continue
            last = df.iloc[-1]
            z_open = float(last["Z_Open"]) if pd.notna(last["Z_Open"]) else np.nan
            z_now = float(last["Z_Score_20d"]) if pd.notna(last["Z_Score_20d"]) else np.nan
            if not np.isfinite(z_open):
                st.info("Sem z da abertura ainda.")
                continue
            selo, prob, n, segura = _z_vies_leitura(z_open, ticker)
            cor = UP if z_open > 0 else (DOWN if z_open < 0 else AMBER)
            sinal = "positivo" if z_open > 0 else "negativo"
            if abs(z_open) >= 0.5:
                votos.append(1 if z_open > 0 else -1)
            st.metric("Z da abertura (gap)", f"{z_open:+.2f}σ")
            st.metric("Z agora", f"{z_now:+.2f}σ" if np.isfinite(z_now) else "-")
            st.metric(f"Fechar {sinal} (backtest)", f"{prob:.1f}%")
            st.metric("Segurar além de 0,5σ",
                      f"{segura:.1f}%" if segura is not None else "—")
            st.markdown(
                f'<div style="font-size:1.05rem;font-weight:800;color:{cor}">{selo}</div>',
                unsafe_allow_html=True)
            base = float(last["Base_D1"]) if pd.notna(last["Base_D1"]) else np.nan
            abertura = float(last["Open_Hoje"]) if pd.notna(last["Open_Hoje"]) else np.nan
            sigma = float(last["Sigma29"]) if pd.notna(last["Sigma29"]) else np.nan
            if np.isfinite(base) and np.isfinite(abertura) and np.isfinite(sigma):
                st.caption(
                    f"Base D-1 {base:,.2f} · abertura {abertura:,.2f} · "
                    f"σ29 {sigma * 100:.2f}% · +0,5σ {base * (1 + 0.5 * sigma):,.2f} · "
                    f"−0,5σ {base * (1 - 0.5 * sigma):,.2f} · n={n:,} · {periodo}.")
    if votos and all(v == votos[0] for v in votos) and len(votos) >= 2:
        lado = "comprador" if votos[0] > 0 else "vendedor"
        st.success(f"Consenso de meio sigma: {len(votos)} de 4 ativos abriram além de "
                   f"0,5σ para o lado {lado} — viés dos dois mercados, não só do Nasdaq.")
    elif len(votos) >= 2:
        st.warning("Sem consenso de meio sigma: ativos além de 0,5σ em lados opostos "
                   "— divergência entre Nasdaq e S&P, reduzir a confiança no viés.")
    st.caption(
        "Probabilidades empíricas da faixa exata do z da abertura (máximo de anos de cada ativo; não é a acumulada acima do limiar), "
        "z = ln(abertura/base D-1)/σ29 sem média, mesmo sigma congelado. "
        "Continuidade = fechar no mesmo sinal do gap. Viés a partir de meio sigma; "
        "abaixo disso é só inclinação. Não é gatilho na abertura: gap ≥+0,5σ "
        "fechou acima da própria abertura em só ~53% — o gap já fez o movimento, "
        "a entrada continua sendo o pullback a favor. SPX: abertura antiga falhada "
        "no Yahoo, probabilidade otimista; a régua honesta da família S&P é o SPY.")


def render_dashboard(rsi_len, ma_len, include_extended, closed_only, candles_chart, ncols,
                     rss_weights, max_delay, ma_tol, ma_sound, group_equal):
    try:
        with st.spinner("Atualizando cotações..."):
            data_map = fetch_and_process_data(tuple(TICKERS), int(rsi_len), int(ma_len),
                                              include_extended, closed_only)
    except RuntimeError:
        st.error("Não foi possível obter dados do Yahoo Finance no momento. Tente novamente em instantes.")
        return

    rows, ma_rows, rss_inputs, signals = [], [], [], []
    counts = {k: [0, 0] for k in BREADTH_KEYS}
    ages = []
    now_utc = pd.Timestamp.now(tz="UTC")
    rsi_col, ma_col = f"RSI ({rsi_len})", f"Média RSI ({ma_len})"

    def reg(key, value):
        """value True/False/None -> registra sinal e contagem (só ao vivo conta)."""
        return value

    for ticker in TICKERS:
        df = data_map.get(ticker)
        if df is None:
            continue
        last, prev = df.iloc[-1], df.iloc[-2]
        age_s = data_age_seconds(last["Last_1m_UTC"], now_utc)
        if np.isfinite(age_s):
            ages.append(age_s)
        live = is_live(age_s, max_delay)

        ma = classify_ma_alignment(float(last["Px_1m"]), float(last["SMA34_1m"]),
                                   float(last["SMA89_1m"]), float(last["SMA179_1m"]),
                                   float(last["EMA8_30m_Lvl"]), ma_tol)
        ma_rows.append({
            "Ativo": label(ticker), "Ao vivo": "SIM" if live else "NÃO",
            "Preço 1m": float(last["Px_1m"]), f"SMA {SMA_FAST}": float(last["SMA34_1m"]),
            f"SMA {SMA_MID}": float(last["SMA89_1m"]), f"SMA {SMA_SLOW}": float(last["SMA179_1m"]),
            f"EMA {EMA_30M_PERIOD} (30m)": float(last["EMA8_30m_Lvl"]),
            f"Gap {SMA_FAST}-{SMA_MID}": ma["g1"], f"Gap {SMA_MID}-{SMA_SLOW}": ma["g2"],
            "Dif. espaçamento (%)": ma["dev"], "Ordem": ma["order"],
            "Espaçamento": ma["spacing"], f"vs EMA {EMA_30M_PERIOD} 30m": ma["ema"],
            "Sinal": ma["signal"]})

        is_above, was_above = bool(last["Acima_Media"]), bool(prev["Acima_Media"])
        above_30m = last["Above_EMA8_30m"]
        ema30m_status = ("ACIMA" if bool(above_30m) else "ABAIXO") if pd.notna(above_30m) else "-"
        vwap_val = float(last["VWAP_RTH"]) if pd.notna(last["VWAP_RTH"]) else np.nan
        above_vwap = last["Above_VWAP_RTH"]
        vwap_status = ("ACIMA" if bool(above_vwap) else "ABAIXO") if pd.notna(above_vwap) else "-"
        daily_chg = float(last["Daily_Change_Pct"]) if pd.notna(last["Daily_Change_Pct"]) else np.nan

        bop5, bop_ema5 = last["BOP_5m"], last["BOP_EMA_5m"]
        rsi5, rsi_ema15 = last["RSI_5m"], last["RSI_EMA"]
        st_bop0, st_rsi50 = _vs(bop5, 0.0), _vs(rsi5, 50.0)
        st_bop_ema, st_rsi_ema = _vs(bop5, bop_ema5), _vs(last["RSI"], rsi_ema15)

        z_val = float(last["Z_Score_20d"]) if pd.notna(last["Z_Score_20d"]) else np.nan
        z_sig = None
        if pd.notna(z_val) and ticker not in Z_CARD_EXCLUDED:
            z_dir = -z_val if ticker in INVERTED_TICKERS else z_val
            z_sig = bool(z_dir > 0) if z_dir != 0 else None
        if live and pd.notna(z_val):
            s_i = -1.0 if ticker in INVERTED_TICKERS else 1.0
            rss_inputs.append((label(ticker), z_val, s_i, float(rss_weights.get(ticker, 1.0))))
        z_amp = float(last["Z_Score_Amp_20d"]) if pd.notna(last["Z_Score_Amp_20d"]) else np.nan

        sig = {"group": GROUP_OF[ticker], "live": live,
               "rsi_ma": is_above,
               "ema30": bool(above_30m) if pd.notna(above_30m) else None,
               "vwap": bool(above_vwap) if pd.notna(above_vwap) else None,
               "z": z_sig,
               "bop0": True if st_bop0 == "ACIMA" else (False if st_bop0 == "ABAIXO" else None),
               "rsi50": True if st_rsi50 == "ACIMA" else (False if st_rsi50 == "ABAIXO" else None),
               "bop_ema": True if st_bop_ema == "ACIMA" else (False if st_bop_ema == "ABAIXO" else None),
               "rsi_ema": True if st_rsi_ema == "ACIMA" else (False if st_rsi_ema == "ABAIXO" else None)}
        signals.append(sig)
        if live:
            for key in BREADTH_KEYS:
                if sig[key] is not None:
                    counts[key][0 if sig[key] else 1] += 1

        evento = ("CRUZOU PARA CIMA" if is_above and not was_above else
                  "CRUZOU PARA BAIXO" if not is_above and was_above else "Mantendo tendência")
        rows.append({
            "Grupo": GROUP_OF[ticker], "Ativo": label(ticker),
            "Ao vivo": "SIM" if live else "NÃO", "Atraso 1m (s)": age_s,
            "Último Candle (BRT)": df.index[-1].strftime("%d/%m %H:%M"),
            "Preço": fmt_price(ticker, float(last["Close"])),
            "VWAP RTH (1m)": fmt_price(ticker, vwap_val), "Status VWAP": vwap_status,
            "Var. Dia (%)": daily_chg, rsi_col: float(last["RSI"]), ma_col: float(last["RSI_MA"]),
            "Spread (RSI - MA)": float(last["Spread"]), "EMA 8 (30m)": ema30m_status,
            "BOP(14) 5m": float(bop5) if pd.notna(bop5) else np.nan, "BOP vs 0": st_bop0,
            "RSI(14) 5m": float(rsi5) if pd.notna(rsi5) else np.nan, "RSI 5m vs 50": st_rsi50,
            "BOP vs EMA20 (5m)": st_bop_ema, "RSI vs EMA20 (15m)": st_rsi_ema,
            "Z-Score (29 retornos)": z_val, "Z-Score Amp (20d)": z_amp,
            "Status 15m": "ACIMA DA MÉDIA" if is_above else "ABAIXO DA MÉDIA",
            "Sinal Último Candle": evento})

    summary_df = pd.DataFrame(rows)
    total = len(summary_df)
    live_total = int(sum(1 for s in signals if s["live"]))
    median_age = float(np.median(ages)) if ages else np.nan
    pcts = breadth_pcts(signals, group_equal)
    score = float(np.mean(list(pcts.values()))) if pcts else 50.0
    rss_val, rss_regime, rss_color, rss_detail_df = calculate_risk_sentiment_score(rss_inputs)
    rss_eq_val, rss_eq_regime, rss_eq_color = calculate_unweighted_rss(rss_detail_df)

    render_z_bias_panel(data_map)
    render_iv_panel()
    render_fx_nq_panel(summary_df, rsi_col)
    render_summary_panel(counts, score, rss_val, rss_regime, rss_color,
                         rss_eq_val, rss_eq_regime, rss_eq_color,
                         live_total, total, median_age)
    st.caption(
        f"Placar e RSS só com ativos ao vivo (última barra de 1m ≤ {max_delay:g} min de atraso): "
        f"{live_total} de {total}. Placar = média de 8 breadths"
        + (" com peso igual por grupo." if group_equal else " (contagem simples por ativo).")
        + " Cards de BOP/RSI não entram no RSS.")

    if ma_rows:
        render_ma_alignment_panel(pd.DataFrame(ma_rows), ma_sound, ma_tol)

    if not rss_detail_df.empty:
        with st.expander("Detalhe e Contribuição do Risk Sentiment Score (RSS_t)"):
            chart_mode = st.radio("Visualização do gráfico", ["Ponderado", "Sem ponderação"],
                                  horizontal=True, key="rss_chart_mode")
            chart_col = "Contrib. Pond." if chart_mode == "Ponderado" else "Contrib. s/ Pond."
            stretch(st.plotly_chart, build_rss_contribution_figure(rss_detail_df, chart_col),
                    key="chart_rss_contrib", config={"displayModeBar": False})
            if st.toggle("Mostrar tabela de detalhe", value=False, key="rss_show_table"):
                stretch(st.dataframe, rss_detail_df.style.format({
                    "w_i": "{:.2f}", "Z_raw": "{:+.2f}", "s_i * Z_i": "{:+.2f}",
                    "Contrib. Pond.": "{:+.4f}", "Contrib. s/ Pond.": "{:+.4f}"}), hide_index=True)

    missing = [label(t) for t in TICKERS if t not in data_map]
    if missing:
        st.caption(f"Sem dados suficientes agora: {', '.join(missing)}")

    with st.expander("Tabela detalhada por ativo", expanded=False):
        compacto = st.toggle("Visão compacta (só ao vivo, colunas essenciais)", value=True, key="tabela_compacta")
        if compacto:
            cols = ["Ativo", "Ao vivo", "Preço", "Var. Dia (%)", rsi_col, "Status 15m",
                    "EMA 8 (30m)", "Status VWAP", "BOP vs 0", "RSI 5m vs 50",
                    "BOP vs EMA20 (5m)", "RSI vs EMA20 (15m)", "Z-Score (29 retornos)"]
            summary_df = summary_df[summary_df["Ao vivo"] == "SIM"][[c for c in cols if c in summary_df.columns]]
            if summary_df.empty:
                st.info("Nenhum ativo ao vivo no momento. Desligue a visão compacta para ver todos.")
        def _cols(*nomes):
            return [c for c in nomes if c in summary_df.columns]
        styled = _style_map(summary_df.style, hl_status,
                            _cols("Status 15m", "EMA 8 (30m)", "Status VWAP", "BOP vs 0",
                                  "RSI 5m vs 50", "BOP vs EMA20 (5m)", "RSI vs EMA20 (15m)"))
        styled = _style_map(styled, hl_sign, _cols("Var. Dia (%)"))
        styled = _style_map(styled, hl_event, _cols("Sinal Último Candle"))
        styled = _style_map(styled, hl_z, _cols("Z-Score (29 retornos)", "Z-Score Amp (20d)"))
        styled = _style_map(styled, hl_live, _cols("Ao vivo"))
        fmt = {"Atraso 1m (s)": "{:.0f}", "Var. Dia (%)": "{:+.2f}%", rsi_col: "{:.2f}",
               ma_col: "{:.2f}", "Spread (RSI - MA)": "{:+.2f}", "BOP(14) 5m": "{:+.3f}",
               "RSI(14) 5m": "{:.2f}", "Z-Score (29 retornos)": "{:+.2f}", "Z-Score Amp (20d)": "{:+.2f}"}
        styled = styled.format({k: v for k, v in fmt.items() if k in summary_df.columns}, na_rep="-")
        stretch(st.dataframe, styled, hide_index=True, height=min(900, 38 + 35 * len(summary_df)))
        st.caption(
            "VWAP RTH (1m) ancorada 09:30 ET só para ETFs/ações com volume. VIX, DXY, IEF e SHY com "
            "leitura invertida (RSI, EMA8, VWAP, BOP/RSI 5m, EMA20 do RSI e RSS via s_i); Z-Score (29 retornos) "
            "exibido SEM inversão; no card de Z, IEF/SHY entram invertidos e VIX/DXY ficam de fora. "
            "Z-Score (29 retornos) = retorno log de hoje vs Close[D-1] ÷ σ dos 29 retornos log completos até D-1, sem média, igual à planilha DESVIO-SAZIONAL QQQ "
            "(σ congelado no pregão, sem subtrair média). Z Amp = z do retorno log da amplitude vs 20 pregões anteriores. "
            "BOP(14) = SMA(14) de (Close−Open)/(High−Low) em 5m.")

    st.subheader(f"RSI({rsi_len}) vs. Média ({ma_len}) — 15 Minutos")
    tabs = st.tabs(list(TICKER_GROUPS))
    for tab, (group, tks) in zip(tabs, TICKER_GROUPS.items()):
        with tab:
            active = [t for t in tks if t in data_map]
            if not active:
                st.info("Sem dados para este grupo no momento.")
                continue
            fig = build_group_figure(active, data_map, candles_chart, ncols)
            stretch(st.plotly_chart, fig, key=f"chart_{group}", config={"displayModeBar": False})


# ============================================================================
# Aba 2 — GEX
# ============================================================================
@st.cache_data(ttl=GEX_REFRESH_S - 10, show_spinner=False)  # TTL ~290s, alinhado ao refresh de 5 min
def load_gex(symbols, max_expirations, weight_mode, window_pct, rate):
    return gex_calculate_many(list(symbols), r=rate, max_expirations=max_expirations,
                              weight_mode=weight_mode, window_pct=window_pct)


def _fmt_level(v):
    return f"{v:,.2f}" if np.isfinite(v) else "-"


def build_gex_figure(results, ncols=2, metric="gex") -> go.Figure:
    items = [(s, r) for s, r in results.items() if not r["by_strike"].empty]
    nrows = int(np.ceil(len(items) / ncols))

    def title(sym, r):
        return (f"<b>{sym}</b> · Spot {r['spot']:,.2f} · CW {_fmt_level(r['call_wall'])} · "
                f"PW {_fmt_level(r['put_wall'])} · ZG {_fmt_level(r['zero_gamma'])}")

    fig = make_subplots(rows=nrows, cols=ncols,
                        subplot_titles=[title(s, r) for s, r in items],
                        vertical_spacing=0.14 if nrows > 1 else 0.1, horizontal_spacing=0.07)
    for i, (sym, r) in enumerate(items):
        row, col = i // ncols + 1, i % ncols + 1
        bs = r["by_strike"]
        strikes = bs.index.to_numpy(dtype=float)
        width = float(np.median(np.diff(strikes))) * 0.8 if len(strikes) > 1 else 1.0
        col_call = "call" if metric == "gex" else "dex_call"
        col_put = "put" if metric == "gex" else "dex_put"
        rotulo = "GEX" if metric == "gex" else "DEX"
        fig.add_trace(go.Bar(x=strikes, y=bs[col_call] / 1e6, width=width, marker_color=UP,
                             name="Calls",
                             hovertemplate="Strike %{x:,.2f}<br>Calls " + rotulo + " %{y:,.1f} M<extra></extra>"),
                      row=row, col=col)
        fig.add_trace(go.Bar(x=strikes, y=bs[col_put] / 1e6, width=width, marker_color=DOWN,
                             name="Puts",
                             hovertemplate="Strike %{x:,.2f}<br>Puts " + rotulo + " %{y:,.1f} M<extra></extra>"),
                      row=row, col=col)
        for xv, colr, dash, txt in ((r["spot"], "#ffffff", "dash", "Spot"),
                                    (r["call_wall"], UP, "dashdot", "CW"),
                                    (r["put_wall"], DOWN, "dashdot", "PW"),
                                    (r["zero_gamma"], AMBER, "dot", "ZG")):
            if np.isfinite(xv):
                fig.add_vline(x=xv, line_color=colr, line_dash=dash, line_width=1.4,
                              annotation_text=txt, annotation_position="top",
                              annotation_font_size=10, row=row, col=col)
        fig.update_xaxes(tickfont=dict(size=10), showgrid=False, row=row, col=col)
        fig.update_yaxes(title_text=("GEX (US$ M / 1%)" if metric == "gex" else "DEX (US$ M)") if col == 1 else None,
                         tickfont=dict(size=10), gridcolor="rgba(255,255,255,0.06)", row=row, col=col)
    fig.update_layout(height=max(340, 360 * nrows), template="plotly_dark",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.02)",
                      margin=dict(l=10, r=10, t=55, b=10), barmode="relative",
                      showlegend=False, hovermode="x unified", font=dict(size=11))
    fig.update_annotations(font_size=11)
    return fig


def render_gex(symbols, max_expirations, weight_label, window_pct, rate):
    if not symbols:
        st.info("Selecione ao menos um ativo na barra lateral (seção GEX).")
        return
    weight_mode = WEIGHT_VOLUME if weight_label.startswith("Volume") else WEIGHT_OI
    with st.spinner("Calculando GEX/DEX (cadeia de opções)..."):
        results = load_gex(tuple(symbols), int(max_expirations), weight_mode, float(window_pct), float(rate))

    rows = []
    for sym, r in results.items():
        if r["error"] and r["by_strike"].empty:
            continue
        exps = r["expirations"]
        rows.append({
            "Ativo": sym, "Spot": r["spot"],
            "Vencimentos": exps[0] if len(exps) == 1 else f"{exps[0]} → {exps[-1]}",
            "Contratos": r["n_contracts"], "GEX Total ($M)": r["gex_total"] / 1e6,
            "DEX Total ($M)": r.get("dex_total", 0.0) / 1e6,
            "DEX Calls ($M)": r.get("dex_call_total", 0.0) / 1e6,
            "DEX Puts ($M)": r.get("dex_put_total", 0.0) / 1e6,
            "Regime": gex_regime(r["gex_total"]), "Call Wall": r["call_wall"],
            "Put Wall": r["put_wall"], "Zero Gamma": r["zero_gamma"],
            "Spot vs ZG": ("ACIMA" if r["spot"] > r["zero_gamma"] else "ABAIXO")
            if np.isfinite(r["zero_gamma"]) else "-"})
    errors = [f"{s}: {r['error']}" for s, r in results.items() if r["error"]]
    if not rows:
        st.warning("Sem dados de GEX/DEX no momento. " + (" | ".join(errors) if errors else ""))
        return
    table = pd.DataFrame(rows)
    styled = _style_map(table.style, hl_status, ["Spot vs ZG"])
    styled = _style_map(styled, hl_sign, ["GEX Total ($M)", "DEX Total ($M)"])
    styled = styled.format({"Spot": "{:,.2f}", "Contratos": "{:,}", "GEX Total ($M)": "{:+,.1f}",
                            "DEX Total ($M)": "{:+,.1f}", "DEX Calls ($M)": "{:+,.1f}",
                            "DEX Puts ($M)": "{:+,.1f}",
                            "Call Wall": "{:,.1f}", "Put Wall": "{:,.1f}",
                            "Zero Gamma": "{:,.2f}"}, na_rep="-")
    stretch(st.dataframe, styled, hide_index=True, height=min(520, 38 + 35 * len(table)))
    metric_label = st.radio("Gráfico por strike", ["GEX", "DEX"], horizontal=True,
                            key="gex_metric")
    stretch(st.plotly_chart,
            build_gex_figure(results, metric="gex" if metric_label == "GEX" else "dex"),
            key="chart_gex", config={"displayModeBar": False})
    if errors:
        st.caption("Avisos: " + " | ".join(errors))
    frames = [r["by_strike"].reset_index().assign(ticker=sym)
              for sym, r in results.items() if not r["by_strike"].empty]
    if frames:
        st.download_button(
            "Baixar GEX/DEX por strike (CSV)",
            data=pd.concat(frames, ignore_index=True).to_csv(index=False).encode("utf-8"),
            file_name=f"gex_dex_{datetime.now(TIMEZONE_NY):%Y%m%d_%H%M}.csv", mime="text/csv")
    peso = "Volume" if weight_mode == WEIGHT_VOLUME else "Open Interest"
    st.caption(
        f"GEX = ±Gamma(BSM) × {peso} × 100 × S² × 0,01 (US$ por 1%; calls +, puts −). "
        f"DEX = Σ delta(BSM) × {peso} × 100 × spot (US$ de exposição direcional; "
        "delta de call positivo, de put negativo — DEX total positivo = viés comprador líquido). "
        "IV recalculada pelo mid (bisseção BSM com dividend yield); contratos sem cotação fora; "
        "zero gamma por varredura de spot; call wall ≥ spot, put wall ≤ spot. "
        "Atualização a cada 5 minutos. Se o yfinance retornar vencimentos vazios, "
        "o app usa a API direta do Yahoo (cookie + crumb). "
        "Proxy: não mede posicionamento real dos dealers; dados do Yahoo têm atraso.")


# ============================================================================
# Aba GEX 0DTE Yahoo — réplica da planilha "grafico QQQ" com dados do Yahoo
# Fórmulas EXATAS da planilha (colunas W:AK), sem mudar nenhum cálculo:
#   GEX call = Gamma_call * OI_call * Volume_call * 100 * spot^2 * 0,01
#   GEX put  = Gamma_put  * OI_put  * Volume_put  * 100 * spot^2 * 0,01
#   GEX      = GEX call - GEX put        (Call Wall = maior barra positiva;
#                                         Put Wall  = maior barra negativa)
#   DEX call = Delta_call * OI_call * Volume_call * 100
#   DEX put  = Delta_put  * OI_put  * Volume_put  * 100
#   DEX      = DEX call + DEX put
#   d1 call  = NORM.S.INV(Delta_call)    d1 put = NORM.S.INV(Delta_put + 1)
#   Vanna    = -pdf(d1) * (d1 - IV) / IV * OI   ;  VEX = Vanna call - Vanna put
# O Yahoo não entrega delta/gamma: são calculados por Black-Scholes com a
# IV ATM do vencimento (a mesma para todos os strikes). Com a IV de cada
# strike, a IV das asas (zerada ou muito esticada) infla o gamma longe do
# spot e desloca a wall (no exemplo CBOE de 10/12, Call Wall 646 -> 650;
# com IV ATM volta a 646/637). A quantidade absoluta pode diferir da CBOE,
# mas a proporção por strike é preservada (wall no mesmo strike). A coluna
# IV continua a do Yahoo em cada strike, como na planilha.
# Uso dele: GEX 0DTE acumulado + DEX 0DTE mostram o viés do dia; Call/Put
# Wall são as defesas; Vanna é o ajuste quando a IV anda.
# ============================================================================
from statistics import NormalDist as _NormalDist

_NORM_DIST = _NormalDist()
UP_VIVO, DOWN_VIVO = "#00ff88", "#ff2d55"


def _planilha_iv_atm(calls, puts, spot):
    """IV de referência do vencimento: média call/put do strike mais perto
    do spot com IV válida do Yahoo. É a IV do delta/gamma de todos os
    strikes (ver comentário acima)."""
    candidatos = {}
    for df in (calls, puts):
        if df is None or len(df) == 0:
            continue
        d = df.copy()
        for c in ("strike", "impliedVolatility"):
            if c not in d.columns:
                d[c] = np.nan
            d[c] = pd.to_numeric(d[c], errors="coerce")
        d = d[d["strike"].notna() & (d["strike"] > 0)
              & d["impliedVolatility"].between(MIN_IV, MAX_IV)]
        for strike, iv in zip(d["strike"], d["impliedVolatility"]):
            candidatos.setdefault(float(strike), []).append(float(iv))
    for strike in sorted(candidatos, key=lambda k: abs(k - spot)):
        ivs = candidatos[strike]
        if ivs:
            return sum(ivs) / len(ivs)
    return np.nan


def _planilha_side(df, is_call, spot, T, r, q, iv_ref=np.nan):
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=["strike", "iv", "volume", "oi", "delta", "gamma"])
    d = df.copy()
    for c in _NUM_COLS:
        if c not in d.columns:
            d[c] = np.nan
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[d["strike"].notna() & (d["strike"] > 0)].copy()
    if d.empty:
        return pd.DataFrame(columns=["strike", "iv", "volume", "oi", "delta", "gamma"])
    # IV pelo mid bid/ask com o MESMO T (horas até as 16:00 ET) do
    # delta/gamma — não pelo campo impliedVolatility do Yahoo. Aquele
    # campo não usa o tempo intradiário restante: no 0DTE da tarde ele
    # fica baixo demais para o T em horas, o gamma colapsa nos strikes
    # do spot (gráfico com 2 barras gigantes) e as walls caem um strike
    # abaixo da CBOE, como nos prints de 22/12. IV do mid com T
    # intradiário reproduz o gamma da CBOE: no arquivo CBOE de 10/12,
    # walls 646/637 e GEX acumulado a ~1% do oficial. O campo do Yahoo
    # só entra onde não há bid/ask para implied.
    iv_yahoo = d["impliedVolatility"].where(
        d["impliedVolatility"].between(MIN_IV, MAX_IV))
    two_sided = (d["bid"] > 0) & (d["ask"] >= d["bid"])
    mid = ((d["bid"] + d["ask"]) / 2.0).where(two_sided)
    iv_mid = pd.Series(
        implied_vol(mid.to_numpy(dtype=float), spot,
                    d["strike"].to_numpy(dtype=float), T, r, q,
                    np.full(len(d), is_call)), index=d.index)
    iv = iv_mid.fillna(iv_yahoo)
    # Referência ATM na mesma escala da IV do mid (a do campo Yahoo
    # limitaria o cap numa escala errada): IV do mid do strike válido
    # mais perto do spot deste lado; sem mid, cai para a ATM do Yahoo.
    validos = iv_mid[iv_mid.between(MIN_IV, MAX_IV)]
    if not validos.empty:
        perto = (d.loc[validos.index, "strike"] - spot).abs().idxmin()
        iv_ref = float(iv_mid.loc[perto])
    # Não descartar strike sem IV: a CBOE inclui todos os strikes, e
    # descartar um strike com volume/OI grandes desloca a wall. Sem IV
    # válida, usa a IV ATM do vencimento naquele strike.
    iv = iv.fillna(float(iv_ref)) if np.isfinite(iv_ref) and iv_ref > 0 else iv
    out = pd.DataFrame({
        "strike": d["strike"].astype(float),
        "iv": iv.astype(float),
        "volume": d["volume"].fillna(0.0).astype(float),
        "oi": d["openInterest"].fillna(0.0).astype(float),
    }).dropna(subset=["iv"])
    if out.empty:
        return out.assign(delta=[], gamma=[])
    K = out["strike"].to_numpy(dtype=float)
    # Delta/gamma com a IV de cada strike, como a CBOE entrega o gamma,
    # limitada a 0,6x–1,8x a IV ATM: preserva o skew (put abaixo do spot
    # com IV maior alarga o gamma e desloca a Put Wall para baixo, igual
    # ao gráfico oficial) sem deixar IV de asa zerada/esticada inflar o
    # gamma longe do spot. Sem IV ATM válida, usa a IV de cada strike.
    iv_strike = out["iv"].to_numpy(dtype=float)
    if np.isfinite(iv_ref) and iv_ref > 0:
        sigma = np.clip(iv_strike, 0.6 * float(iv_ref), 1.8 * float(iv_ref))
    else:
        sigma = iv_strike
    out["delta"] = bsm_delta(spot, K, T, sigma, r, q, np.full(len(out), is_call))
    out["gamma"] = bsm_gamma(spot, K, T, sigma, r, q)
    return out


def planilha_compute(calls, puts, spot, T, r=DEFAULT_RATE, q=0.006):
    """Réplica exata das fórmulas da planilha grafico QQQ sobre a cadeia Yahoo."""
    iv_ref = _planilha_iv_atm(calls, puts, spot)
    c = _planilha_side(calls, True, spot, T, r, q, iv_ref).add_suffix("_call").rename(
        columns={"strike_call": "strike"})
    p = _planilha_side(puts, False, spot, T, r, q, iv_ref).add_suffix("_put").rename(
        columns={"strike_put": "strike"})
    res = c.merge(p, on="strike", how="outer").fillna(0.0).sort_values("strike")
    res = res.head(497).reset_index(drop=True)  # limite da planilha: linha 500
    res["gex_call"] = (res["gamma_call"] * res["oi_call"] * res["volume_call"]
                       * 100 * spot ** 2 * 0.01)
    res["gex_put"] = (res["gamma_put"] * res["oi_put"] * res["volume_put"]
                      * 100 * spot ** 2 * 0.01)
    res["gex"] = res["gex_call"] - res["gex_put"]
    res["dex_call"] = res["delta_call"] * res["oi_call"] * res["volume_call"] * 100
    res["dex_put"] = res["delta_put"] * res["oi_put"] * res["volume_put"] * 100
    res["dex"] = res["dex_call"] + res["dex_put"]

    def _vanna(delta, iv, oi, is_call):
        valores = []
        for dl, sg, o in zip(delta, iv, oi):
            prob = dl if is_call else dl + 1.0
            if 0.0 < prob < 1.0 and sg > 0:
                d1 = _NORM_DIST.inv_cdf(prob)
                pdf = math.exp(-0.5 * d1 * d1) / SQRT_2PI
                valores.append(-pdf * (d1 - sg) / sg * o)
            else:
                valores.append(0.0)
        return valores

    res["vanna_call"] = _vanna(res["delta_call"], res["iv_call"], res["oi_call"], True)
    res["vanna_put"] = _vanna(res["delta_put"], res["iv_put"], res["oi_put"], False)
    res["vex"] = res["vanna_call"] - res["vanna_put"]
    res["gex_acumulado"] = res["gex"].cumsum()
    res["vex_chart"] = np.where((res["iv_call"] == 0) | (res["iv_put"] == 0),
                                np.nan, res["vex"])
    return res


def planilha_summary(res, spot):
    idx_call = int(np.argmax(res["gex"].values))
    idx_put = int(np.argmin(res["gex"].values))
    return {
        "spot": spot,
        "call_wall": float(res["strike"].iloc[idx_call]),
        "put_wall": float(res["strike"].iloc[idx_put]),
        "gex_acumulado": float(res["gex"].sum()),
        "net_dex": float(res["dex"].sum()),
        "net_vex": float(res["vex"].sum()),
    }


def _planilha_chart(res, col, title, spot, call_wall, put_wall):
    d = res.dropna(subset=[col])
    colors = [UP_VIVO if v >= 0 else DOWN_VIVO for v in d[col]]
    fig = go.Figure(go.Bar(
        x=d["strike"], y=d[col], width=0.85,
        marker=dict(color=colors, opacity=1.0, line=dict(color=colors, width=1.2)),
        hovertemplate="Strike %{x:,.0f}<br>%{y:,.0f}<extra></extra>"))
    # Rótulos em alturas/lados diferentes: com spot e walls a 1 strike
    # um do outro, os três no topo se sobrepunham e ficavam ilegíveis.
    for xv, cor, dash, txt, pos in ((spot, "#ffffff", "dash", "Spot", "top"),
                                    (call_wall, UP_VIVO, "dashdot", "Call Wall", "top right"),
                                    (put_wall, DOWN_VIVO, "dashdot", "Put Wall", "top left")):
        fig.add_vline(x=xv, line_color=cor, line_width=2.5, line_dash=dash,
                      annotation_text=txt, annotation_position=pos)
    fig.update_layout(
        title=title, xaxis_title="Strike", height=430, template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.06)",
        margin=dict(l=10, r=10, t=50, b=10), font=dict(color="#ffffff", size=13),
        xaxis=dict(range=[spot * 0.965, spot * 1.035], dtick=5,
                   tickformat=",.0f",
                   gridcolor="rgba(255,255,255,0.18)",
                   zerolinecolor="rgba(255,255,255,0.45)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.18)",
                   zerolinecolor="rgba(255,255,255,0.55)", zerolinewidth=1.5),
        showlegend=False)
    return fig


def _planilha_buscar(symbol="QQQ", max_vencimentos=1):  # só 0DTE, a pedido dele
    """Busca os vencimentos mais próximos no Yahoo e calcula pela planilha."""
    tk = yf.Ticker(symbol)
    now_ny = pd.Timestamp.now(tz=TIMEZONE_NY)
    all_exps, exp_ts, spot_direto, fonte, exp_err = _gex_get_expirations(tk, symbol)
    if not all_exps:
        # Yahoo limitou a lista (429/vazia): QQQ/SPY têm vencimento em dia
        # útil, então tenta as próximas datas direto na cadeia.
        candidatas = []
        dia = now_ny.normalize()
        for i in range(8):
            d = dia + pd.Timedelta(days=i)
            if d.weekday() < 5:
                candidatas.append(d.strftime("%Y-%m-%d"))
                break  # só o 0DTE
        all_exps = tuple(candidatas)
        exp_ts = {e: _exp_str_to_ts(e) for e in all_exps}
        fonte = "datas-candidatas"
    open_exps = _gex_open_expirations(all_exps, now_ny)
    if not open_exps:
        raise RuntimeError("todos os vencimentos retornados já expiraram")
    spot = spot_direto if np.isfinite(spot_direto) and spot_direto > 0 else _gex_get_spot(tk)
    if not np.isfinite(spot) or spot <= 0:
        raise RuntimeError("spot indisponível no Yahoo")
    q = GEX_DIVIDEND_YIELD.get(symbol, 0.0)
    resultados = {}
    ultimo_erro = ""
    for exp in open_exps:
        if len(resultados) >= max_vencimentos:
            break
        try:
            _, calls, puts = _gex_fetch_chain(tk, symbol, exp, exp_ts)
        except Exception as exc:
            ultimo_erro = str(exc)
            continue
        T = years_to_close(exp, now_ny)
        res = planilha_compute(calls, puts, spot, T, DEFAULT_RATE, q)
        if not res.empty:
            resultados[exp] = res
    if not resultados:
        raise RuntimeError(
            "Yahoo limitou as buscas (429) e nenhuma cadeia voltou; "
            "aguarde 2–5 minutos sem clicar e tente uma vez. " + ultimo_erro[:160])
    return {"symbol": symbol, "spot": float(spot), "fonte": fonte,
            "buscado_em": now_ny.strftime("%d/%m %H:%M ET"),
            "resultados": resultados}


def render_gex_planilha():
    st.subheader("GEX 0DTE Yahoo — cálculo da planilha grafico QQQ")
    st.caption(
        "Mesmas fórmulas da planilha (Gamma/Delta × Open Interest × Volume), "
        "com a cadeia do Yahoo Finance. Delta/gamma calculados por Black-Scholes "
        "com a IV de cada strike pelo mid bid/ask e tempo até as 16:00 ET (limitada a 0,6x–1,8x a IV ATM, "
        "para preservar o skew sem inflar as asas): a quantidade pode diferir da CBOE, a proporção por "
        "strike e a wall são as mesmas. GEX acumulado + DEX mostram o viés do dia.")
    col_ativo, col_botao = st.columns([1, 3])
    symbol = col_ativo.selectbox("Ativo", ["QQQ", "SPY", "^NDX", "^SPX"],
                                 index=0, key="planilha_symbol")
    if col_botao.button("Buscar no Yahoo Finance", key="planilha_buscar"):
        try:
            with st.spinner("Buscando cadeia no Yahoo Finance..."):
                st.session_state["gex_planilha"] = _planilha_buscar(symbol, 1)
        except Exception as exc:
            st.error(f"Falha no Yahoo Finance: {exc} "
                     "Nenhum número velho é mostrado; tente de novo ou use o CSV da CBOE.")
            st.session_state.pop("gex_planilha", None)
    dados = st.session_state.get("gex_planilha")
    if not dados:
        st.info("Clique em **Buscar no Yahoo Finance** para carregar o GEX 0DTE.")
        return
    vencimentos = list(dados["resultados"].keys())
    from datetime import date as _date

    def _rotulo(v):
        try:
            dte = (_date.fromisoformat(str(v)[:10]) - _date.today()).days
        except ValueError:
            return str(v)
        if dte == 0:
            return f"{v} (0DTE — hoje)"
        if dte == 1:
            return f"{v} (1 dia)"
        return f"{v} ({dte} dias)" if dte > 1 else str(v)

    escolha = st.selectbox("Vencimento", vencimentos, index=0,
                           format_func=_rotulo, key="planilha_vencimento")
    res = dados["resultados"][escolha]
    spot = dados["spot"]
    s = planilha_summary(res, spot)
    st.caption(f"{dados['symbol']} · spot {spot:,.2f} · buscado {dados['buscado_em']} "
               f"· fonte {dados['fonte']}")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Spot", f"{s['spot']:,.2f}")
    c2.metric("Call Wall", f"{s['call_wall']:,.0f}")
    c3.metric("Put Wall", f"{s['put_wall']:,.0f}")
    c4.metric("GEX acumulado (total)", f"{s['gex_acumulado']:,.0f}")
    c5.metric("Net DEX 0DTE", f"{s['net_dex']:,.0f}")
    c6.metric("Net VEX", f"{s['net_vex']:,.0f}")
    vies_gex = "positivo (dealer freia / retorno ao valor)" if s["gex_acumulado"] > 0 \
        else "negativo (dealer amplifica / aceitação)"
    vies_dex = "comprador" if s["net_dex"] > 0 else "vendedor"
    st.info(f"Viés do dia pela sua leitura: GEX acumulado {vies_gex}; "
            f"DEX 0DTE {vies_dex}. Defesas: Put Wall {s['put_wall']:,.0f} — "
            f"Call Wall {s['call_wall']:,.0f}.")
    stretch(st.plotly_chart,
            _planilha_chart(res, "gex", "GEX — Gamma por strike", spot,
                            s["call_wall"], s["put_wall"]),
            key="planilha_chart_gex", config={"displayModeBar": False})
    stretch(st.plotly_chart,
            _planilha_chart(res, "dex", "DEX — Delta por strike", spot,
                            s["call_wall"], s["put_wall"]),
            key="planilha_chart_dex", config={"displayModeBar": False})
    stretch(st.plotly_chart,
            _planilha_chart(res, "vex_chart", "VANNA (VEX) — por strike", spot,
                            s["call_wall"], s["put_wall"]),
            key="planilha_chart_vex", config={"displayModeBar": False})
    fig_acum = go.Figure(go.Scatter(
        x=res["strike"], y=res["gex_acumulado"], mode="lines",
        line=dict(color="#ffffff", width=2.5),
        hovertemplate="Strike %{x:,.0f}<br>GEX acumulado %{y:,.0f}<extra></extra>"))
    fig_acum.add_hline(y=0, line_color="rgba(255,255,255,0.55)", line_width=1.5)
    fig_acum.add_vline(x=spot, line_color="#ffffff", line_width=2.5,
                       line_dash="dash", annotation_text="Spot",
                       annotation_position="top")
    fig_acum.update_layout(
        title="GEX acumulado por strike", xaxis_title="Strike", height=380,
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.06)", margin=dict(l=10, r=10, t=50, b=10),
        font=dict(color="#ffffff", size=13),
        xaxis=dict(range=[spot * 0.965, spot * 1.035],
                   gridcolor="rgba(255,255,255,0.18)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.18)"), showlegend=False)
    stretch(st.plotly_chart, fig_acum, key="planilha_chart_acum",
            config={"displayModeBar": False})
    st.download_button(
        "Baixar resultados por strike (CSV)",
        data=res.to_csv(index=False).encode("utf-8"),
        file_name="gex_dex_vanna_yahoo_planilha.csv", mime="text/csv",
        key="planilha_download")


# ============================================================================
# Main
# ============================================================================
def _fragment(fn, every):
    return st.fragment(run_every=every)(fn)


def main():
    st.title("VIÉS MACRO 15M")
    with st.sidebar:
        with st.expander("📊 Parâmetros do painel", expanded=True):
            rsi_len = st.number_input("Período RSI", 2, 50, RSI_PERIOD)
            ma_len = st.number_input("Média Móvel no RSI (SMA)", 2, 50, RSI_MA_PERIOD)
            include_extended = st.checkbox("Incluir Pré / After-Market", value=False)
            closed_only = st.checkbox("Somente candles fechados (sem repaint)", value=True)
            max_delay = st.number_input(
                "Atraso máx. p/ placar (min)", 0.0, 15.0, MAX_DATA_DELAY_MIN, step=0.5,
                help="Padrão 3 min: o Yahoo atrasa e 1 min zerava o placar com frequência.")
            group_equal = st.checkbox(
                "Breadth com peso igual por grupo", value=False,
                help="Cada grupo (Índices, Bancos, Ações, Forex, Cripto, Vol) pesa igual no placar, "
                     "reduzindo dupla contagem de ativos correlacionados.")
            auto_refresh = st.checkbox(f"Auto-atualizar ({MACRO_REFRESH_S}s)", value=True)
            candles_chart = st.slider("Candles visíveis no gráfico", 30, 150, 78)
            ncols = st.slider("Colunas de gráficos", 2, 4, 3)

        with st.expander("📐 Alinhamento de médias (1m)"):
            ma_tol = st.slider("Tolerância de espaçamento (%)", 1.0, 100.0, MA_TOL_DEFAULT, step=1.0)
            ma_sound = st.checkbox("Alarme sonoro", value=True)

        with st.expander("⚖️ Pesos RSS_t (w_i)"):
            weight_mode = st.radio("Esquema de pesos",
                                   ["Ponderado (padrão)", "Pesos iguais (1.0)", "Ajuste manual"], index=0)
            rss_weights = {t: 1.0 for t in TICKERS}
            if weight_mode != "Pesos iguais (1.0)":
                rss_weights.update(DEFAULT_RSS_WEIGHTS)
            if weight_mode == "Ajuste manual":
                for key_t in DEFAULT_RSS_WEIGHTS:
                    rss_weights[key_t] = st.number_input(
                        f"Peso {label(key_t)}", 0.0, 5.0, float(DEFAULT_RSS_WEIGHTS[key_t]),
                        step=0.25, key=f"w_{key_t}")

        if stretch(st.button, "🔄 Atualizar Agora"):
            st.cache_data.clear()

    macro_args = (int(rsi_len), int(ma_len), include_extended, closed_only, candles_chart,
                  ncols, rss_weights, float(max_delay), float(ma_tol), bool(ma_sound),
                  bool(group_equal))
    aba_macro, aba_gex = st.tabs(["Viés Macro 15M", "GEX 0DTE Yahoo (planilha)"])
    with aba_macro:
        _fragment(lambda: render_dashboard(*macro_args),
                  MACRO_REFRESH_S if auto_refresh else None)()
    with aba_gex:
        render_gex_planilha()


if __name__ == "__main__":
    main()
