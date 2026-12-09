"""
gex.py — Gamma Exposure (GEX) intradiário via cadeia de opções do Yahoo Finance.

Interface usada pelo app.py (inalterada):
    WEIGHT_VOLUME, WEIGHT_OI, DEFAULT_RATE
    gex_regime(gex_total) -> str
    calculate_many(symbols, r, max_expirations, weight_mode, window_pct) -> {símbolo: dict}

Melhorias de precisão em relação a um BSM "simples":
  1. T = tempo (em anos, com minutos) até 16:00 ET do vencimento, com piso de 15 min
     (gamma ~ 1/sqrt(T) explode perto do fechamento em 0DTE).
  2. IV recalculada pelo MID (bid+ask)/2 invertendo o BSM; a IV do Yahoo é só fallback
     e só vale entre MIN_IV e MAX_IV.
  3. Contratos sem cotação (bid = ask = 0) são descartados.
  4. BSM com dividend yield (Merton): q por ativo (aproximação fixa em DIVIDEND_YIELD).
  5. Zero Gamma por VARREDURA DE SPOT: recalcula o gamma de todos os contratos para uma
     grade de spots e acha onde o GEX líquido troca de sinal (cruzamento mais próximo do spot).
  6. Call Wall = maior GEX de calls em strikes >= spot; Put Wall = maior |GEX| de puts em strikes <= spot.
  7. Fallback automático para Open Interest se o volume do dia vier zerado (mercado fechado/pré),
     sinalizado em r["error"] como aviso (o app mostra em "Avisos").
  8. Download das cadeias em paralelo (ThreadPoolExecutor), por vencimento e por símbolo.

GEX (US$ por 1% de movimento) = ± Gamma(BSM) × peso × 100 × S² × 0,01  (calls +, puts −).
É um proxy: não mede o posicionamento real dos dealers, e os dados do Yahoo têm atraso.

Chaves retornadas por símbolo:
    symbol, spot, call_wall, put_wall, zero_gamma, gex_total, by_strike (index = strike;
    colunas "call" e "put", put negativo), expirations, n_contracts, error,
    by_expiry (GEX total por vencimento), profile (DataFrame spot x gex líquido),
    weight_used, dte_days (dias até o 1º vencimento usado).
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytz
import yfinance as yf

try:  # scipy é opcional
    from scipy.special import ndtr as _ndtr
except Exception:  # pragma: no cover
    _erf = np.frompyfunc(math.erf, 1, 1)

    def _ndtr(x):
        x = np.asarray(x, dtype=float)
        return 0.5 * (1.0 + _erf(x / math.sqrt(2.0)).astype(float))


WEIGHT_VOLUME = "volume"
WEIGHT_OI = "oi"
DEFAULT_RATE = 0.045

TZ_NY = pytz.timezone("America/New_York")
SQRT_2PI = math.sqrt(2.0 * math.pi)
YEAR_S = 365.0 * 24.0 * 3600.0
T_FLOOR = 15.0 * 60.0 / YEAR_S          # 15 min
MIN_IV, MAX_IV = 0.02, 3.0
GRID_POINTS = 161
MAX_WORKERS = 6

# Dividend yield aproximado (a.a.). Ajuste se quiser mais precisão.
DIVIDEND_YIELD: Dict[str, float] = {
    "SPY": 0.013, "^SPX": 0.013, "^GSPC": 0.013,
    "QQQ": 0.006, "^NDX": 0.007,
    "IWM": 0.012, "DIA": 0.017,
    "NVDA": 0.0003, "TSLA": 0.0, "AAPL": 0.005, "MSFT": 0.007, "AMZN": 0.0,
}


# ----------------------------------------------------------------------------
# Black-Scholes-Merton
# ----------------------------------------------------------------------------
def bsm_gamma(S, K, T, sigma, r, q):
    """Gamma BSM com dividend yield. Aceita arrays (broadcast)."""
    vol_t = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / vol_t
    return np.exp(-q * T) * np.exp(-0.5 * d1 ** 2) / (SQRT_2PI * S * vol_t)


def bsm_price(S, K, T, sigma, r, q, is_call):
    vol_t = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / vol_t
    d2 = d1 - vol_t
    disc_q, disc_r = np.exp(-q * T), np.exp(-r * T)
    call = S * disc_q * _ndtr(d1) - K * disc_r * _ndtr(d2)
    put = K * disc_r * _ndtr(-d2) - S * disc_q * _ndtr(-d1)
    return np.where(is_call, call, put)


def implied_vol(price, S, K, T, r, q, is_call, iters: int = 50) -> np.ndarray:
    """IV por bisseção vetorizada. NaN quando o preço está fora dos limites do BSM."""
    price = np.asarray(price, dtype=float)
    K = np.asarray(K, dtype=float)
    is_call = np.asarray(is_call, dtype=bool)
    lo = np.full(price.shape, MIN_IV)
    hi = np.full(price.shape, MAX_IV)
    p_lo = bsm_price(S, K, T, lo, r, q, is_call)
    p_hi = bsm_price(S, K, T, hi, r, q, is_call)
    valid = np.isfinite(price) & (price >= p_lo) & (price <= p_hi)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        too_high = bsm_price(S, K, T, mid, r, q, is_call) > price
        hi = np.where(too_high, mid, hi)
        lo = np.where(too_high, lo, mid)
    return np.where(valid, 0.5 * (lo + hi), np.nan)


# ----------------------------------------------------------------------------
# Tempo, spot, regime
# ----------------------------------------------------------------------------
def years_to_close(expiry: str, now_ny: pd.Timestamp) -> float:
    """Anos até 16:00 ET do vencimento, com piso de 15 min."""
    exp_close = pd.Timestamp(expiry).tz_localize(TZ_NY) + pd.Timedelta(hours=16)
    return max((exp_close - now_ny).total_seconds() / YEAR_S, T_FLOOR)


def gex_regime(gex_total: float) -> str:
    if gex_total is None or not np.isfinite(gex_total) or abs(gex_total) < 1e5:
        return "NEUTRO"
    return "GAMMA POSITIVO (estabiliza)" if gex_total > 0 else "GAMMA NEGATIVO (amplifica)"


def _get_spot(tk: yf.Ticker) -> float:
    try:
        v = float(tk.fast_info["last_price"])
        if np.isfinite(v) and v > 0:
            return v
    except Exception:
        pass
    try:
        h = tk.history(period="1d", interval="1m")
        h = h.dropna(subset=["Close"])
        if not h.empty:
            return float(h["Close"].iloc[-1])
    except Exception:
        pass
    return float("nan")


# ----------------------------------------------------------------------------
# Limpeza da cadeia
# ----------------------------------------------------------------------------
_NUM_COLS = ("strike", "bid", "ask", "lastPrice", "volume", "openInterest", "impliedVolatility")


def prepare_expiry(
    calls: Optional[pd.DataFrame],
    puts: Optional[pd.DataFrame],
    spot: float,
    T: float,
    r: float,
    q: float,
    window_pct: float,
) -> pd.DataFrame:
    """Limpa calls+puts de um vencimento. Retorna colunas:
    strike, is_call, iv, volume, oi."""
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
        d = d[(d["bid"].fillna(0) > 0) | (d["ask"].fillna(0) > 0)]   # sem cotação = fora
        if d.empty:
            continue

        two_sided = (d["bid"] > 0) & (d["ask"] >= d["bid"])
        mid = ((d["bid"] + d["ask"]) / 2.0).where(two_sided)
        iv_mid = implied_vol(
            mid.to_numpy(dtype=float), spot, d["strike"].to_numpy(dtype=float),
            T, r, q, np.full(len(d), is_call),
        )
        iv_yahoo = d["impliedVolatility"].where(d["impliedVolatility"].between(MIN_IV, MAX_IV))
        iv = pd.Series(iv_mid, index=d.index).fillna(iv_yahoo)

        out = pd.DataFrame({
            "strike": d["strike"].astype(float),
            "is_call": is_call,
            "iv": iv,
            "volume": d["volume"].astype(float),
            "oi": d["openInterest"].astype(float),
        }).dropna(subset=["iv"])
        frames.append(out)

    if not frames:
        return pd.DataFrame(columns=["strike", "is_call", "iv", "volume", "oi"])
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------------
# Agregação
# ----------------------------------------------------------------------------
def zero_gamma_from_profile(grid: np.ndarray, prof: np.ndarray, spot: float) -> float:
    """Cruzamento de sinal mais próximo do spot, com interpolação linear."""
    s = np.sign(prof)
    idx = np.where(s[:-1] * s[1:] < 0)[0]
    if len(idx) == 0:
        return float("nan")
    i = idx[np.argmin(np.abs(grid[idx] - spot))]
    return float(grid[i] - prof[i] * (grid[i + 1] - grid[i]) / (prof[i + 1] - prof[i]))


def aggregate(contracts: pd.DataFrame, spot: float, r: float, q: float, window_pct: float) -> dict:
    """contracts: strike, is_call, iv, w (peso bruto), T, exp. Retorna métricas de GEX."""
    K = contracts["strike"].to_numpy(dtype=float)
    iv = contracts["iv"].to_numpy(dtype=float)
    T = contracts["T"].to_numpy(dtype=float)
    sign = np.where(contracts["is_call"].to_numpy(dtype=bool), 1.0, -1.0)
    sw = sign * contracts["w"].to_numpy(dtype=float) * 100.0   # contratos -> ações

    gex_c = bsm_gamma(spot, K, T, iv, r, q) * sw * spot ** 2 * 0.01
    tab = contracts.assign(gex=gex_c)

    by_strike = (
        tab.assign(side=np.where(tab["is_call"], "call", "put"))
        .pivot_table(index="strike", columns="side", values="gex", aggfunc="sum", fill_value=0.0)
        .reindex(columns=["call", "put"], fill_value=0.0)
        .sort_index()
    )
    by_expiry = tab.groupby("exp")["gex"].sum().to_dict()

    calls_up = by_strike.loc[by_strike.index >= spot, "call"]
    puts_dn = by_strike.loc[by_strike.index <= spot, "put"]
    call_wall = float(calls_up.idxmax()) if (not calls_up.empty and calls_up.max() > 0) else float("nan")
    put_wall = float(puts_dn.idxmin()) if (not puts_dn.empty and puts_dn.min() < 0) else float("nan")

    # Varredura de spot: recalcula o gamma de todos os contratos em cada ponto da grade
    w = max(window_pct, 0.02)
    grid = np.linspace(spot * (1 - w), spot * (1 + w), GRID_POINTS)
    S = grid[:, None]
    prof = (bsm_gamma(S, K[None, :], T[None, :], iv[None, :], r, q) * sw[None, :] * S ** 2 * 0.01).sum(axis=1)
    zg = zero_gamma_from_profile(grid, prof, spot)

    return {
        "by_strike": by_strike,
        "by_expiry": {k: float(v) for k, v in by_expiry.items()},
        "call_wall": call_wall,
        "put_wall": put_wall,
        "zero_gamma": zg,
        "gex_total": float(gex_c.sum()),
        "profile": pd.DataFrame({"spot": grid, "gex": prof}),
    }


# ----------------------------------------------------------------------------
# Download + cálculo por símbolo
# ----------------------------------------------------------------------------
def _empty(symbol: str, error: str = "") -> dict:
    return {
        "symbol": symbol, "spot": float("nan"),
        "call_wall": float("nan"), "put_wall": float("nan"), "zero_gamma": float("nan"),
        "gex_total": 0.0, "by_strike": pd.DataFrame(columns=["call", "put"]),
        "expirations": [], "n_contracts": 0, "error": error,
        "by_expiry": {}, "profile": pd.DataFrame(columns=["spot", "gex"]),
        "weight_used": "", "dte_days": float("nan"),
    }


def _open_expirations(options: Tuple[str, ...], now_ny: pd.Timestamp) -> List[str]:
    out = []
    for e in options:
        if pd.Timestamp(e).tz_localize(TZ_NY) + pd.Timedelta(hours=16) > now_ny:
            out.append(e)
    return out


def _fetch_chain(tk: yf.Ticker, exp: str):
    ch = tk.option_chain(exp)
    return exp, ch.calls, ch.puts


def calculate_one(
    symbol: str,
    r: float = DEFAULT_RATE,
    max_expirations: int = 1,
    weight_mode: str = WEIGHT_VOLUME,
    window_pct: float = 0.10,
    pool: Optional[ThreadPoolExecutor] = None,
) -> dict:
    res = _empty(symbol)
    try:
        tk = yf.Ticker(symbol)
        now_ny = pd.Timestamp.now(tz=TZ_NY)
        exps = _open_expirations(tuple(tk.options or ()), now_ny)[: max(1, int(max_expirations))]
        if not exps:
            res["error"] = "sem vencimentos disponíveis"
            return res
        spot = _get_spot(tk)
        if not np.isfinite(spot) or spot <= 0:
            res["error"] = "spot indisponível"
            return res

        own_pool = pool is None
        ex = pool or ThreadPoolExecutor(max_workers=MAX_WORKERS)
        try:
            chains = list(ex.map(lambda e: _fetch_chain(tk, e), exps))
        finally:
            if own_pool:
                ex.shutdown(wait=False)

        q = DIVIDEND_YIELD.get(symbol, 0.0)
        pieces = []
        for exp, calls, puts in chains:
            T = years_to_close(exp, now_ny)
            d = prepare_expiry(calls, puts, spot, T, r, q, window_pct)
            if d.empty:
                continue
            d["T"] = T
            d["exp"] = exp
            pieces.append(d)
        if not pieces:
            res.update(spot=spot, error="cadeia vazia após filtros (sem cotação/IV válida)")
            return res

        contracts = pd.concat(pieces, ignore_index=True)
        notes = []
        weight_used = WEIGHT_OI if weight_mode == WEIGHT_OI else WEIGHT_VOLUME
        if weight_used == WEIGHT_VOLUME and contracts["volume"].sum() <= 0:
            weight_used = WEIGHT_OI
            notes.append("volume zerado; usando Open Interest")
        contracts["w"] = contracts["volume"] if weight_used == WEIGHT_VOLUME else contracts["oi"]
        contracts = contracts[contracts["w"] > 0]
        if contracts.empty:
            res.update(spot=spot, expirations=exps, error="sem volume/OI nos strikes da janela")
            return res

        agg = aggregate(contracts, spot, r, q, window_pct)
        used = sorted(contracts["exp"].unique())
        first = pd.Timestamp(used[0]).tz_localize(TZ_NY) + pd.Timedelta(hours=16)
        dte = max((first - now_ny).total_seconds() / 86400.0, 0.0)
        if dte > 1.5:
            notes.append(f"vencimento mais próximo é {used[0]} (não é 0DTE)")

        res.update(agg)
        res.update(
            spot=spot, expirations=used, n_contracts=int(len(contracts)),
            weight_used=weight_used, dte_days=float(dte),
            error=" / ".join(notes),
        )
        return res
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {exc}"[:160]
        return res


def calculate_many(
    symbols: List[str],
    r: float = DEFAULT_RATE,
    max_expirations: int = 1,
    weight_mode: str = WEIGHT_VOLUME,
    window_pct: float = 0.10,
) -> Dict[str, dict]:
    """Calcula vários símbolos em paralelo. Preserva a ordem de `symbols`."""
    symbols = list(dict.fromkeys(symbols))
    if not symbols:
        return {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as outer, \
            ThreadPoolExecutor(max_workers=MAX_WORKERS) as inner:
        futs = {
            s: outer.submit(calculate_one, s, r, max_expirations, weight_mode, window_pct, inner)
            for s in symbols
        }
        return {s: f.result() for s, f in futs.items()}
