"""
gex.py — Gamma Exposure (GEX) a partir da cadeia pública de opções (yfinance).

Sem dependência de Streamlit: pode ser testado e usado em scripts/notebooks.

Metodologia
-----------
* Gamma Black-Scholes-Merton (com dividend yield q), calculado de forma
  VETORIZADA em NumPy. É numericamente idêntico a
  ``py_vollib.black_scholes_merton.greeks.analytical.gamma`` (validado nos
  testes), mas ~100x mais rápido que chamar a biblioteca linha a linha.
* GEX por contrato (padrão: Volume x Open Interest):

      GEX_k = sum_i sinal_i * Gamma_i * Volume_i * OI_i * S^2 * 0.01 * M

  sinal = +1 para calls, -1 para puts; M = 100 (multiplicador do contrato).
  Modos alternativos de peso: só volume ou só open interest.
* Call GEX = soma do GEX das calls; Put GEX = soma em módulo do GEX das puts;
  Net GEX = Call GEX - Put GEX.
* Call Wall / Put Wall: strike com o MAIOR GEX de calls / o MAIOR GEX (em
  módulo) de puts.
* Zero Gamma (gamma flip): spot hipotético em que o GEX líquido muda de sinal
  (reprecifica todas as opções numa grade de spots ao redor do preço atual).

Aviso: a convenção (calls +, puts -) e o uso de volume são PROXIES. Não
representam o posicionamento real dos dealers. Dados do Yahoo têm atraso.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

NY_TZ = "America/New_York"
MARKET_CLOSE_HHMM = "16:00"
CONTRACT_MULTIPLIER = 100
MIN_T_DAYS = 1.0 / 24.0          # piso de 1h: evita gamma explodir em 0DTE perto do fechamento
IV_MIN, IV_MAX = 0.01, 5.0       # descarta IVs degeneradas do Yahoo
DEFAULT_RATE = 0.045
DEFAULT_WINDOW_PCT = 0.10        # só strikes dentro de ±10% do spot
ZERO_GAMMA_SPAN = 0.08           # grade de spots do gamma flip: ±8%
ZERO_GAMMA_POINTS = 161

WEIGHT_VOLUME = "volume"
WEIGHT_OI = "open_interest"
WEIGHT_VOL_OI = "vol_oi"        # Volume x Open Interest (padrão)

RAW_COLUMNS = ["expiration", "type", "strike", "iv", "volume", "open_interest", "T"]


# ---------------------------------------------------------------------------
# Black-Scholes-Merton
# ---------------------------------------------------------------------------
def bs_gamma(S, K, T, r, q, sigma) -> np.ndarray:
    """Gamma BSM vetorizado (igual para call e put).

    Gamma = e^{-qT} * phi(d1) / (S * sigma * sqrt(T)),
    d1 = [ln(S/K) + (r - q + sigma^2/2) T] / (sigma sqrt(T)).
    Entradas inválidas (T<=0, sigma<=0, S<=0, K<=0) retornam 0.
    """
    S, K, T, r, q, sigma = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (S, K, T, r, q, sigma)))
    valid = (S > 0) & (K > 0) & (T > 0) & (sigma > 0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        sqrt_t = np.sqrt(T)
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrt_t)
        g = np.exp(-q * T) * np.exp(-0.5 * d1**2) / np.sqrt(2.0 * np.pi) / (S * sigma * sqrt_t)
    return np.where(valid & np.isfinite(g), g, 0.0)


# ---------------------------------------------------------------------------
# Cálculo puro (sem rede)
# ---------------------------------------------------------------------------
def compute_gex_frame(
    raw: pd.DataFrame,
    spot: float,
    r: float = DEFAULT_RATE,
    q: float = 0.0,
    weight_mode: str = WEIGHT_VOL_OI,
    window_pct: float = DEFAULT_WINDOW_PCT,
) -> pd.DataFrame:
    """Filtra a cadeia e calcula gamma/GEX por contrato.

    `raw` precisa das colunas RAW_COLUMNS (T em anos). Retorna DataFrame com
    colunas extras: weight, gamma, sign, gex.
    """
    if raw is None or raw.empty or not np.isfinite(spot) or spot <= 0:
        return pd.DataFrame(columns=RAW_COLUMNS + ["weight", "gamma", "sign", "gex"])

    df = raw.copy()
    vol = df["volume"].astype(float)
    oi = df["open_interest"].astype(float)
    if weight_mode == WEIGHT_VOL_OI:
        df["weight"] = vol * oi
    elif weight_mode == WEIGHT_VOLUME:
        df["weight"] = vol
    elif weight_mode == WEIGHT_OI:
        df["weight"] = oi
    else:
        raise ValueError(f"weight_mode inválido: {weight_mode!r}")

    keep = (
        (df["weight"] > 0)
        & df["iv"].between(IV_MIN, IV_MAX)
        & ((df["strike"] / spot - 1.0).abs() <= window_pct)
        & (df["T"] > 0)
    )
    df = df[keep].copy()
    if df.empty:
        return pd.DataFrame(columns=RAW_COLUMNS + ["weight", "gamma", "sign", "gex"])

    df["gamma"] = bs_gamma(spot, df["strike"].to_numpy(), df["T"].to_numpy(), r, q, df["iv"].to_numpy())
    df = df[df["gamma"] > 0].copy()
    df["sign"] = np.where(df["type"] == "call", 1.0, -1.0)
    df["gex"] = df["sign"] * df["gamma"] * df["weight"] * CONTRACT_MULTIPLIER * spot**2 * 0.01
    return df.reset_index(drop=True)


def zero_gamma_level(
    df: pd.DataFrame,
    spot: float,
    r: float = DEFAULT_RATE,
    q: float = 0.0,
    span: float = ZERO_GAMMA_SPAN,
    n_points: int = ZERO_GAMMA_POINTS,
) -> float:
    """Spot hipotético em que o GEX líquido cruza zero (o cruzamento mais próximo do spot atual)."""
    if df.empty:
        return float("nan")
    grid = np.linspace(spot * (1 - span), spot * (1 + span), n_points)
    K = df["strike"].to_numpy()[:, None]
    T = df["T"].to_numpy()[:, None]
    iv = df["iv"].to_numpy()[:, None]
    coef = (df["sign"] * df["weight"]).to_numpy()[:, None]

    gamma = bs_gamma(grid[None, :], K, T, r, q, iv)
    net = (coef * gamma).sum(axis=0) * CONTRACT_MULTIPLIER * grid**2 * 0.01

    sgn = np.sign(net)
    cross = np.where(sgn[:-1] * sgn[1:] < 0)[0]
    if cross.size == 0:
        return float("nan")
    x0, x1, y0, y1 = grid[cross], grid[cross + 1], net[cross], net[cross + 1]
    levels = x0 - y0 * (x1 - x0) / (y1 - y0)
    return float(levels[np.argmin(np.abs(levels - spot))])


def summarize_gex(df: pd.DataFrame, spot: float, r: float = DEFAULT_RATE, q: float = 0.0) -> Dict[str, Any]:
    """Agrega o GEX por strike e extrai total, walls e zero gamma."""
    out: Dict[str, Any] = {
        "gex_total": 0.0, "net_gex": 0.0, "call_gex": 0.0, "put_gex": 0.0,
        "call_wall": float("nan"), "call_wall_gex": 0.0,
        "put_wall": float("nan"), "put_wall_gex": 0.0,
        "zero_gamma": float("nan"),
        "by_strike": pd.DataFrame(columns=["call", "put", "net"]),
        "n_contracts": 0,
    }
    if df.empty:
        return out

    by_strike = (
        df.pivot_table(index="strike", columns="type", values="gex", aggfunc="sum", fill_value=0.0)
        .reindex(columns=["call", "put"], fill_value=0.0)
        .sort_index()
    )
    by_strike["net"] = by_strike["call"] + by_strike["put"]

    # put_gex em módulo: Net GEX = Call GEX - Put GEX (equivale a somar o GEX com sinal)
    out["call_gex"] = float(by_strike["call"].sum())
    out["put_gex"] = float(-by_strike["put"].sum())
    out["net_gex"] = out["call_gex"] - out["put_gex"]
    out["gex_total"] = out["net_gex"]
    out["by_strike"] = by_strike
    out["n_contracts"] = int(len(df))
    if (by_strike["call"] > 0).any():
        out["call_wall"] = float(by_strike["call"].idxmax())
        out["call_wall_gex"] = float(by_strike["call"].max())
    if (by_strike["put"] < 0).any():
        out["put_wall"] = float(by_strike["put"].idxmin())
        out["put_wall_gex"] = float(by_strike["put"].min())
    out["zero_gamma"] = zero_gamma_level(df, spot, r, q)
    return out


def gex_regime(total: float) -> str:
    if not np.isfinite(total) or total == 0:
        return "SEM DADOS"
    return "GEX POSITIVO (estabiliza)" if total > 0 else "GEX NEGATIVO (amplifica)"


# ---------------------------------------------------------------------------
# Coleta (yfinance)
# ---------------------------------------------------------------------------
def _is_index(symbol: str) -> bool:
    return symbol.startswith("^")


def get_dividend_yield(tk, symbol: str) -> float:
    """Dividend yield como fração (0.012 = 1.2%). Índices => 0.

    `trailingAnnualDividendYield` já vem em fração; `dividendYield` mudou para
    percentual em versões recentes do yfinance, então é normalizado.
    """
    if _is_index(symbol):
        return 0.0
    try:
        info = tk.info or {}
        q = info.get("trailingAnnualDividendYield")
        if q is None:
            raw = info.get("dividendYield")
            q = None if raw is None else (raw / 100.0 if raw > 0.2 else raw)
        if q is None or not np.isfinite(q):
            return 0.0
        return float(np.clip(q, 0.0, 0.10))
    except Exception as exc:  # best-effort
        log.warning("dividend yield indisponível para %s: %s", symbol, exc)
        return 0.0


def get_spot(tk) -> float:
    try:
        p = tk.fast_info["last_price"]
        if p is not None and np.isfinite(p) and p > 0:
            return float(p)
    except Exception:
        pass
    hist = tk.history(period="5d", interval="1d")
    closes = hist["Close"].dropna() if not hist.empty else pd.Series(dtype=float)
    if closes.empty:
        raise ValueError("sem preço spot")
    return float(closes.iloc[-1])


def select_expirations(options: Sequence[str], now: pd.Timestamp, n: int) -> list:
    """Os `n` primeiros vencimentos cujo fechamento (16:00 ET) ainda não passou."""
    alive = [e for e in options if _expiry_close(e) > now]
    return alive[: max(1, n)]


def _expiry_close(exp: str) -> pd.Timestamp:
    return pd.Timestamp(f"{exp} {MARKET_CLOSE_HHMM}", tz=NY_TZ)


def fetch_raw_chain(tk, expirations: Sequence[str], now: pd.Timestamp) -> pd.DataFrame:
    frames = []
    for exp in expirations:
        try:
            chain = tk.option_chain(exp)
        except Exception as exc:
            log.warning("falha ao buscar cadeia %s: %s", exp, exc)
            continue
        t_days = max((_expiry_close(exp) - now).total_seconds() / 86400.0, MIN_T_DAYS)
        for opt_type, side in (("call", chain.calls), ("put", chain.puts)):
            if side is None or side.empty:
                continue
            f = pd.DataFrame({
                "expiration": exp,
                "type": opt_type,
                "strike": pd.to_numeric(side["strike"], errors="coerce"),
                "iv": pd.to_numeric(side.get("impliedVolatility"), errors="coerce"),
                "volume": pd.to_numeric(side.get("volume"), errors="coerce").fillna(0.0),
                "open_interest": pd.to_numeric(side.get("openInterest"), errors="coerce").fillna(0.0),
                "T": t_days / 365.0,
            })
            frames.append(f.dropna(subset=["strike", "iv"]))
    if not frames:
        return pd.DataFrame(columns=RAW_COLUMNS)
    return pd.concat(frames, ignore_index=True)


def _empty_result(symbol: str, error: Optional[str] = None, spot: float = float("nan")) -> Dict[str, Any]:
    res = summarize_gex(pd.DataFrame(), spot)
    res.update({"ticker": symbol, "spot": spot, "expirations": [], "q": 0.0, "error": error})
    return res


def calculate_asset_gex(
    symbol: str,
    r: float = DEFAULT_RATE,
    q: Optional[float] = None,
    max_expirations: int = 1,
    weight_mode: str = WEIGHT_VOL_OI,
    window_pct: float = DEFAULT_WINDOW_PCT,
    now: Optional[pd.Timestamp] = None,
) -> Dict[str, Any]:
    """Pipeline completo para um ativo. Retorna um dict simples (seguro p/ pickle/cache)."""
    import yfinance as yf  # import tardio: o módulo puro funciona sem yfinance

    now = now or pd.Timestamp.now(tz=NY_TZ)
    try:
        tk = yf.Ticker(symbol)
        spot = get_spot(tk)
    except Exception as exc:
        return _empty_result(symbol, f"spot indisponível: {exc}")

    try:
        options = tk.options
        if not options:
            return _empty_result(symbol, "sem cadeia de opções", spot)
        exps = select_expirations(options, now, max_expirations)
        if not exps:
            return _empty_result(symbol, "sem vencimentos ativos", spot)

        q_eff = get_dividend_yield(tk, symbol) if q is None else q
        raw = fetch_raw_chain(tk, exps, now)
        df = compute_gex_frame(raw, spot, r, q_eff, weight_mode, window_pct)
        res = summarize_gex(df, spot, r, q_eff)
        res.update({"ticker": symbol, "spot": spot, "expirations": exps, "q": q_eff, "error": None})
        if df.empty:
            res["error"] = "sem contratos com peso/IV válidos (mercado fechado ou sem volume)"
        return res
    except Exception as exc:
        log.exception("erro calculando GEX de %s", symbol)
        return _empty_result(symbol, str(exc), spot)


def calculate_many(
    symbols: Sequence[str],
    max_workers: int = 4,
    **kwargs: Any,
) -> Dict[str, Dict[str, Any]]:
    """Calcula vários ativos em paralelo, preservando a ordem de `symbols`."""
    if not symbols:
        return {}
    with ThreadPoolExecutor(max_workers=min(max_workers, len(symbols))) as pool:
        results = list(pool.map(lambda s: calculate_asset_gex(s, **kwargs), symbols))
    return dict(zip(symbols, results))
