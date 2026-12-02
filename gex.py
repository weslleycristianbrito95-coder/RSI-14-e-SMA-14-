"""
gex.py — GEX / DEX a partir da cadeia pública de opções (yfinance).

Cálculo do GEX usando:
  T      = max(dte/365, 0.001)                  (dte em dias inteiros)
  d1     = [ln(S/K) + (r + σ²/2)T] / (σ√T)
  gamma  = φ(d1) / (S σ √T)
  GEX    = sinal × gamma × oi × volume × 100 × 0.01   (calls +, puts −)
  DEX    = delta × oi × volume × 100            (alinhado à planilha quando vol e oi > 0)

Filtros: OI >= min_oi, peso > 0, IV > 5%, strikes dentro de ±window_pct do spot, dte <= 120.
IV < 5% (comum fora do pregão) é recalculada pelo último preço negociado.
Walls: maior GEX de calls / menor (mais negativo) GEX de puts.
Gamma flip: primeiro cruzamento de sinal do GEX líquido por strike.
Zero gamma: spot hipotético (grade 0.94–1.06) em que o GEX total cruza zero.

Aviso: calls + / puts − e uso de volume/OI são PROXIES; não medem o posicionamento
real dos dealers. Dados do Yahoo têm atraso. Fora do pregão o volume é zero e o
modo Volume × OI fica sem contratos (use "Open Interest" nesse caso).
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

log = logging.getLogger(__name__)

NY_TZ = "America/New_York"
MARKET_CLOSE_HHMM = "16:00"
CONTRACT_MULTIPLIER = 100
GEX_SCALE_FACTOR = 0.01
DEFAULT_RATE = 0.05              # risk_free do engine
DEFAULT_WINDOW_PCT = 0.10        # strike_range do engine
DEFAULT_MIN_OI = 50              # min_oi do engine
IV_MIN, IV_MAX_FIX = 0.05, 2.0   # IV mínima / IV máxima aceita ao recalcular
MAX_DTE = 120                    # acima disso o engine descarta ("OTHER")
ZERO_GAMMA_GRID = np.linspace(0.94, 1.06, 49)

WEIGHT_VOLUME = "volume"
WEIGHT_OI = "open_interest"
WEIGHT_VOL_OI = "vol_oi"         # Volume x Open Interest (padrão)

RAW_COLUMNS = ["expiration", "type", "strike", "iv", "volume", "open_interest", "last_price", "dte"]
OUT_COLUMNS = RAW_COLUMNS + ["weight", "T", "sign", "gamma", "gex", "dex"]


# ---------------------------------------------------------------------------
# Black-Scholes
# ---------------------------------------------------------------------------
def _bs_px(S, K, T, r, sig, call):
    sq = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sig**2) * T) / (sig * sq)
    d2 = d1 - sq * sig
    return np.where(
        call,
        S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2),
        K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1),
    )


def _iv_from_price(S, K, T, r, px, call):
    """IV implícita pelo último preço (bisseção vetorizada). NaN se o preço for incoerente."""
    K, T, px, call = (np.asarray(x) for x in np.broadcast_arrays(K, T, px, call))
    lo, hi = np.full(K.shape, 0.01), np.full(K.shape, 3.0)
    for _ in range(40):
        mid = (lo + hi) / 2
        up = _bs_px(S, K, T, r, mid, call) < px
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    ok = (px > _bs_px(S, K, T, r, np.full(K.shape, 0.01), call) + 1e-6) & (
        px < _bs_px(S, K, T, r, np.full(K.shape, 3.0), call)
    )
    return np.where(ok, (lo + hi) / 2, np.nan)


def _greeks(df: pd.DataFrame, S, r: float) -> Dict[str, np.ndarray]:
    """Calcula gamma, GEX e DEX por contrato."""
    T = df["T"].to_numpy(float)
    sig = df["iv"].to_numpy(float)
    K = df["strike"].to_numpy(float)
    oi = df["open_interest"].to_numpy(float)
    vol = df["volume"].to_numpy(float)
    w = df["weight"].to_numpy(float)
    call = (df["type"] == "call").to_numpy()
    sgn = np.where(call, 1.0, -1.0)

    sq = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sig**2) * T) / (sig * sq)
    gamma = norm.pdf(d1) / (S * sig * sq)
    delta = np.where(call, norm.cdf(d1), norm.cdf(d1) - 1.0)

    # GEX: ajuste aqui caso você confirme a fórmula exata das colunas call/put da planilha
    gex = sgn * gamma * oi * vol * CONTRACT_MULTIPLIER * GEX_SCALE_FACTOR

    # DEX da planilha: OI * Volume * Delta * 100 (fallback para weight * Delta * 100 se weight != oi*vol)
    dex = delta * w * CONTRACT_MULTIPLIER

    return {
        "gamma": gamma,
        "delta": delta,
        "gex": gex,
        "dex": dex,
    }


# ---------------------------------------------------------------------------
# Cálculo puro (sem rede)
# ---------------------------------------------------------------------------
def compute_gex_frame(
    raw: pd.DataFrame,
    spot: float,
    r: float = DEFAULT_RATE,
    weight_mode: str = WEIGHT_VOL_OI,
    window_pct: float = DEFAULT_WINDOW_PCT,
    min_oi: int = DEFAULT_MIN_OI,
) -> pd.DataFrame:
    """Filtra a cadeia e calcula gamma, GEX e DEX por contrato. `raw` precisa das colunas RAW_COLUMNS."""
    empty = pd.DataFrame(columns=OUT_COLUMNS)
    if raw is None or raw.empty or not np.isfinite(spot) or spot <= 0:
        return empty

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

    df = df[((df["strike"] / spot - 1.0).abs() <= window_pct)].reset_index(drop=True)
    if df.empty:
        return empty

    df["T"] = np.maximum(df["dte"].astype(float) / 365.0, 0.001)
    is_call = (df["type"] == "call").to_numpy()
    iv = df["iv"].to_numpy(float)
    lp = df["last_price"].to_numpy(float)

    # IV zerada/ínfima: recalcula pelo último preço negociado
    miss = iv < IV_MIN
    if miss.any():
        est = _iv_from_price(spot, df["strike"].to_numpy(float), df["T"].to_numpy(float), r, lp, is_call)
        use = miss & np.isfinite(est) & (est >= IV_MIN) & (est <= IV_MAX_FIX) & (lp > 0)
        iv = np.where(use, est, np.where(miss, 0.0, iv))
    df["iv"] = iv

    df = df[(df["open_interest"] >= min_oi) & (df["weight"] > 0) & (df["iv"] > IV_MIN)].reset_index(drop=True)
    if df.empty:
        return empty

    df["sign"] = np.where(df["type"] == "call", 1.0, -1.0)
    g = _greeks(df, spot, r)
    df["gamma"], df["gex"], df["dex"] = g["gamma"], g["gex"], g["dex"]
    return df


def zero_gamma_level(df: pd.DataFrame, spot: float, r: float = DEFAULT_RATE) -> float:
    """Spot em que o GEX total, recalculado para spots hipotéticos, cruza zero (cruzamento mais próximo do spot)."""
    if df.empty:
        return float("nan")
    fs = ZERO_GAMMA_GRID
    tot = np.array([_greeks(df, spot * f, r)["gex"].sum() for f in fs])
    cand = [i for i in range(1, len(fs)) if tot[i - 1] * tot[i] < 0]
    if not cand:
        return float("nan")
    i = min(cand, key=lambda j: abs(fs[j] - 1))
    f = fs[i - 1] + (fs[i] - fs[i - 1]) * (-tot[i - 1] / (tot[i] - tot[i - 1]))
    return float(round(spot * f, 2))


def summarize_gex(df: pd.DataFrame, spot: float, r: float = DEFAULT_RATE) -> Dict[str, Any]:
    """Agrega por strike e extrai totais, walls, gamma flip e zero gamma."""
    out: Dict[str, Any] = {
        "gex_total": 0.0, "net_gex": 0.0, "call_gex": 0.0, "put_gex": 0.0,
        "net_dex": 0.0, "call_dex": 0.0, "put_dex": 0.0,
        "call_wall": float("nan"), "call_wall_gex": 0.0,
        "put_wall": float("nan"), "put_wall_gex": 0.0,
        "gamma_flip": float("nan"), "zero_gamma": float("nan"),
        "by_strike": pd.DataFrame(columns=["call", "put", "net", "dex"]),
        "n_contracts": 0,
    }
    if df.empty:
        return out

    by = (
        df.pivot_table(index="strike", columns="type", values="gex", aggfunc="sum", fill_value=0.0)
        .reindex(columns=["call", "put"], fill_value=0.0)
        .sort_index()
    )
    by["net"] = by["call"] + by["put"]
    by["dex"] = df.groupby("strike")["dex"].sum().reindex(by.index).fillna(0.0)

    isc = df["type"] == "call"
    out["call_gex"] = float(by["call"].sum())            # positivo
    out["put_gex"] = float(by["put"].sum())              # negativo (puts com sinal −)
    out["net_gex"] = out["call_gex"] + out["put_gex"]
    out["gex_total"] = out["net_gex"]
    out["call_dex"] = float(df["dex"][isc].sum())
    out["put_dex"] = float(df["dex"][~isc].sum())
    out["net_dex"] = float(df["dex"].sum())
    out["by_strike"] = by
    out["n_contracts"] = int(len(df))

    if (by["call"] > 0).any():
        out["call_wall"] = float(by["call"].idxmax())
        out["call_wall_gex"] = float(by["call"].max())
    if (by["put"] < 0).any():
        out["put_wall"] = float(by["put"].idxmin())
        out["put_wall_gex"] = float(by["put"].min())

    k, g = by.index.to_numpy(float), by["net"].to_numpy()
    out["gamma_flip"] = next((float(k[i + 1]) for i in range(len(g) - 1) if g[i] * g[i + 1] < 0), float("nan"))
    out["zero_gamma"] = zero_gamma_level(df, spot, r)
    return out


def gex_regime(total: float) -> str:
    if not np.isfinite(total) or total == 0:
        return "SEM DADOS"
    return "GEX POSITIVO (estabiliza)" if total > 0 else "GEX NEGATIVO (amplifica)"


# ---------------------------------------------------------------------------
# Coleta (yfinance)
# ---------------------------------------------------------------------------
def get_spot(tk, prepost: bool = True) -> float:
    """Busca o preço mais recente evitando ficar preso no fechamento diário anterior."""
    for key in ("last_price", "regularMarketPrice"):
        try:
            p = tk.fast_info.get(key)
            if p is not None and np.isfinite(p) and float(p) > 0:
                return float(p)
        except Exception:
            pass

    for period, interval in (("1d", "1m"), ("5d", "5m"), ("5d", "1d")):
        try:
            hist = tk.history(period=period, interval=interval, prepost=prepost)
            if hist is not None and not hist.empty and "Close" in hist:
                closes = pd.to_numeric(hist["Close"], errors="coerce").dropna()
                if not closes.empty and float(closes.iloc[-1]) > 0:
                    return float(closes.iloc[-1])
        except Exception:
            continue

    raise ValueError("sem preço spot")


def _expiry_close(exp: str) -> pd.Timestamp:
    return pd.Timestamp(f"{exp} {MARKET_CLOSE_HHMM}", tz=NY_TZ)


def select_expirations(options: Sequence[str], now: pd.Timestamp, n: int) -> list:
    """Os `n` primeiros vencimentos cujo fechamento (16:00 ET) ainda não passou."""
    alive = [e for e in options if _expiry_close(e) > now]
    return alive[: max(1, n)]


def fetch_raw_chain(tk, expirations: Sequence[str], now: pd.Timestamp) -> pd.DataFrame:
    today = now.date()
    frames = []
    for exp in expirations:
        dte = (date.fromisoformat(exp) - today).days
        if dte > MAX_DTE:
            continue
        try:
            chain = tk.option_chain(exp)
        except Exception as exc:
            log.warning("falha ao buscar cadeia %s: %s", exp, exc)
            continue
        for opt_type, side in (("call", chain.calls), ("put", chain.puts)):
            if side is None or side.empty:
                continue
            num = lambda c: pd.to_numeric(side.get(c), errors="coerce")
            f = pd.DataFrame({
                "expiration": exp,
                "type": opt_type,
                "strike": num("strike"),
                "iv": num("impliedVolatility").fillna(0.0),
                "volume": num("volume").fillna(0.0),
                "open_interest": num("openInterest").fillna(0.0),
                "last_price": num("lastPrice").fillna(0.0),
                "dte": dte,
            })
            frames.append(f.dropna(subset=["strike"]))
    if not frames:
        return pd.DataFrame(columns=RAW_COLUMNS)
    return pd.concat(frames, ignore_index=True)


def _empty_result(symbol: str, error: Optional[str] = None, spot: float = float("nan")) -> Dict[str, Any]:
    res = summarize_gex(pd.DataFrame(), spot)
    res.update({"ticker": symbol, "spot": spot, "expirations": [], "error": error})
    return res


def calculate_asset_gex(
    symbol: str,
    r: float = DEFAULT_RATE,
    max_expirations: int = 1,
    weight_mode: str = WEIGHT_VOL_OI,
    window_pct: float = DEFAULT_WINDOW_PCT,
    min_oi: int = DEFAULT_MIN_OI,
    now: Optional[pd.Timestamp] = None,
    spot_override: Optional[float] = None,
    prepost: bool = True,
) -> Dict[str, Any]:
    """Pipeline completo para um ativo. Retorna um dict simples (seguro p/ cache)."""
    import yfinance as yf

    now = now or pd.Timestamp.now(tz=NY_TZ)
    tk = yf.Ticker(symbol)

    if spot_override is not None and np.isfinite(spot_override) and spot_override > 0:
        spot = float(spot_override)
    else:
        try:
            spot = get_spot(tk, prepost=prepost)
        except Exception as exc:
            return _empty_result(symbol, f"spot indisponível: {exc}")

    try:
        options = tk.options
        if not options:
            return _empty_result(symbol, "sem cadeia de opções", spot)
        exps = select_expirations(options, now, max_expirations)
        if not exps:
            return _empty_result(symbol, "sem vencimentos ativos", spot)

        raw = fetch_raw_chain(tk, exps, now)
        df = compute_gex_frame(raw, spot, r, weight_mode, window_pct, min_oi)
        res = summarize_gex(df, spot, r)
        res.update({"ticker": symbol, "spot": spot, "expirations": exps, "error": None})
        if df.empty:
            res["error"] = f"sem contratos com OI ≥ {min_oi}, peso > 0 e IV válida (mercado fechado ou sem volume)"
        return res
    except Exception as exc:
        log.exception("erro calculando GEX de %s", symbol)
        return _empty_result(symbol, str(exc), spot)


def calculate_many(symbols: Sequence[str], max_workers: int = 4, **kwargs: Any) -> Dict[str, Dict[str, Any]]:
    """Calcula vários ativos em paralelo, preservando a ordem de `symbols`."""
    if not symbols:
        return {}
    with ThreadPoolExecutor(max_workers=min(max_workers, len(symbols))) as pool:
        results = list(pool.map(lambda s: calculate_asset_gex(s, **kwargs), symbols))
    return dict(zip(symbols, results))
