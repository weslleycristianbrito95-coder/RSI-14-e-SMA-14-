"""
gex.py — Gamma Exposure (GEX) intradiário via cadeia de opções do Yahoo Finance.

Interface principal usada pelo app.py:
    WEIGHT_VOLUME, WEIGHT_OI, DEFAULT_RATE
    gex_regime(gex_total) -> str
    calculate_many(symbols, r, max_expirations, weight_mode, window_pct) -> dict

Também inclui:
    today_ny, tag_of, nq_contract, opex_dates
    _bs_px, _iv_from_price, greeks, enrich, zero_gamma

Observações:
- O GEX principal usa volume ou OI, conforme weight_mode.
- O módulo auxiliar greeks() usa OI x multiplicador contratual.
- Os dois cálculos são independentes e não devem ser somados sem padronização.
- GEX é um proxy de exposição, não revela o posicionamento real dos dealers.
- Dados do Yahoo Finance podem ter atraso ou estar incompletos.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytz
import yfinance as yf

try:
    from scipy.special import ndtr as _ndtr
except Exception:  # scipy é opcional
    _erf = np.frompyfunc(math.erf, 1, 1)

    def _ndtr(x):
        x = np.asarray(x, dtype=float)
        return 0.5 * (1.0 + _erf(x / math.sqrt(2.0)).astype(float))


# ----------------------------------------------------------------------------
# Configurações
# ----------------------------------------------------------------------------
WEIGHT_VOLUME = "volume"
WEIGHT_OI = "oi"
DEFAULT_RATE = 0.045

TZ_NY = pytz.timezone("America/New_York")
SQRT_2PI = math.sqrt(2.0 * math.pi)
YEAR_S = 365.0 * 24.0 * 3600.0
T_FLOOR = 15.0 * 60.0 / YEAR_S
MIN_IV, MAX_IV = 0.02, 3.0
GRID_POINTS = 161
MAX_WORKERS = 6

# Limites usados pelo módulo auxiliar de Greeks.
VANNA_IV_MIN = 0.02
VANNA_IV_MAX = 3.0

# Dividend yield aproximado (a.a.). Ajuste conforme necessário.
DIVIDEND_YIELD: Dict[str, float] = {
    "SPY": 0.013, "^SPX": 0.013, "^GSPC": 0.013,
    "QQQ": 0.006, "^NDX": 0.007,
    "IWM": 0.012, "DIA": 0.017,
    "NVDA": 0.0003, "TSLA": 0.0, "AAPL": 0.005,
    "MSFT": 0.007, "AMZN": 0.0,
}


# ----------------------------------------------------------------------------
# Black-Scholes-Merton — motor principal
# ----------------------------------------------------------------------------
def bsm_gamma(S, K, T, sigma, r, q):
    """Gamma BSM com dividend yield. Aceita arrays com broadcasting."""
    S = np.maximum(np.asarray(S, dtype=float), 1e-12)
    K = np.maximum(np.asarray(K, dtype=float), 1e-12)
    T = np.maximum(np.asarray(T, dtype=float), 1e-12)
    sigma = np.maximum(np.asarray(sigma, dtype=float), 1e-12)

    vol_t = sigma * np.sqrt(T)
    d1 = (
        np.log(S / K)
        + (r - q + 0.5 * sigma ** 2) * T
    ) / vol_t

    return (
        np.exp(-q * T)
        * np.exp(-0.5 * d1 ** 2)
        / (SQRT_2PI * S * vol_t)
    )


def bsm_price(S, K, T, sigma, r, q, is_call):
    """Preço BSM com dividend yield."""
    S = np.maximum(np.asarray(S, dtype=float), 1e-12)
    K = np.maximum(np.asarray(K, dtype=float), 1e-12)
    T = np.maximum(np.asarray(T, dtype=float), 1e-12)
    sigma = np.maximum(np.asarray(sigma, dtype=float), 1e-12)

    vol_t = sigma * np.sqrt(T)
    d1 = (
        np.log(S / K)
        + (r - q + 0.5 * sigma ** 2) * T
    ) / vol_t
    d2 = d1 - vol_t

    disc_q = np.exp(-q * T)
    disc_r = np.exp(-r * T)

    call_price = S * disc_q * _ndtr(d1) - K * disc_r * _ndtr(d2)
    put_price = K * disc_r * _ndtr(-d2) - S * disc_q * _ndtr(-d1)

    return np.where(is_call, call_price, put_price)


def implied_vol(price, S, K, T, r, q, is_call, iters: int = 50) -> np.ndarray:
    """IV por bisseção vetorizada. Retorna NaN fora dos limites do BSM."""
    price = np.asarray(price, dtype=float)
    K = np.asarray(K, dtype=float)
    is_call = np.asarray(is_call, dtype=bool)

    lo = np.full(price.shape, MIN_IV, dtype=float)
    hi = np.full(price.shape, MAX_IV, dtype=float)

    p_lo = bsm_price(S, K, T, lo, r, q, is_call)
    p_hi = bsm_price(S, K, T, hi, r, q, is_call)

    valid = (
        np.isfinite(price)
        & np.isfinite(p_lo)
        & np.isfinite(p_hi)
        & (price >= p_lo)
        & (price <= p_hi)
    )

    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        model_price = bsm_price(S, K, T, mid, r, q, is_call)
        too_high = model_price > price
        hi = np.where(too_high, mid, hi)
        lo = np.where(too_high, lo, mid)

    return np.where(valid, 0.5 * (lo + hi), np.nan)


# ----------------------------------------------------------------------------
# Tempo, spot e regime
# ----------------------------------------------------------------------------
def years_to_close(expiry: str, now_ny: pd.Timestamp) -> float:
    """Anos até 16:00 ET do vencimento, com piso de 15 minutos."""
    exp_close = pd.Timestamp(expiry).tz_localize(TZ_NY) + pd.Timedelta(hours=16)
    return max((exp_close - now_ny).total_seconds() / YEAR_S, T_FLOOR)


def gex_regime(gex_total: float) -> str:
    if gex_total is None or not np.isfinite(gex_total) or abs(gex_total) < 1e5:
        return "NEUTRO"
    return (
        "GAMMA POSITIVO (estabiliza)"
        if gex_total > 0
        else "GAMMA NEGATIVO (amplifica)"
    )


def _get_spot(tk: yf.Ticker) -> float:
    try:
        value = float(tk.fast_info["last_price"])
        if np.isfinite(value) and value > 0:
            return value
    except Exception:
        pass

    try:
        hist = tk.history(period="1d", interval="1m")
        hist = hist.dropna(subset=["Close"])
        if not hist.empty:
            value = float(hist["Close"].iloc[-1])
            if np.isfinite(value) and value > 0:
                return value
    except Exception:
        pass

    return float("nan")


# ----------------------------------------------------------------------------
# Limpeza da cadeia
# ----------------------------------------------------------------------------
_NUM_COLS = (
    "strike", "bid", "ask", "lastPrice", "volume",
    "openInterest", "impliedVolatility",
)


def prepare_expiry(
    calls: Optional[pd.DataFrame],
    puts: Optional[pd.DataFrame],
    spot: float,
    T: float,
    r: float,
    q: float,
    window_pct: float,
) -> pd.DataFrame:
    """Limpa calls e puts de um vencimento."""
    frames = []

    for is_call, source in ((True, calls), (False, puts)):
        if source is None or source.empty:
            continue

        d = source.copy()

        for col in _NUM_COLS:
            if col not in d.columns:
                d[col] = np.nan
            d[col] = pd.to_numeric(d[col], errors="coerce")

        d["volume"] = d["volume"].fillna(0.0)
        d["openInterest"] = d["openInterest"].fillna(0.0)

        d = d[
            d["strike"].notna()
            & (d["strike"] > 0)
        ]
        d = d[
            (d["strike"] / spot).between(
                1.0 - window_pct,
                1.0 + window_pct
            )
        ]

        # Descarta contratos sem qualquer cotação.
        d = d[
            (d["bid"].fillna(0.0) > 0)
            | (d["ask"].fillna(0.0) > 0)
        ]

        if d.empty:
            continue

        # MID somente quando bid/ask formam um mercado de duas pontas válido.
        two_sided = (
            (d["bid"] > 0)
            & (d["ask"] >= d["bid"])
        )
        mid = ((d["bid"] + d["ask"]) / 2.0).where(two_sided)

        iv_mid = implied_vol(
            mid.to_numpy(dtype=float),
            spot,
            d["strike"].to_numpy(dtype=float),
            T,
            r,
            q,
            np.full(len(d), is_call, dtype=bool),
        )

        iv_yahoo = d["impliedVolatility"].where(
            d["impliedVolatility"].between(MIN_IV, MAX_IV)
        )

        iv = pd.Series(iv_mid, index=d.index).fillna(iv_yahoo)

        out = pd.DataFrame({
            "strike": d["strike"].astype(float),
            "is_call": is_call,
            "iv": iv,
            "volume": d["volume"].astype(float),
            "oi": d["openInterest"].astype(float),
        }).dropna(subset=["iv"])

        out = out[
            np.isfinite(out["iv"])
            & (out["iv"] >= MIN_IV)
            & (out["iv"] <= MAX_IV)
        ]

        if not out.empty:
            frames.append(out)

    if not frames:
        return pd.DataFrame(
            columns=["strike", "is_call", "iv", "volume", "oi"]
        )

    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------------
# Agregação do GEX principal
# ----------------------------------------------------------------------------
def zero_gamma_from_profile(
    grid: np.ndarray,
    prof: np.ndarray,
    spot: float
) -> float:
    """Cruzamento de sinal mais próximo do spot, com interpolação linear."""
    grid = np.asarray(grid, dtype=float)
    prof = np.asarray(prof, dtype=float)

    valid = np.isfinite(grid) & np.isfinite(prof)
    grid = grid[valid]
    prof = prof[valid]

    if len(grid) < 2:
        return float("nan")

    crossings = np.where(
        (
            (prof[:-1] < 0) & (prof[1:] > 0)
        ) | (
            (prof[:-1] > 0) & (prof[1:] < 0)
        )
    )[0]

    if len(crossings) == 0:
        return float("nan")

    i = crossings[np.argmin(np.abs(grid[crossings] - spot))]
    denominator = prof[i + 1] - prof[i]

    if abs(denominator) < 1e-15:
        return float("nan")

    return float(
        grid[i]
        - prof[i] * (grid[i + 1] - grid[i]) / denominator
    )


def aggregate(
    contracts: pd.DataFrame,
    spot: float,
    r: float,
    q: float,
    window_pct: float
) -> dict:
    """Agrega GEX por strike, vencimento e perfil hipotético de spot."""
    K = contracts["strike"].to_numpy(dtype=float)
    iv = contracts["iv"].to_numpy(dtype=float)
    T = contracts["T"].to_numpy(dtype=float)

    sign = np.where(
        contracts["is_call"].to_numpy(dtype=bool),
        1.0,
        -1.0
    )
    weighted_contracts = (
        sign * contracts["w"].to_numpy(dtype=float) * 100.0
    )

    gex_values = (
        bsm_gamma(spot, K, T, iv, r, q)
        * weighted_contracts
        * spot ** 2
        * 0.01
    )

    tab = contracts.assign(gex=gex_values)

    by_strike = (
        tab.assign(
            side=np.where(tab["is_call"], "call", "put")
        )
        .pivot_table(
            index="strike",
            columns="side",
            values="gex",
            aggfunc="sum",
            fill_value=0.0
        )
        .reindex(columns=["call", "put"], fill_value=0.0)
        .sort_index()
    )

    by_expiry = tab.groupby("exp")["gex"].sum().to_dict()

    calls_up = by_strike.loc[
        by_strike.index >= spot, "call"
    ]
    puts_down = by_strike.loc[
        by_strike.index <= spot, "put"
    ]

    call_wall = (
        float(calls_up.idxmax())
        if not calls_up.empty and calls_up.max() > 0
        else float("nan")
    )

    put_wall = (
        float(puts_down.idxmin())
        if not puts_down.empty and puts_down.min() < 0
        else float("nan")
    )

    # Varredura de spot: recalcula o gamma de todos os contratos.
    width = max(float(window_pct), 0.02)
    grid = np.linspace(
        spot * (1.0 - width),
        spot * (1.0 + width),
        GRID_POINTS
    )

    hypothetical_spots = grid[:, None]

    profile = (
        bsm_gamma(
            hypothetical_spots,
            K[None, :],
            T[None, :],
            iv[None, :],
            r,
            q
        )
        * weighted_contracts[None, :]
        * hypothetical_spots ** 2
        * 0.01
    ).sum(axis=1)

    zero_gamma_level = zero_gamma_from_profile(
        grid, profile, spot
    )

    return {
        "by_strike": by_strike,
        "by_expiry": {
            key: float(value)
            for key, value in by_expiry.items()
        },
        "call_wall": call_wall,
        "put_wall": put_wall,
        "zero_gamma": zero_gamma_level,
        "gex_total": float(np.sum(gex_values)),
        "profile": pd.DataFrame({
            "spot": grid,
            "gex": profile
        }),
    }


# ----------------------------------------------------------------------------
# Download e cálculo por símbolo
# ----------------------------------------------------------------------------
def _empty(symbol: str, error: str = "") -> dict:
    return {
        "symbol": symbol,
        "spot": float("nan"),
        "call_wall": float("nan"),
        "put_wall": float("nan"),
        "zero_gamma": float("nan"),
        "gex_total": 0.0,
        "by_strike": pd.DataFrame(columns=["call", "put"]),
        "expirations": [],
        "n_contracts": 0,
        "error": error,
        "by_expiry": {},
        "profile": pd.DataFrame(columns=["spot", "gex"]),
        "weight_used": "",
        "dte_days": float("nan"),
    }


def _open_expirations(
    options: Tuple[str, ...],
    now_ny: pd.Timestamp
) -> List[str]:
    valid = []

    for expiry in options:
        close = (
            pd.Timestamp(expiry).tz_localize(TZ_NY)
            + pd.Timedelta(hours=16)
        )
        if close > now_ny:
            valid.append(expiry)

    return valid


def _fetch_chain(tk: yf.Ticker, expiry: str):
    chain = tk.option_chain(expiry)
    return expiry, chain.calls, chain.puts


def calculate_one(
    symbol: str,
    r: float = DEFAULT_RATE,
    max_expirations: int = 1,
    weight_mode: str = WEIGHT_VOLUME,
    window_pct: float = 0.10,
    pool: Optional[ThreadPoolExecutor] = None,
) -> dict:
    result = _empty(symbol)

    try:
        ticker = yf.Ticker(symbol)
        now_ny = pd.Timestamp.now(tz=TZ_NY)

        expirations = _open_expirations(
            tuple(ticker.options or ()),
            now_ny
        )[:max(1, int(max_expirations))]

        if not expirations:
            result["error"] = "sem vencimentos disponíveis"
            return result

        spot = _get_spot(ticker)

        if not np.isfinite(spot) or spot <= 0:
            result["error"] = "spot indisponível"
            return result

        own_pool = pool is None
        executor = pool or ThreadPoolExecutor(
            max_workers=min(MAX_WORKERS, len(expirations))
        )

        try:
            chains = list(
                executor.map(
                    lambda expiry: _fetch_chain(ticker, expiry),
                    expirations
                )
            )
        finally:
            if own_pool:
                executor.shutdown(wait=True)

        q = DIVIDEND_YIELD.get(symbol, 0.0)
        pieces = []

        for expiry, calls, puts in chains:
            T = years_to_close(expiry, now_ny)

            cleaned = prepare_expiry(
                calls, puts, spot, T, r, q, window_pct
            )

            if cleaned.empty:
                continue

            cleaned["T"] = T
            cleaned["exp"] = expiry
            pieces.append(cleaned)

        if not pieces:
            result.update(
                spot=spot,
                error="cadeia vazia após filtros (sem cotação/IV válida)"
            )
            return result

        contracts = pd.concat(pieces, ignore_index=True)

        notes = []

        selected_weight = (
            WEIGHT_OI
            if weight_mode == WEIGHT_OI
            else WEIGHT_VOLUME
        )

        if (
            selected_weight == WEIGHT_VOLUME
            and contracts["volume"].sum() <= 0
        ):
            selected_weight = WEIGHT_OI
            notes.append(
                "volume zerado; usando Open Interest"
            )

        contracts["w"] = (
            contracts["volume"]
            if selected_weight == WEIGHT_VOLUME
            else contracts["oi"]
        )

        contracts = contracts[
            np.isfinite(contracts["w"])
            & (contracts["w"] > 0)
        ].copy()

        if contracts.empty:
            result.update(
                spot=spot,
                expirations=expirations,
                error="sem volume/OI nos strikes da janela"
            )
            return result

        aggregated = aggregate(
            contracts,
            spot,
            r,
            q,
            window_pct
        )

        used_expirations = sorted(
            contracts["exp"].unique()
        )

        first_expiry_close = (
            pd.Timestamp(used_expirations[0]).tz_localize(TZ_NY)
            + pd.Timedelta(hours=16)
        )

        dte_days = max(
            (first_expiry_close - now_ny).total_seconds() / 86400.0,
            0.0
        )

        if dte_days > 1.5:
            notes.append(
                f"vencimento mais próximo é {used_expirations[0]} (não é 0DTE)"
            )

        result.update(aggregated)
        result.update(
            spot=spot,
            expirations=used_expirations,
            n_contracts=int(len(contracts)),
            weight_used=selected_weight,
            dte_days=float(dte_days),
            error=" / ".join(notes),
        )

        return result

    except Exception as exc:
        result["error"] = (
            f"{type(exc).__name__}: {exc}"
        )[:160]
        return result


def calculate_many(
    symbols: List[str],
    r: float = DEFAULT_RATE,
    max_expirations: int = 1,
    weight_mode: str = WEIGHT_VOLUME,
    window_pct: float = 0.10,
) -> Dict[str, dict]:
    """Calcula vários símbolos em paralelo e preserva a ordem de entrada."""
    symbols = list(dict.fromkeys(symbols))

    if not symbols:
        return {}

    with (
        ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(symbols))) as outer,
        ThreadPoolExecutor(max_workers=MAX_WORKERS) as inner
    ):
        futures = {
            symbol: outer.submit(
                calculate_one,
                symbol,
                r,
                max_expirations,
                weight_mode,
                window_pct,
                inner
            )
            for symbol in symbols
        }

        return {
            symbol: futures[symbol].result()
            for symbol in symbols
        }


# ----------------------------------------------------------------------------
# Datas e classificação de vencimentos
# ----------------------------------------------------------------------------
def today_ny() -> date:
    return pd.Timestamp.now(tz=TZ_NY).date()


def tag_of(dte: int) -> str:
    if dte < 0:
        return "EXPIRED"
    if dte <= 2:
        return "0DTE"
    if dte <= 7:
        return "WEEKLY"
    if dte <= 120:
        return "MONTHLY"
    return "OTHER"


def nq_contract(today: date) -> Tuple[str, date]:
    """Contrato trimestral vigente do NQ (3ª sexta de mar/jun/set/dez)."""
    for year_offset in (0, 1):
        for month in (3, 6, 9, 12):
            first_day = date(today.year + year_offset, month, 1)
            third_friday = (
                first_day
                + timedelta(days=(4 - first_day.weekday()) % 7)
                + timedelta(weeks=2)
            )

            if third_friday > today:
                month_code = "HMUZ"[month // 3 - 1]
                contract = (
                    f"NQ{month_code}{str(third_friday.year)[-2:]}"
                )
                return contract, third_friday

    return "NQ?", today


def opex_dates(today: date) -> Tuple[date, date]:
    """Retorna sexta da semana e 3ª sexta do mês (ou mês seguinte)."""
    week_friday = today + timedelta(
        days=(4 - today.weekday()) % 7
    )

    def third_friday(year: int, month: int) -> date:
        first_day = date(year, month, 1)
        return first_day + timedelta(
            days=(4 - first_day.weekday()) % 7 + 14
        )

    year, month = today.year, today.month
    monthly_expiry = third_friday(year, month)

    if monthly_expiry < today:
        if month == 12:
            year, month = year + 1, 1
        else:
            month += 1
        monthly_expiry = third_friday(year, month)

    return week_friday, max(monthly_expiry, week_friday)


# ----------------------------------------------------------------------------
# Black-Scholes auxiliar para Greeks
# ----------------------------------------------------------------------------
def _bs_px(S, K, T, r, sig, call, q=0.0):
    """Preço BSM auxiliar com dividend yield."""
    S = np.asarray(S, dtype=float)
    K = np.asarray(K, dtype=float)
    T = np.maximum(np.asarray(T, dtype=float), 1e-12)
    sig = np.maximum(np.asarray(sig, dtype=float), 1e-8)
    call = np.asarray(call, dtype=bool)

    sq = np.sqrt(T)
    denom = np.maximum(sig * sq, 1e-12)

    d1 = (
        np.log(np.maximum(S, 1e-12) / np.maximum(K, 1e-12))
        + (r - q + 0.5 * sig ** 2) * T
    ) / denom

    d2 = d1 - sig * sq

    return np.where(
        call,
        S * np.exp(-q * T) * _ndtr(d1)
        - K * np.exp(-r * T) * _ndtr(d2),
        K * np.exp(-r * T) * _ndtr(-d2)
        - S * np.exp(-q * T) * _ndtr(-d1),
    )


def _iv_from_price(
    S, K, T, r, px, call, q=0.0
) -> np.ndarray:
    """IV por bisseção a partir do preço negociado."""
    K = np.asarray(K, dtype=float)
    px = np.asarray(px, dtype=float)
    call = np.asarray(call, dtype=bool)

    n = len(K)

    if n == 0:
        return np.empty(0, dtype=float)

    lo = np.full(n, MIN_IV, dtype=float)
    hi = np.full(n, MAX_IV, dtype=float)

    px_lo = _bs_px(S, K, T, r, lo, call, q)
    px_hi = _bs_px(S, K, T, r, hi, call, q)

    valid = (
        np.isfinite(px)
        & np.isfinite(px_lo)
        & np.isfinite(px_hi)
        & (px >= px_lo)
        & (px <= px_hi)
    )

    for _ in range(50):
        mid = (lo + hi) / 2.0
        model_px = _bs_px(S, K, T, r, mid, call, q)
        too_low = model_px < px
        lo = np.where(too_low, mid, lo)
        hi = np.where(too_low, hi, mid)

    return np.where(valid, (lo + hi) / 2.0, np.nan)


# ----------------------------------------------------------------------------
# Greeks auxiliares: GEX / DEX / Vanna / Charm
# ----------------------------------------------------------------------------
def greeks(
    df: pd.DataFrame,
    S,
    r: float,
    q: float = 0.0
) -> Dict[str, np.ndarray]:
    """
    Greeks por contrato usando OI x multiplicador.

    GEX: exposição em US$ milhões para movimento de 1%.
    DEX: exposição delta em US$ milhões.
    VEX: sensibilidade aproximada à volatilidade.
    Charm: variação temporal do delta por dia.

    Este motor auxiliar não substitui o GEX principal baseado em volume/OI.
    """
    if df.empty:
        empty = np.empty(0, dtype=float)
        return {
            "gex": empty,
            "dex": empty,
            "vex": empty,
            "charm": empty,
        }

    S = np.asarray(S, dtype=float)

    T = np.maximum(
        df["dte"].to_numpy(dtype=float) / 365.0,
        1e-6
    )

    sig = np.clip(
        df["iv"].to_numpy(dtype=float),
        MIN_IV,
        MAX_IV
    )

    K = np.maximum(
        df["K"].to_numpy(dtype=float),
        1e-12
    )

    oi = np.maximum(
        df["oi"].to_numpy(dtype=float),
        0.0
    )

    mult = np.maximum(
        df["mult"].to_numpy(dtype=float),
        0.0
    )

    sq = np.sqrt(T)
    denom = np.maximum(sig * sq, 1e-12)

    d1 = (
        np.log(np.maximum(S, 1e-12) / K)
        + (r - q + 0.5 * sig ** 2) * T
    ) / denom

    d2 = d1 - denom
    pdf = np.exp(-0.5 * d1 ** 2) / SQRT_2PI

    call = df["type"].to_numpy() == "call"
    sign = np.where(call, 1.0, -1.0)

    # OI x multiplicador, convertido para milhões.
    contract_scale = oi * mult / 1e6
    discount_q = np.exp(-q * T)

    delta = np.where(
        call,
        discount_q * _ndtr(d1),
        discount_q * (_ndtr(d1) - 1.0)
    )

    gamma = discount_q * pdf / (S * denom)

    gex = sign * gamma * S ** 2 * contract_scale * 0.01
    dex = delta * S * contract_scale

    valid_vanna = (
        np.isfinite(sig)
        & (sig >= VANNA_IV_MIN)
        & (sig <= VANNA_IV_MAX)
    )

    # d(Delta)/d(sigma), com ajuste de dividend yield.
    vanna = -discount_q * pdf * d2 / sig
    vex = np.where(
        valid_vanna,
        sign * vanna * S * contract_scale * 0.01,
        0.0
    )

    # Derivada temporal do delta, convertida de ano para dia.
    charm_base = (
        -discount_q
        * pdf
        * (
            2.0 * (r - q) * T - d2 * denom
        )
        / (2.0 * T * denom)
        / 365.0
    )

    charm = sign * charm_base * S * contract_scale

    return {
        "gex": np.nan_to_num(gex, nan=0.0, posinf=0.0, neginf=0.0),
        "dex": np.nan_to_num(dex, nan=0.0, posinf=0.0, neginf=0.0),
        "vex": np.nan_to_num(vex, nan=0.0, posinf=0.0, neginf=0.0),
        "charm": np.nan_to_num(charm, nan=0.0, posinf=0.0, neginf=0.0),
    }


def enrich(
    df: pd.DataFrame,
    r: float,
    q: float = 0.0
) -> pd.DataFrame:
    """Adiciona Greeks e strike arredondado ao DataFrame."""
    out = df.copy()

    if out.empty:
        for column in ("gex", "dex", "vex", "charm", "strike"):
            out[column] = pd.Series(dtype=float)
        return out

    greek_values = greeks(
        out,
        out["S"].to_numpy(dtype=float),
        r,
        q
    )

    for column, values in greek_values.items():
        out[column] = values

    out["strike"] = (
        np.round(out["K"] * out["factor"] / 10.0) * 10
    ).astype(int)

    return out


def zero_gamma(
    df: pd.DataFrame,
    nq: float,
    r: float,
    q: float = 0.0
) -> Optional[float]:
    """
    Calcula o nível de NQ em que o GEX auxiliar cruza zero.

    Recalcula o GEX em cenários de spot entre -6% e +6%,
    escolhendo o cruzamento mais próximo do spot atual.
    """
    if df.empty or not np.isfinite(nq) or nq <= 0:
        return None

    spot_values = df["S"].to_numpy(dtype=float)

    if (
        not np.all(np.isfinite(spot_values))
        or np.any(spot_values <= 0)
    ):
        return None

    factors = np.linspace(0.94, 1.06, 121)

    totals = np.array([
        np.nansum(
            greeks(
                df,
                spot_values * factor,
                r,
                q
            )["gex"]
        )
        for factor in factors
    ])

    if not np.all(np.isfinite(totals)):
        return None

    crossings = [
        i for i in range(1, len(factors))
        if (
            (totals[i - 1] < 0 < totals[i])
            or (totals[i - 1] > 0 > totals[i])
        )
    ]

    if not crossings:
        return None

    # Cruzamento mais próximo do fator spot = 1.
    index = min(
        crossings,
        key=lambda i: abs(
            (factors[i - 1] + factors[i]) / 2.0 - 1.0
        )
    )

    denominator = totals[index] - totals[index - 1]

    if abs(denominator) < 1e-15:
        return None

    crossing_factor = (
        factors[index - 1]
        + (factors[index] - factors[index - 1])
        * (-totals[index - 1] / denominator)
    )

    return float(round(nq * crossing_factor, 0))
