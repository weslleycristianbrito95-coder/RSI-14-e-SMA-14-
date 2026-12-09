"""
gex.py — motor de GEX no estilo "Gamma Structure" (QQQ + NDX convertidos para pontos de NQ).

Replica a lógica do dashboard Gamma Structure / gex_engine_v4:
  * Peso = OPEN INTEREST (não volume).
  * QQQ é convertido para NQ pelo fator NQ/QQQ; NDX entra sem fator.
  * Strikes de NQ arredondados para múltiplos de 10.
  * T = max(dte/365, 0.001), dte = dias de calendário até o vencimento (sem dividend yield).
  * IV do Yahoo; se vier zerada/ínfima (< 5%), recalculada pelo último preço negociado.
  * Escada e níveis: primeiros `max_exp` vencimentos (ou só o front month do NQ, se estiver entre eles).
  * GEX semanal = todos os vencimentos até a sexta da semana; mensal = até a 3ª sexta (opex).
  * Zero gamma por varredura de spot (0,94x a 1,06x) recalculando o GEX de todos os contratos.
Unidades: US$ milhões, calls +, puts − (mesmas do engine). É um proxy: não mede o posicionamento
real dos dealers e as opções do Yahoo têm ~15 min de atraso (o OI só muda 1x por dia).
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from typing import Dict, Optional, Tuple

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

TZ_NY = pytz.timezone("America/New_York")
SQRT_2PI = math.sqrt(2.0 * math.pi)

DEFAULT_RATE = 0.05
DEFAULT_MAX_EXP = 6
DEFAULT_STRIKE_RANGE = 0.10
DEFAULT_MIN_OI = 50
VANNA_IV_MIN, VANNA_IV_MAX = 0.05, 2.0
MAX_WORKERS = 6

SOURCES = [
    {"ticker": "QQQ", "label": "QQQ", "multiplier": 100, "use_factor": True},
    {"ticker": "^NDX", "label": "NDX", "multiplier": 100, "use_factor": False},
]


# ----------------------------------------------------------------------------
# Datas
# ----------------------------------------------------------------------------
def today_ny() -> date:
    return pd.Timestamp.now(tz=TZ_NY).date()


def tag_of(dte: int) -> str:
    if dte < 0:
        return "EXPIRED"
    return "0DTE" if dte <= 2 else "WEEKLY" if dte <= 7 else "MONTHLY" if dte <= 120 else "OTHER"


def nq_contract(today: date) -> Tuple[str, date]:
    """Contrato trimestral vigente do NQ (3ª sexta de mar/jun/set/dez)."""
    for yo in (0, 1):
        for m in (3, 6, 9, 12):
            d1 = date(today.year + yo, m, 1)
            tf = d1 + timedelta(days=(4 - d1.weekday()) % 7) + timedelta(weeks=2)
            if tf > today:
                return f"NQ{'HMUZ'[m // 3 - 1]}{str(tf.year)[-2:]}", tf
    return "NQ?", today


def opex_dates(today: date) -> Tuple[date, date]:
    """(sexta da semana, 3ª sexta do mês — ou a do mês seguinte, se já passou)."""
    wk = today + timedelta(days=(4 - today.weekday()) % 7)

    def third_friday(y: int, m: int) -> date:
        d1 = date(y, m, 1)
        return d1 + timedelta(days=(4 - d1.weekday()) % 7 + 14)

    y, m = today.year, today.month
    mo = third_friday(y, m)
    if mo < today:
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        mo = third_friday(y, m)
    return wk, max(mo, wk)


# ----------------------------------------------------------------------------
# Black-Scholes
# ----------------------------------------------------------------------------
def _bs_px(S, K, T, r, sig, call):
    sq = np.sqrt(T)
    denom = np.maximum(sig * sq, 1e-12)
    d1 = (np.log(S / K) + (r + 0.5 * sig ** 2) * T) / denom
    d2 = d1 - sig * sq
    return np.where(
        call,
        S * _ndtr(d1) - K * np.exp(-r * T) * _ndtr(d2),
        K * np.exp(-r * T) * _ndtr(-d2) - S * _ndtr(-d1),
    )


def _iv_from_price(S, K, T, r, px, call) -> np.ndarray:
    """IV por bisseção a partir do último preço negociado. NaN fora dos limites do BSM."""
    n = len(K)
    if n == 0:
        return np.empty(0, dtype=float)
    lo, hi = np.full(n, 0.01), np.full(n, 3.0)
    for _ in range(40):
        mid = (lo + hi) / 2.0
        up = _bs_px(S, K, T, r, mid, call) < px
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    px_lo = _bs_px(S, K, T, r, np.full(n, 0.01), call)
    px_hi = _bs_px(S, K, T, r, np.full(n, 3.0), call)
    ok = np.isfinite(px) & (px > px_lo + 1e-6) & (px < px_hi)
    return np.where(ok, 0.5 * (lo + hi), np.nan)


def greeks(df: pd.DataFrame, S, r: float) -> Dict[str, np.ndarray]:
    """GEX / DEX / Vanna / Charm por contrato, em US$ milhões (mesmas fórmulas do engine)."""
    T = np.maximum(df["dte"].to_numpy(float) / 365.0, 0.001)
    sig = np.maximum(df["iv"].to_numpy(float), 1e-6)
    K = df["K"].to_numpy(float)
    sq = np.sqrt(T)
    denom = sig * sq
    d1 = (np.log(S / K) + (r + 0.5 * sig ** 2) * T) / denom
    d2 = d1 - denom
    pdf = np.exp(-0.5 * d1 ** 2) / SQRT_2PI
    call = df["type"].to_numpy() == "call"
    sgn = np.where(call, 1.0, -1.0)
    k = df["oi"].to_numpy(float) * df["mult"].to_numpy(float) / 1e6
    ok = (sig >= VANNA_IV_MIN) & (sig <= VANNA_IV_MAX)
    delta = np.where(call, _ndtr(d1), _ndtr(d1) - 1.0)
    return {
        "gex": sgn * pdf / (S * denom) * S ** 2 * k,
        "dex": delta * S * k,
        "vex": np.where(ok, sgn * (-pdf * d2 / sig) * S * k * 0.01, 0.0),
        "charm": sgn * (-pdf * (2 * r * T - d2 * denom) / (2 * T * denom) / 365.0) * S * k,
    }


def enrich(df: pd.DataFrame, r: float) -> pd.DataFrame:
    out = df.copy()
    g = greeks(out, out["S"].to_numpy(float), r)
    for c, v in g.items():
        out[c] = v
    out["strike"] = (np.round(out["K"] * out["factor"] / 10.0) * 10).astype(int)
    return out


def zero_gamma(df: pd.DataFrame, nq: float, r: float) -> Optional[float]:
    """Spot (em pontos de NQ) em que o GEX total, recalculado para spots hipotéticos, cruza zero."""
    if df.empty:
        return None
    fs = np.linspace(0.94, 1.06, 49)
    S0 = df["S"].to_numpy(float)
    tot = np.array([greeks(df, S0 * f, r)["gex"].sum() for f in fs])
    cand = [i for i in range(1, len(fs)) if tot[i - 1] * tot[i] < 0]
    if not cand:
        return None
    i = min(cand, key=lambda j: abs(fs[j] - 1.0))
    f_cross = fs[i - 1] + (fs[i] - fs[i - 1]) * (-tot[i - 1] / (tot[i] - tot[i - 1]))
    return float(round(nq * f_cross, 0))


# ----------------------------------------------------------------------------
# Download
# ----------------------------------------------------------------------------
def get_nq_spot() -> float:
    t = yf.Ticker("NQ=F")
    try:
        v = float(t.fast_info["last_price"])
        if np.isfinite(v) and v > 0:
            return v
    except Exception:
        pass
    h = t.history(period="1d", interval="1m").dropna(subset=["Close"])
    if h.empty:
        raise RuntimeError("spot do NQ=F indisponível no Yahoo")
    return float(h["Close"].iloc[-1])


def _spot_of(a: yf.Ticker) -> float:
    try:
        v = float(a.fast_info["last_price"])
        if np.isfinite(v) and v > 0:
            return v
    except Exception:
        pass
    h = a.history(period="1d")
    return float(h["Close"].iloc[-1]) if len(h) else 0.0


def _load_source(
    src: dict, nq: float, today: date, venc: date, mo: date,
    max_exp: int, strike_range: float, min_oi: int, r: float,
) -> pd.DataFrame:
    label, mult, use_f = src["label"], src["multiplier"], src["use_factor"]
    asset = spot = exps = None
    last = ""
    for t in ([src["ticker"], "NDX"] if label == "NDX" else [src["ticker"]]):
        try:
            a = yf.Ticker(t)
            sp = _spot_of(a)
            ex = sorted(set(a.options))
            if sp > 0 and ex:
                asset, spot, exps = a, sp, ex
                break
            last = f"{t}: sem cotação/opções"
        except Exception as e:
            last = f"{t}: {type(e).__name__} {str(e)[:70]}"
    if asset is None:
        raise RuntimeError("sem dados" + (f" ({last})" if last else ""))

    front = min(exps, key=lambda e: abs((date.fromisoformat(e) - venc).days))
    main = exps[:max_exp]
    extra = [e for e in exps if e not in main and today <= date.fromisoformat(e) <= mo]
    todo = [
        e for e in main + extra
        if (dte := (date.fromisoformat(e) - today).days) >= 0 and tag_of(dte) != "OTHER"
    ]

    def fetch(e):
        try:
            return e, asset.option_chain(e)
        except Exception:
            return e, None

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        chains = list(pool.map(fetch, todo))

    factor = nq / spot if use_f else 1.0
    lo, hi = spot * (1.0 - strike_range), spot * (1.0 + strike_range)
    rows = []
    for e, ch in chains:
        if ch is None:
            continue
        dte = (date.fromisoformat(e) - today).days
        if dte < 0:
            continue
        for x, typ in ((ch.calls, "call"), (ch.puts, "put")):
            sub = x[(x["strike"] >= lo) & (x["strike"] <= hi)]
            if sub.empty:
                continue
            strikes = pd.to_numeric(sub["strike"], errors="coerce").to_numpy(float)
            oi_arr = pd.to_numeric(sub["openInterest"], errors="coerce").fillna(0).to_numpy(float)
            iv_arr = pd.to_numeric(sub["impliedVolatility"], errors="coerce").fillna(0).to_numpy(float)
            lp_arr = pd.to_numeric(sub["lastPrice"], errors="coerce").fillna(0).to_numpy(float)

            valid_k = np.isfinite(strikes) & (strikes > 0)
            strikes, oi_arr, iv_arr, lp_arr = strikes[valid_k], oi_arr[valid_k], iv_arr[valid_k], lp_arr[valid_k]
            if len(strikes) == 0:
                continue

            miss = iv_arr < 0.05
            if miss.any():
                est = _iv_from_price(spot, strikes, max(dte / 365.0, 0.001), r, lp_arr, typ == "call")
                use = miss & np.isfinite(est) & (est >= 0.05) & (est <= 2.0) & (lp_arr > 0)
                iv_arr = np.where(use, est, np.where(miss, 0.0, iv_arr))

            keep = (oi_arr >= min_oi) & (iv_arr > 0.05)
            if not keep.any():
                continue

            rows.append(pd.DataFrame({
                "K": strikes[keep],
                "type": typ,
                "oi": oi_arr[keep].astype(int),
                "iv": iv_arr[keep],
                "dte": dte,
                "exp": e,
                "front": e == front,
                "main": e in main,
                "source": label,
                "S": spot,
                "mult": mult,
                "factor": factor,
            }))

    df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if df.empty:
        raise RuntimeError("cadeia vazia")
    return df


def load_all(
    max_exp: int = DEFAULT_MAX_EXP,
    strike_range: float = DEFAULT_STRIKE_RANGE,
    min_oi: int = DEFAULT_MIN_OI,
    r: float = DEFAULT_RATE,
) -> dict:
    """Baixa e enriquece as cadeias de QQQ e NDX. Levanta RuntimeError se nada vier."""
    today = today_ny()
    label, venc = nq_contract(today)
    wk, mo = opex_dates(today)
    nq = get_nq_spot()

    dfs, errs = [], []
    for src in SOURCES:
        try:
            dfs.append(_load_source(src, nq, today, venc, mo, max_exp, strike_range, min_oi, r))
        except Exception as e:
            errs.append(f"{src['label']}: {str(e)[:110]}")
    if not dfs:
        raise RuntimeError("; ".join(errs) or "sem dados")

    full = enrich(pd.concat(dfs, ignore_index=True), r)
    assets = {
        n: {"spot": float(x["S"].iloc[0]), "factor": float(x["factor"].iloc[0])}
        for n, x in full.groupby("source")
    }
    return {
        "nq": nq,
        "df": full,
        "contract": f"{label} ({venc:%m/%Y})",
        "wk": wk.isoformat(),
        "mo": mo.isoformat(),
        "sources": list(assets),
        "assets": assets,
        "errors": errs,
        "ts": pd.Timestamp.now(tz=TZ_NY),
        "rate": r,
    }


# ----------------------------------------------------------------------------
# Visões
# ----------------------------------------------------------------------------
def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["strike", "gex", "oi", "dex", "vanna", "charm", "call_gex", "put_gex"])
    a = df.groupby("strike").agg(
        gex=("gex", "sum"),
        oi=("oi", "sum"),
        dex=("dex", "sum"),
        vanna=("vex", "sum"),
        charm=("charm", "sum"),
    )
    a["call_gex"] = df[df["type"] == "call"].groupby("strike")["gex"].sum()
    a["put_gex"] = df[df["type"] == "put"].groupby("strike")["gex"].sum()
    return a.fillna(0.0).reset_index()


def compute_view(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Níveis como no engine: base = front month do NQ se estiver carregado; senão todos os
    vencimentos principais (os `max_exp` primeiros). Os vencimentos extras (semanal/mensal) ficam de fora."""
    main = df[df["main"]]
    has_fm = bool(main["front"].any()) if not main.empty else False
    base = main[main["front"]] if has_fm else main
    a = aggregate(base).sort_values("strike").reset_index(drop=True)
    k, g = a["strike"].to_numpy(), a["gex"].to_numpy()
    gc = g.cumsum()
    a["cumgex"] = gc

    if not base.empty and not a.empty:
        kmap = base.loc[base.groupby(["strike", "source"])["oi"].idxmax()].pivot(
            index="strike", columns="source", values="K"
        )
        for n in kmap.columns:
            a["k_" + n] = a["strike"].map(kmap[n])

    calls, puts = a[a["call_gex"] > 0], a[a["put_gex"] < 0]
    lv = {
        "flip": next((int(k[i + 1]) for i in range(len(g) - 1) if g[i] * g[i + 1] < 0), None),
        "flip_cum": next((int(k[i + 1]) for i in range(len(g) - 1) if gc[i] * gc[i + 1] < 0), None),
        "call_wall": int(calls.loc[calls["call_gex"].idxmax(), "strike"]) if len(calls) else None,
        "put_wall": int(puts.loc[puts["put_gex"].idxmin(), "strike"]) if len(puts) else None,
        "max_gamma": int(a.loc[a["gex"].abs().idxmax(), "strike"]) if len(a) else None,
        "max_oi": int(a.loc[a["oi"].idxmax(), "strike"]) if len(a) else None,
        "base": "front month do NQ" if has_fm else f"todos os {int(main['exp'].nunique())} vencimentos carregados",
    }
    return a, lv


def totals(df: pd.DataFrame, wk: str, mo: str) -> dict:
    """Totais (US$ M). Líquido/DEX/Vanna/Charm: vencimentos principais. Semanal/mensal: até sexta / 3ª sexta."""
    main = df[df["main"]]
    call = main["type"] == "call"
    return {
        "gex": float(main["gex"].sum()),
        "dex": float(main["dex"].sum()),
        "vanna": float(main["vex"].sum()),
        "charm": float(main["charm"].sum()),
        "gex_c": float(main.loc[call, "gex"].sum()),
        "gex_p": float(main.loc[~call, "gex"].sum()),
        "week": float(df.loc[df["exp"] <= wk, "gex"].sum()),
        "month": float(df.loc[df["exp"] <= mo, "gex"].sum()),
    }


def gex_regime(gex_total: Optional[float]) -> str:
    if gex_total is None or not np.isfinite(gex_total):
        return "SEM DADOS"
    return "GAMMA LONGO (amortece)" if gex_total >= 0 else "GAMMA CURTO (acelera)"
```[cite: 1]
