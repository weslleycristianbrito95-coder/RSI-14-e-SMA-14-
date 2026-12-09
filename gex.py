"""Motor GEX/DEX/Vanna para SPY e QQQ, com cálculo separado em 0DTE e semanal.

Unidades: US$ milhões; strikes e spots permanecem no ativo original, sem conversão para NQ.
"""
from datetime import date, timedelta
import time
import numpy as np
import pandas as pd
from scipy.stats import norm

yf = None  # importação tardia: permite testar as fórmulas sem conexão Yahoo

CONFIG = {
    "sources": [
        {"ticker": "SPY", "multiplier": 100, "label": "SPY", "use_factor": False},
        {"ticker": "QQQ", "multiplier": 100, "label": "QQQ", "use_factor": False},
    ],
    "min_oi": 50,
    "strike_range": 0.10,
    "max_exp": 6,
    "top_levels": 4,
    "risk_free": 0.05,
    "dte_weight": False,
    "vanna_iv_min": 0.05,
    "vanna_iv_max": 2.0,
}
_CACHE = {"t": 0.0, "v": None, "key": None}


def get_nq_contract():
    today = date.today()
    for yo in (0, 1):
        for m in (3, 6, 9, 12):
            d1 = date(today.year + yo, m, 1)
            tf = d1 + timedelta(days=(4 - d1.weekday()) % 7) + timedelta(weeks=2)
            if tf > today:
                return f"NQ{'HMUZ'[m // 3 - 1]}{str(tf.year)[-2:]}", tf.strftime("%m/%Y"), tf, (tf - today).days
    return "NQ?", "?/?", today, 0


def tag_of(dte):
    return "0DTE" if dte <= 2 else "WEEKLY" if dte <= 7 else "MONTHLY" if dte <= 120 else "OTHER"


def _bs(df, S):
    r = CONFIG["risk_free"]
    T = np.maximum(df["dte"].values / 365.0, 0.001)
    sig = np.maximum(df["iv"].values.astype(float), 1e-4)
    K = df["K"].values.astype(float)
    S_arr = np.asarray(S, dtype=float)
    sq = np.sqrt(T)
    d1 = (np.log(S_arr / K) + (r + 0.5 * sig**2) * T) / (sig * sq)
    d2 = d1 - sig * sq
    pdf = norm.pdf(d1)
    call = df["type"].values == "call"
    sgn = np.where(call, 1.0, -1.0)
    dte = df["dte"].values
    w = (
        np.where(dte <= 2, 3.0, np.where(dte <= 7, 2.0, np.where(dte <= 30, 1.5, 1.0)))
        if CONFIG["dte_weight"]
        else 1.0
    )
    k = df["oi"].values * df["mult"].values * w / 1e6
    ok = (sig >= CONFIG["vanna_iv_min"]) & (sig <= CONFIG["vanna_iv_max"])
    delta = np.where(call, norm.cdf(d1), norm.cdf(d1) - 1.0)
    return {
        "delta": delta,
        "gex": sgn * pdf / (S_arr * sig * sq) * (S_arr**2) * k,
        "dex": delta * S_arr * k,
        "vex": np.where(ok, sgn * (-pdf * d2 / sig) * S_arr * k * 0.01, 0.0),
        "charm": sgn * (-pdf * (2 * r * T - d2 * sig * sq) / (2 * T * sig * sq) / 365.0) * S_arr * k,
        "vega": sgn * (S_arr * pdf * sq) * k * 0.01,
        "volga": sgn * (S_arr * pdf * sq * d1 * d2 / sig) * k * 0.0001,
    }


def _bs_px(S, K, T, r, sig, call):
    sq = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sig**2) * T) / (sig * sq)
    d2 = d1 - sig * sq
    return np.where(
        call,
        S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2),
        K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1),
    )


def _iv_from_price(S, K, T, r, px, call):
    K = np.asarray(K, float)
    px = np.asarray(px, float)
    lo = np.full(len(K), 0.01)
    hi = np.full(len(K), 3.0)
    for _ in range(40):
        mid = (lo + hi) / 2.0
        up = _bs_px(S, K, T, r, mid, call) < px
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    ok = (px > _bs_px(S, K, T, r, np.full(len(K), 0.01), call) + 1e-6) & (
        px < _bs_px(S, K, T, r, np.full(len(K), 3.0), call)
    )
    return np.where(ok, (lo + hi) / 2.0, np.nan)


def enrich(df):
    for c, v in _bs(df, df["S"].values).items():
        df[c] = v
    factor = df["factor"].values.astype(float) if "factor" in df.columns else 1.0
    if np.allclose(factor, 1.0):
        df["strike"] = np.round(df["K"].values.astype(float)).astype(int)
    else:
        df["strike"] = (np.round(df["K"].values.astype(float) * factor / 10.0) * 10).astype(int)
    return df


def _get_spot(asset):
    try:
        sp = float(asset.fast_info.last_price)
        if np.isfinite(sp) and sp > 0:
            return sp
    except Exception:
        pass
    h = asset.history(period="1d")
    if len(h) and "Close" in h.columns:
        sp = float(h["Close"].dropna().iloc[-1])
        if np.isfinite(sp) and sp > 0:
            return sp
    return 0.0


def load_source(src, nq, today, venc, max_exp):
    asset = spot = exps = None
    last = ""
    candidates = [src["ticker"]] if src["label"] != "NDX" else ["^NDX", "NDX", "QQQ"]
    for ticker in candidates:
        try:
            a = yf.Ticker(ticker)
            sp = _get_spot(a)
            ex = list(a.options)
            if sp > 0 and ex:
                asset, spot, exps = a, sp, ex
                break
            last = f"{ticker}: sem cotação/opções (spot={sp:.2f}, vencimentos={len(ex)})"
        except Exception as e:
            last = f"{ticker}: {type(e).__name__} {str(e)[:70]}"
    if asset is None:
        raise RuntimeError("sem dados " + last)

    front = min(exps, key=lambda e: abs((date.fromisoformat(e) - venc).days))
    loaded = exps[:max_exp]
    factor = nq / spot if src["use_factor"] else 1.0
    lo, hi = spot * (1.0 - CONFIG["strike_range"]), spot * (1.0 + CONFIG["strike_range"])
    rows = []

    for e in loaded:
        dte = (date.fromisoformat(e) - today).days
        if tag_of(dte) == "OTHER":
            continue
        try:
            ch = asset.option_chain(e)
        except Exception:
            continue
        for x, typ in ((ch.calls, "call"), (ch.puts, "put")):
            if x is None or x.empty:
                continue
            x = x[(x["strike"] >= lo) & (x["strike"] <= hi)].copy()
            if x.empty:
                continue
            oi = pd.to_numeric(x["openInterest"], errors="coerce").fillna(0)
            iv = pd.to_numeric(x["impliedVolatility"], errors="coerce").fillna(0)
            lp = pd.to_numeric(x["lastPrice"], errors="coerce").fillna(0)
            miss = (iv < 0.05).values
            if miss.any():
                est = _iv_from_price(
                    spot,
                    x["strike"].values.astype(float),
                    max(dte / 365.0, 0.001),
                    CONFIG["risk_free"],
                    lp.values.astype(float),
                    typ == "call",
                )
                use = miss & np.isfinite(est) & (est >= 0.05) & (est <= 2.0) & (lp.values > 0)
                iv = pd.Series(np.where(use, est, np.where(miss, 0.0, iv.values)), index=iv.index)
            mask = (oi >= CONFIG["min_oi"]) & (iv > 0.05)
            x, oi, iv, lp = x[mask], oi[mask], iv[mask], lp[mask]
            if x.empty:
                continue
            rows.append(
                pd.DataFrame(
                    dict(
                        K=x["strike"].values,
                        type=typ,
                        oi=oi.astype(int).values,
                        iv=iv.values,
                        volume=pd.to_numeric(x["volume"], errors="coerce").fillna(0).values,
                        lastPrice=lp.values,
                        dte=dte,
                        tag=tag_of(dte),
                        exp=e,
                        front=(e == front),
                        source=src["label"],
                        S=spot,
                        mult=src["multiplier"],
                        factor=factor,
                    )
                )
            )
    df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if df.empty:
        raise RuntimeError("cadeia vazia após filtros de OI/IV")
    return df


def aggregate(df):
    a = df.groupby("strike").agg(
        net_gex=("gex", "sum"),
        total_oi=("oi", "sum"),
        avg_iv=("iv", "mean"),
        net_dex=("dex", "sum"),
        net_vex=("vex", "sum"),
        net_charm=("charm", "sum"),
        net_volga=("volga", "sum"),
        net_vega=("vega", "sum"),
    )
    a["call_gex"] = df[df.type == "call"].groupby("strike").gex.sum()
    a["put_gex"] = df[df.type == "put"].groupby("strike").gex.sum()
    return a.fillna(0).reset_index()


def compute_view(df, nq):
    has_fm = bool(df["front"].any())
    base = df[df["front"]] if has_fm else df
    a = aggregate(base).sort_values("strike").reset_index(drop=True)
    if a.empty:
        empty_st = pd.DataFrame(columns=["strike", "gex", "dex", "vanna", "charm", "vega", "volga", "cumgex"])
        return {
            "flip": None,
            "cw": None,
            "pw": None,
            "extra": {
                "max_gamma": None,
                "max_pain": None,
                "flip_cum": None,
                "flip_pos": None,
                "flip_neg": None,
                "low_zones": [],
                "vanna_pos": [],
                "vanna_neg": [],
                "vex_dom": "NONE",
                "vex_pct": 0,
            },
            "strikes": empty_st,
        }

    k = a.strike.values
    g = a.net_gex.values
    gc = g.cumsum()
    a["cumgex"] = gc
    calls, puts = a[a.call_gex > 0], a[a.put_gex < 0]
    flip = next((int(k[i + 1]) for i in range(len(g) - 1) if g[i] * g[i + 1] < 0), 0)
    fcum = next((int(k[i + 1]) for i in range(len(g) - 1) if gc[i] * gc[i + 1] < 0), 0)
    fpos = fneg = 0
    for i in range(len(g) - 1):
        if g[i] > 0 and g[i + 1] < 0:
            fpos, fneg = int(k[i]), int(k[i + 1])
            break
    cw = int(calls.loc[calls.call_gex.idxmax(), "strike"]) if len(calls) else 0
    pw = int(puts.loc[puts.put_gex.idxmin(), "strike"]) if len(puts) else 0
    mg = int(a.loc[a.net_gex.abs().idxmax(), "strike"])
    mp = int(a.loc[a.total_oi.idxmax(), "strike"])
    mx = a.net_gex.abs().max()
    low = a[(a.net_gex.abs() < mx * 0.10) & ((a.strike - nq).abs() <= nq * 0.03)].strike.tolist()[:3]
    N = CONFIG["top_levels"]
    vp = a[a.net_vex > 0].nlargest(N, "net_vex")
    vn = a[a.net_vex < 0].nsmallest(N, "net_vex")
    dom = "NONE"
    pct = 0
    if len(vp) or len(vn):
        pv = vp.net_vex.iloc[0] if len(vp) else 0.0
        nv = vn.net_vex.iloc[0] if len(vn) else 0.0
        dom = "POS" if abs(pv) >= abs(nv) else "NEG"
        gross = a.net_vex.abs().sum()
        pct = int(round(abs(pv if dom == "POS" else nv) / gross * 100)) if gross > 0 else 0
    st = a.rename(
        columns={
            "net_gex": "gex",
            "net_dex": "dex",
            "net_vex": "vanna",
            "net_charm": "charm",
            "net_volga": "volga",
            "net_vega": "vega",
        }
    )
    return {
        "flip": flip or None,
        "cw": cw or None,
        "pw": pw or None,
        "extra": {
            "max_gamma": mg,
            "max_pain": mp,
            "flip_cum": fcum or None,
            "flip_pos": fpos or None,
            "flip_neg": fneg or None,
            "low_zones": low,
            "vanna_pos": vp[["strike", "net_vex"]].values.tolist(),
            "vanna_neg": vn[["strike", "net_vex"]].values.tolist(),
            "vex_dom": dom,
            "vex_pct": pct,
        },
        "strikes": st[["strike", "gex", "dex", "vanna", "charm", "vega", "volga", "cumgex"]].round(4),
    }


def zero_gamma(df, nq):
    if df.empty:
        return None
    fs = np.linspace(0.94, 1.06, 49)
    S0 = df["S"].values
    tot = np.array([_bs(df, S0 * f)["gex"].sum() for f in fs])
    cand = [i for i in range(1, len(fs)) if tot[i - 1] * tot[i] < 0]
    if not cand:
        return None
    i = min(cand, key=lambda idx: abs(fs[idx] - 1.0))
    return float(round(nq * (fs[i - 1] + (fs[i] - fs[i - 1]) * (-tot[i - 1] / (tot[i] - tot[i - 1]))), 0))


def _asset_result(full, symbol, period_label):
    """Métricas de um ETF e de um recorte de vencimentos, sem converter strikes para NQ."""
    if full.empty:
        return None
    full = full.copy()
    full["front"] = True
    full = enrich(full)
    spot = float(full["S"].iloc[0])
    view = compute_view(full, spot)
    by = full.groupby("strike").agg(
        gex=("gex", "sum"),
        dex=("dex", "sum"),
        vanna=("vex", "sum"),
        charm=("charm", "sum"),
        vega=("vega", "sum"),
        volga=("volga", "sum"),
        oi=("oi", "sum"),
        iv=("iv", "mean"),
    )
    by["call_gex"] = full[full.type == "call"].groupby("strike").gex.sum()
    by["put_gex"] = full[full.type == "put"].groupby("strike").gex.sum()
    by = by.fillna(0)
    return {
        "symbol": symbol,
        "period": period_label,
        "spot": spot,
        "source": "Yahoo Finance",
        "expirations": sorted(full.exp.unique().tolist()),
        "n_contracts": int(len(full)),
        "totals": {c: float(full[c].sum()) for c in ["gex", "dex", "vex", "charm", "vega", "volga"]},
        "gamma_flip": view["flip"],
        "zero_gamma": zero_gamma(full, spot),
        "call_wall": view["cw"],
        "put_wall": view["pw"],
        "extra": view["extra"],
        "strikes": view["strikes"],
        "by_strike": by,
        "base": period_label,
    }


def calculate_many(symbols=None, max_expirations=6, weight_mode=None, window_pct=None, rate=None, force=False):
    """Calcula exposições separadas para SPY/QQQ em 0DTE e semanal, no strike original do ETF."""
    global yf
    if yf is None:
        import yfinance as _yf
        yf = _yf

    if rate is not None:
        CONFIG["risk_free"] = float(rate)
    if window_pct is not None:
        CONFIG["strike_range"] = float(window_pct)

    today = date.today()
    cache_key = (
        tuple(symbols or ["SPY", "QQQ"]),
        int(max_expirations or 6),
        float(CONFIG["risk_free"]),
        float(CONFIG["strike_range"]),
        str(today),
    )
    if (
        not force
        and _CACHE.get("key") == cache_key
        and _CACHE["v"] is not None
        and time.time() - _CACHE["t"] < 300
    ):
        return _CACHE["v"]

    selected = list(symbols or ["SPY", "QQQ"])
    results, errors = {}, []
    friday = today + timedelta(days=(4 - today.weekday()) % 7)

    for symbol in selected:
        try:
            src = {"ticker": symbol, "multiplier": 100, "label": symbol, "use_factor": False}
            raw = load_source(src, 1.0, today, today, int(max_expirations or 6))
            raw["factor"] = 1.0
            raw["strike"] = np.round(raw["K"].values.astype(float)).astype(int)
            raw["front"] = raw["exp"] == min(raw["exp"].unique())
            zero = raw[raw["exp"] == str(today)]
            week = raw[raw["exp"] <= str(friday)]
            for label_period, subset in [("0DTE", zero), ("Semanal", week)]:
                result = _asset_result(subset, symbol, label_period)
                if result is not None:
                    results[(symbol, label_period)] = result
        except Exception as exc:
            errors.append(f"{symbol}: {type(exc).__name__}: {str(exc)[:140]}")

    if not results:
        raise RuntimeError(" | ".join(errors) or "Yahoo não retornou cadeia de opções para SPY/QQQ")

    _CACHE.update(t=time.time(), v=results, key=cache_key)
    if errors:
        results["_errors"] = errors
    return results
