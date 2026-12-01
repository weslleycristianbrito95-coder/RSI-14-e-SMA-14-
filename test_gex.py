import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gex  # noqa: E402


def _N(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _expected(S, K, T, r, sig, is_call, weight):
    """GEX e DEX de um contrato pela fórmula do engine (US$ milhões), calculados à mão."""
    sq = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sig**2) * T) / (sig * sq)
    pdf = math.exp(-0.5 * d1**2) / math.sqrt(2.0 * math.pi)
    k = weight * 100 / 1e6
    sgn = 1.0 if is_call else -1.0
    delta = _N(d1) if is_call else _N(d1) - 1.0
    return sgn * pdf / (S * sig * sq) * S**2 * k, delta * S * k


def _row(typ, strike, iv=0.2, volume=1000.0, oi=2000.0, last=1.0, dte=5, exp="x"):
    return {
        "expiration": exp, "type": typ, "strike": float(strike), "iv": iv,
        "volume": volume, "open_interest": oi, "last_price": last, "dte": dte,
    }


def _raw():
    return pd.DataFrame([
        _row("call", 610),
        _row("put", 590),
        _row("call", 600, volume=0, oi=5000),     # sem peso (volume 0)
        _row("put", 900, volume=500, oi=100),     # fora da janela de ±10%
        _row("put", 595, volume=1000, oi=30),     # OI abaixo de min_oi (50)
    ])


# ---------------------------------------------------------------------------
# Fórmulas
# ---------------------------------------------------------------------------
def test_gex_dex_match_engine_formula_vol_oi():
    S, r = 600.0, gex.DEFAULT_RATE
    df = gex.compute_gex_frame(_raw(), S, r=r)  # padrão: Volume x OI
    assert len(df) == 2
    for _, row in df.iterrows():
        is_call = row["type"] == "call"
        exp_gex, exp_dex = _expected(S, row["strike"], 5 / 365, r, row["iv"], is_call, 1000 * 2000)
        assert row["gex"] == pytest.approx(exp_gex, rel=1e-10)
        assert row["dex"] == pytest.approx(exp_dex, rel=1e-10)


def test_filters_drop_zero_weight_out_of_window_and_low_oi():
    df = gex.compute_gex_frame(_raw(), 600.0)
    assert sorted(df["strike"]) == [590.0, 610.0]


def test_time_floor_for_zero_dte():
    raw = pd.DataFrame([_row("call", 600, dte=0)])
    df = gex.compute_gex_frame(raw, 600.0)
    assert df["T"].iloc[0] == pytest.approx(0.001)
    exp_gex, _ = _expected(600.0, 600.0, 0.001, gex.DEFAULT_RATE, 0.2, True, 1000 * 2000)
    assert df["gex"].iloc[0] == pytest.approx(exp_gex, rel=1e-10)


def test_matches_py_vollib_gamma():
    pytest.importorskip("py_vollib")
    from py_vollib.black_scholes_merton.greeks.analytical import gamma as v

    S, r = 600.0, 0.04
    for K, dte, sigma in [(600, 1, 0.2), (610, 5, 0.25), (580, 30, 0.3)]:
        raw = pd.DataFrame([_row("call", K, iv=sigma, dte=dte)])
        df = gex.compute_gex_frame(raw, S, r=r)
        k = 1000 * 2000 * 100 / 1e6
        g = df["gex"].iloc[0] / (S**2 * k)
        assert g == pytest.approx(v("c", S, K, dte / 365, r, sigma, 0.0), rel=1e-9)


# ---------------------------------------------------------------------------
# Modos de peso
# ---------------------------------------------------------------------------
def test_open_interest_mode_ignores_volume():
    raw = pd.DataFrame([
        _row("call", 600, volume=0, oi=5000),
        _row("put", 590, volume=800, oi=10),       # OI < min_oi: cai
    ])
    df = gex.compute_gex_frame(raw, 600.0, weight_mode=gex.WEIGHT_OI)
    assert list(df["strike"]) == [600.0]
    exp_gex, _ = _expected(600.0, 600.0, 5 / 365, gex.DEFAULT_RATE, 0.2, True, 5000)
    assert df["gex"].iloc[0] == pytest.approx(exp_gex, rel=1e-10)


def test_volume_mode_uses_volume_only():
    raw = pd.DataFrame([_row("call", 600, volume=700, oi=100)])
    df = gex.compute_gex_frame(raw, 600.0, weight_mode=gex.WEIGHT_VOLUME)
    exp_gex, _ = _expected(600.0, 600.0, 5 / 365, gex.DEFAULT_RATE, 0.2, True, 700)
    assert df["gex"].iloc[0] == pytest.approx(exp_gex, rel=1e-10)


def test_invalid_weight_mode_raises():
    with pytest.raises(ValueError):
        gex.compute_gex_frame(_raw(), 600.0, weight_mode="xyz")


# ---------------------------------------------------------------------------
# IV zerada recalculada pelo último preço
# ---------------------------------------------------------------------------
def test_zero_iv_is_recovered_from_last_price():
    S, K, dte, r = 600.0, 600.0, 5, gex.DEFAULT_RATE
    px = float(gex._bs_px(S, K, dte / 365, r, 0.2, True))
    raw = pd.DataFrame([_row("call", K, iv=0.0, volume=10, oi=100, last=px, dte=dte)])
    df = gex.compute_gex_frame(raw, S, r=r)
    assert len(df) == 1
    assert df["iv"].iloc[0] == pytest.approx(0.2, abs=1e-3)


def test_zero_iv_without_price_is_dropped():
    raw = pd.DataFrame([_row("call", 600, iv=0.0, last=0.0)])
    assert gex.compute_gex_frame(raw, 600.0).empty


# ---------------------------------------------------------------------------
# Agregação: walls, sinais, flip, zero gamma
# ---------------------------------------------------------------------------
def test_walls_signs_flip_and_zero_gamma():
    S, r = 600.0, gex.DEFAULT_RATE
    df = gex.compute_gex_frame(_raw(), S, r=r)
    s = gex.summarize_gex(df, S, r=r)
    assert s["call_wall"] == 610.0 and s["put_wall"] == 590.0
    assert s["call_wall_gex"] > 0 > s["put_wall_gex"]
    assert s["gamma_flip"] == 610.0                       # primeiro cruzamento de sinal por strike
    assert s["zero_gamma"] == pytest.approx(600.0, abs=2.5)
    assert s["by_strike"]["net"].sum() == pytest.approx(s["gex_total"])


def test_put_gex_is_negative_and_net_is_sum():
    S, r = 600.0, gex.DEFAULT_RATE
    df = gex.compute_gex_frame(_raw(), S, r=r)
    s = gex.summarize_gex(df, S, r=r)
    assert s["call_gex"] > 0 and s["put_gex"] < 0
    assert s["net_gex"] == pytest.approx(s["call_gex"] + s["put_gex"])
    assert s["gex_total"] == pytest.approx(s["net_gex"])


def test_dex_totals_and_by_strike():
    S, r = 600.0, gex.DEFAULT_RATE
    df = gex.compute_gex_frame(_raw(), S, r=r)
    s = gex.summarize_gex(df, S, r=r)
    assert s["call_dex"] > 0 > s["put_dex"]              # delta de call > 0; de put < 0
    assert s["net_dex"] == pytest.approx(s["call_dex"] + s["put_dex"])
    assert s["by_strike"]["dex"].sum() == pytest.approx(s["net_dex"])


def test_walls_are_the_largest_per_side():
    rows = []
    for k, vol in [(595.0, 100), (600.0, 900), (605.0, 300)]:
        rows.append(_row("call", k, volume=vol, oi=1000))
        rows.append(_row("put", k, volume=1000 - vol, oi=1000))
    df = gex.compute_gex_frame(pd.DataFrame(rows), 600.0, r=0.0)
    s = gex.summarize_gex(df, 600.0, r=0.0)
    bs = s["by_strike"]
    assert s["call_wall"] == bs["call"].idxmax()
    assert s["put_wall"] == bs["put"].idxmin()
    assert s["call_wall_gex"] == bs["call"].max()
    assert s["put_wall_gex"] == bs["put"].min()


def test_zero_gamma_is_nan_without_crossing():
    raw = pd.DataFrame([_row("call", 600), _row("call", 605)])    # só calls: GEX nunca cruza zero
    df = gex.compute_gex_frame(raw, 600.0)
    s = gex.summarize_gex(df, 600.0)
    assert math.isnan(s["zero_gamma"]) and math.isnan(s["gamma_flip"])


# ---------------------------------------------------------------------------
# Bordas
# ---------------------------------------------------------------------------
def test_empty_inputs():
    df = gex.compute_gex_frame(pd.DataFrame(columns=gex.RAW_COLUMNS), 600.0)
    s = gex.summarize_gex(df, 600.0)
    assert s["gex_total"] == 0 and s["net_dex"] == 0 and math.isnan(s["call_wall"])
    assert np.isnan(gex.zero_gamma_level(df, 600.0))


def test_select_expirations_skips_expired():
    now = pd.Timestamp("2026-12-01 17:00", tz=gex.NY_TZ)  # após o fechamento
    assert gex.select_expirations(["2026-12-01", "2026-12-02", "2026-12-03"], now, 1) == ["2026-12-02"]


def test_regime_labels():
    assert gex.gex_regime(1.0).startswith("GEX POSITIVO")
    assert gex.gex_regime(-1.0).startswith("GEX NEGATIVO")
    assert gex.gex_regime(0.0) == "SEM DADOS"
    assert gex.gex_regime(float("nan")) == "SEM DADOS"
