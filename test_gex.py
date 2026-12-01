import math
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gex  # noqa: E402


def test_bs_gamma_reference_value():
    # S=K=600, 1 dia, r=4%, sigma=20%  ->  ~0.0635
    g = float(gex.bs_gamma(600, 600, 1 / 365, 0.04, 0.0, 0.20))
    assert g == pytest.approx(0.0635, abs=5e-4)


def test_bs_gamma_matches_py_vollib():
    pytest.importorskip("py_vollib")
    from py_vollib.black_scholes_merton.greeks.analytical import gamma as v

    for S, K, T, sigma, q in [(600, 600, 1 / 365, 0.2, 0.0), (590, 610, 5 / 365, 0.25, 0.01), (100, 90, 0.5, 0.3, 0.02)]:
        assert float(gex.bs_gamma(S, K, T, 0.04, q, sigma)) == pytest.approx(v("c", S, K, T, 0.04, sigma, q), rel=1e-9)


def test_bs_gamma_invalid_inputs_are_zero():
    out = gex.bs_gamma([100, 100, 100], [100, 100, 100], [0.0, 0.1, 0.1], 0.04, 0.0, [0.2, 0.0, 0.2])
    assert out[0] == 0 and out[1] == 0 and out[2] > 0


def _raw():
    t = 5 / 365
    return pd.DataFrame([
        {"expiration": "x", "type": "call", "strike": 610.0, "iv": 0.2, "volume": 1000, "open_interest": 2000, "T": t},
        {"expiration": "x", "type": "put", "strike": 590.0, "iv": 0.2, "volume": 1000, "open_interest": 2000, "T": t},
        {"expiration": "x", "type": "call", "strike": 600.0, "iv": 0.2, "volume": 0, "open_interest": 5000, "T": t},  # sem peso
        {"expiration": "x", "type": "put", "strike": 900.0, "iv": 0.2, "volume": 500, "open_interest": 100, "T": t},  # fora da janela
    ])


def test_walls_signs_and_zero_gamma():
    df = gex.compute_gex_frame(_raw(), 600.0, r=0.0, q=0.0)
    assert len(df) == 2
    s = gex.summarize_gex(df, 600.0, r=0.0)
    assert s["call_wall"] == 610.0 and s["put_wall"] == 590.0
    assert s["call_wall_gex"] > 0 > s["put_wall_gex"]
    assert s["zero_gamma"] == pytest.approx(600.0, abs=2.0)
    assert s["by_strike"]["net"].sum() == pytest.approx(s["gex_total"])


def test_open_interest_mode_ignores_volume():
    raw = _raw()
    raw["open_interest"] = [0, 0, 5000, 0]
    df = gex.compute_gex_frame(raw, 600.0, weight_mode=gex.WEIGHT_OI)
    assert list(df["strike"]) == [600.0]


def test_empty_inputs():
    df = gex.compute_gex_frame(pd.DataFrame(columns=gex.RAW_COLUMNS), 600.0)
    s = gex.summarize_gex(df, 600.0)
    assert s["gex_total"] == 0 and math.isnan(s["call_wall"])


def test_select_expirations_skips_expired():
    now = pd.Timestamp("2026-12-01 17:00", tz=gex.NY_TZ)  # após o fechamento
    assert gex.select_expirations(["2026-12-01", "2026-12-02", "2026-12-03"], now, 1) == ["2026-12-02"]


def test_vol_oi_formula_and_net_gex():
    S, r, q = 600.0, 0.0, 0.0
    df = gex.compute_gex_frame(_raw(), S, r=r, q=q)  # padrão: Volume x OI
    assert len(df) == 2
    for _, row in df.iterrows():
        g = float(gex.bs_gamma(S, row["strike"], row["T"], r, q, row["iv"]))
        expected = (1 if row["type"] == "call" else -1) * g * (1000 * 2000) * S**2 * 0.01 * 100
        assert row["gex"] == pytest.approx(expected, rel=1e-12)
    s = gex.summarize_gex(df, S, r=r)
    assert s["call_gex"] > 0 and s["put_gex"] > 0           # put_gex em módulo
    assert s["net_gex"] == pytest.approx(s["call_gex"] - s["put_gex"])
    assert s["gex_total"] == pytest.approx(s["net_gex"])


def test_walls_are_the_largest_per_side():
    t = 5 / 365
    rows = []
    for k, vol in [(595.0, 100), (600.0, 900), (605.0, 300)]:
        rows.append({"expiration": "x", "type": "call", "strike": k, "iv": 0.2, "volume": vol, "open_interest": 1000, "T": t})
        rows.append({"expiration": "x", "type": "put", "strike": k, "iv": 0.2, "volume": 1000 - vol, "open_interest": 1000, "T": t})
    df = gex.compute_gex_frame(pd.DataFrame(rows), 600.0, r=0.0)
    s = gex.summarize_gex(df, 600.0, r=0.0)
    bs = s["by_strike"]
    assert s["call_wall"] == bs["call"].idxmax()
    assert s["put_wall"] == (-bs["put"]).idxmax()
    assert s["call_wall_gex"] == bs["call"].max()
    assert s["put_wall_gex"] == bs["put"].min()
