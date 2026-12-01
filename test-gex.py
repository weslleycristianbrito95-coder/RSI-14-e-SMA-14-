import math
import sys
from pathlib import Path

import pandas as pd255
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
        assert float(gex.bs_gamma(S, K, T, 0.04, q, sigma)) == pytest.approx(v("c", S, K, T, 0.04, q, sigma), rel=1e-9)


def test_bs_gamma_invalid_inputs_are_zero():
    out = gex.bs_gamma([100, 100, 100], [100, 100, 100], [0.0, 0.1, 0.1], 0.04, 0.0, [0.2, 0.0, 0.2])
    assert out[0] == 0 and out[1] == 0 and out[2] > 0


def _raw():
    t = 5 / 365
    return pd.DataFrame([
        {"expiration": "x", "type": "call", "strike": 610.0, "iv": 0.2, "volume": 1000, "open_interest": 0, "T": t},
        {"expiration": "x", "type": "put", "strike": 590.0, "iv": 0.2, "volume": 1000, "open_interest": 0, "T": t},
        {"expiration": "x", "type": "call", "strike": 600.0, "iv": 0.2, "volume": 0, "open_interest": 0, "T": t},  # sem peso
        {"expiration": "x", "type": "put", "strike": 900.0, "iv": 0.2, "volume": 500, "open_interest": 0, "T": t},  # fora da janela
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
