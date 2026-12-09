"""
AVPT — Anchored VWAP Pullback & Target Zones (porte do Pine Script v6 "AVPT [PhenLabs]").

Máquina de estados determinística em barras FECHADAS, com os 7 perfis rodando em paralelo
sobre o mesmo par de âncoras estruturais (bull/bear):

  0 Balanced · 1 Conservative · 2 Aggressive · 3 Shallow · 4 Deep Value · 5 Volume Climax · 6 Custom

Cada perfil gera seu próprio plano de trade (Entry, SL, TP1–TP3, ratchet de breakeven) e acumula
win rate / Net R. O modo "auto" escolhe o perfil de maior win rate (mesma regra do Pine).

Uso:
    res = run_avpt(df_5m, cfg, mintick)      # df com Open/High/Low/Close/(Volume), índice datetime
    res.bias, res.avwap, res.engines, res.plans, res.bars ...

Observações do porte:
  * O motor roda sobre o PREÇO REAL do ativo. A leitura "risk-on/risk-off" (VIX, DXY, IEF, SHY)
    é aplicada pelo app, fora daqui.
  * Pivôs (ta.pivothigh/low): o candidato precisa ser >= (<=) as L barras da esquerda e
    > (<) as L da direita. Empates exatos podem diferir marginalmente do TradingView.
  * Sem volume confiável (Forex, índices), o peso da barra cai no fallback de atividade
    (amplitude / ATR), igual ao Pine.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, NamedTuple, Optional

import numpy as np
import pandas as pd

NAN = float("nan")

# modo -> índice do perfil (None = auto)
MODE_TO_IDX: Dict[str, Optional[int]] = {
    "auto": None,
    "balanced": 0,
    "conservative": 1,
    "aggressive": 2,
    "shallow": 3,
    "deep": 4,
    "volclimax": 5,
    "custom": 6,
}

# (nome, bandSigma, outerSigma, minEr%, minQual, slScale, minRiskAtr, minRelAct)
PROFILES = [
    ("Balanced (1.0σ · 26% Eff)",        1.00, 2.00, 26.0, 52.0, 1.00, 0.35, 0.00),
    ("Conservative (0.8σ · 35% Eff)",    0.80, 1.75, 35.0, 60.0, 1.15, 0.35, 0.00),
    ("Aggressive (1.25σ · 18% Eff)",     1.25, 2.30, 18.0, 44.0, 0.85, 0.30, 0.00),
    ("Shallow Pullback (0.65σ · 30%)",   0.65, 1.60, 30.0, 55.0, 0.90, 0.30, 0.00),
    ("Deep Value Reclaim (1.45σ)",       1.45, 2.50, 22.0, 48.0, 1.25, 0.40, 0.00),
    ("Volume Climax (1.0σ + 1.25x Vol)", 1.00, 2.00, 24.0, 58.0, 0.95, 0.32, 1.25),
]

EXPIRY_BARS = 60       # plano sem TP3/SL é encerrado após 60 barras
RECENT_BARS = 180      # janela do AVWAP/banda desenhados


class AvptConfig(NamedTuple):
    """Hashável (serve de argumento para st.cache_data)."""
    swing_len: int = 10
    max_pb: int = 2
    min_impulse_atr: float = 1.40
    mode: str = "auto"
    custom_er: float = 26.0
    custom_band: float = 1.00
    target_mode: str = "hybrid"      # "hybrid" (R + ímã da máx/mín do impulso) | "r"
    sl_buffer_atr: float = 0.20
    be_ratchet: bool = True
    max_bars: int = 1000


def guess_mintick(price: float) -> float:
    if not np.isfinite(price) or price <= 0:
        return 0.01
    if price < 1:
        return 1e-5
    if price < 10:
        return 1e-4
    return 0.01


# ----------------------------------------------------------------------------
# Estruturas
# ----------------------------------------------------------------------------
@dataclass
class Plan:
    prof: int
    dir: int
    entry_bar: int
    entry: float
    init_sl: float
    active_sl: float
    risk: float
    tp1: float
    tp2: float
    tp3: float
    tp1_r: float
    tp2_r: float
    tp3_r: float
    tp_is_mag: bool
    qual: float
    pb_left_bar: int
    pb_top: float
    pb_bot: float
    signal_y: float
    tp1_hit: bool = False
    tp2_hit: bool = False
    tp3_hit: bool = False
    sl_hit: bool = False
    be_hit: bool = False
    status: int = 0          # 0 ATIVO · 1 TP3 · 2 PARCIAL (TP1+) · -1 LOSS · 3 EXPIRADO/FLIP
    end_bar: int = -1

    @property
    def state_tag(self) -> str:
        if self.tp3_hit:
            return "TP3 ✓"
        if self.sl_hit:
            return "SL ✗"
        if self.be_hit:
            return "BE ✓"
        if self.tp2_hit:
            return "TP2 ✓"
        if self.tp1_hit:
            return "TP1 ✓"
        if self.status == 3:
            return "EXPIRADO"
        return "ABERTO"


class _Anchor:
    __slots__ = ("d", "active", "bar", "price", "swp", "swp2", "sw", "avwap", "std",
                 "imp", "imp_bar", "armed")

    def __init__(self, d: int):
        self.d = d
        self.active = False
        self.bar = 0
        self.price = NAN
        self.swp = self.swp2 = self.sw = 0.0
        self.avwap = NAN
        self.std = 0.0
        self.imp = NAN
        self.imp_bar = 0
        self.armed = False


class _Engine:
    def __init__(self, pid: int, name: str, band: float, outer: float, min_er: float,
                 min_qual: float, sl_scale: float, min_risk_atr: float, min_rel_act: float):
        self.id, self.name = pid, name
        self.band, self.outer = band, outer
        self.min_er, self.min_qual = min_er, min_qual
        self.sl_scale, self.min_risk_atr, self.min_rel_act = sl_scale, min_risk_atr, min_rel_act
        self.total = self.wins = self.losses = 0
        self.tp = [0, 0, 0]
        self.cum_r = 0.0
        self.last_dir = 0
        self.last_text = "NONE"
        self.last_sig_bar = -1
        self.active: Optional[Plan] = None
        self.plans: List[Plan] = []
        # estado de arme do pullback: índice 0 = bull, 1 = bear
        self.zone = [False, False]
        self.pb_ext = [NAN, NAN]
        self.pb_bar = [0, 0]
        self.pb_used = [0, 0]
        # eventos da barra corrente
        self.ev_take = 0
        self.ev_skip = 0
        self.ev_tp = [False, False, False]
        self.ev_sl = False

    def win_rate(self) -> float:
        return self.wins / self.total * 100.0 if self.total else 0.0


@dataclass
class AvptResult:
    bars: pd.DataFrame                 # OHLC + AVWAP/TOP/BOT (NaN fora da janela/âncora)
    n: int
    bias: int                          # +1 BULL · -1 BEAR · 0 NEUTRO (preço real do ativo)
    avwap: float
    sigma_price: float                 # desvio ponderado da âncora ativa
    er_pct: float
    atr: float
    last_close: float
    sel_idx: int
    sel_name: str
    auto: bool
    engines: List[dict]
    plans: List[Plan]                  # planos do perfil selecionado (até 8)
    active_plan: Optional[Plan]
    last_sig_text: str
    last_sig_dir: int
    bars_since_sig: int                # -1 se nunca houve sinal
    anchor_price: float
    anchor_bar: int
    imp_level: float
    band_sigma: float
    ev_take: int
    ev_tp: List[bool] = field(default_factory=lambda: [False, False, False])
    ev_sl: bool = False


# ----------------------------------------------------------------------------
# Séries de apoio
# ----------------------------------------------------------------------------
def _rma_atr(h: np.ndarray, l: np.ndarray, c: np.ndarray, length: int = 14) -> np.ndarray:
    n = len(c)
    tr = np.empty(n)
    tr[0] = h[0] - l[0]
    if n > 1:
        pc = c[:-1]
        tr[1:] = np.maximum.reduce([h[1:] - l[1:], np.abs(h[1:] - pc), np.abs(l[1:] - pc)])
    atr = np.full(n, np.nan)
    if n >= length:
        atr[length - 1] = tr[:length].mean()
        for i in range(length, n):
            atr[i] = (atr[i - 1] * (length - 1) + tr[i]) / length
    return atr


def _pivots(h: np.ndarray, l: np.ndarray, L: int):
    n = len(h)
    ph = np.full(n, np.nan)
    pl = np.full(n, np.nan)
    for i in range(2 * L, n):
        j = i - L
        if h[j] >= h[j - L:j].max() and h[j] > h[j + 1:i + 1].max():
            ph[i] = h[j]
        if l[j] <= l[j - L:j].min() and l[j] < l[j + 1:i + 1].min():
            pl[i] = l[j]
    return ph, pl


def _select_engine(engines: List[_Engine], mode: str) -> int:
    idx = MODE_TO_IDX.get(mode)
    if idx is not None:
        return idx
    best_wr, best_net, best_id = -1.0, -1e9, 0
    for e in engines[:6]:
        if e.total >= 3:
            wr = e.win_rate()
            if wr > best_wr or (wr == best_wr and e.cum_r > best_net):
                best_wr, best_net, best_id = wr, e.cum_r, e.id
    for e in engines[:3]:                      # mesma regra do Pine (perfis "core")
        if e.total > 0:
            wr = e.win_rate()
            if wr > best_wr or (wr == best_wr and e.cum_r > best_net):
                best_wr, best_net, best_id = wr, e.cum_r, e.id
    if best_wr < 0.0:
        for e in engines[:6]:
            if e.total > 0:
                wr = e.win_rate()
                if wr > best_wr or (wr == best_wr and e.cum_r > best_net):
                    best_wr, best_net, best_id = wr, e.cum_r, e.id
    return best_id


# ----------------------------------------------------------------------------
# Resolução de planos abertos
# ----------------------------------------------------------------------------
def _resolve(e: _Engine, p: Plan, i: int, hi: float, lo: float, cl: float,
             cfg: AvptConfig, mt: float) -> None:
    d = p.dir
    sl_touched = lo <= p.active_sl if d == 1 else hi >= p.active_sl

    def reached(x: float) -> bool:
        return hi >= x if d == 1 else lo <= x

    if sl_touched:
        p.end_bar = i
        e.total += 1
        if p.tp1_hit:
            p.be_hit = True
            p.status = 2
            e.wins += 1
            e.cum_r += (p.tp1_r + p.tp2_r) * 0.5 if p.tp2_hit else p.tp1_r * 0.5
        else:
            p.sl_hit = True
            p.status = -1
            e.losses += 1
            e.cum_r -= 1.0
            e.ev_sl = True
        return

    if not p.tp1_hit and reached(p.tp1):
        p.tp1_hit = True
        e.tp[0] += 1
        e.ev_tp[0] = True
        if cfg.be_ratchet:
            p.active_sl = p.entry
    if not p.tp2_hit and reached(p.tp2):
        p.tp2_hit = True
        e.tp[1] += 1
        e.ev_tp[1] = True
    if not p.tp3_hit and reached(p.tp3):
        p.tp3_hit = True
        e.tp[2] += 1
        e.ev_tp[2] = True
        p.status = 1
        p.end_bar = i
        e.total += 1
        e.wins += 1
        e.cum_r += p.tp3_r
    elif i - p.entry_bar >= EXPIRY_BARS:
        p.status = 2 if p.tp1_hit else 3
        p.end_bar = i
        e.total += 1
        if p.tp1_hit:
            e.wins += 1
            e.cum_r += p.tp1_r
        else:
            exp_r = (cl - p.entry) * d / max(p.risk, mt)
            if exp_r >= 0.0:
                e.wins += 1
            else:
                e.losses += 1
            e.cum_r += exp_r


def _close_on_flip(e: _Engine, p: Plan, i: int, cl: float, mt: float) -> None:
    p.status = 2 if p.tp1_hit else 3
    p.end_bar = i
    e.total += 1
    if p.tp1_hit:
        e.wins += 1
        e.cum_r += p.tp1_r
    else:
        flip_r = (cl - p.entry) * p.dir / max(p.risk, mt)
        if flip_r >= 0.0:
            e.wins += 1
        else:
            e.losses += 1
        e.cum_r += flip_r


# ----------------------------------------------------------------------------
# Motor principal
# ----------------------------------------------------------------------------
def run_avpt(df: pd.DataFrame, cfg: AvptConfig, mintick: float) -> Optional[AvptResult]:
    need = ["Open", "High", "Low", "Close"]
    if df is None or df.empty or not set(need).issubset(df.columns):
        return None
    d = df.dropna(subset=need).tail(cfg.max_bars)
    n, L = len(d), int(cfg.swing_len)
    if n < max(3 * L, 40):
        return None

    o = d["Open"].to_numpy(float)
    h = d["High"].to_numpy(float)
    l = d["Low"].to_numpy(float)
    c = d["Close"].to_numpy(float)
    v = d["Volume"].fillna(0).to_numpy(float) if "Volume" in d.columns else np.zeros(n)
    mt = max(float(mintick), 1e-9)
    k_imp = float(cfg.min_impulse_atr)

    # ---- métricas por barra ------------------------------------------------
    atr_raw = _rma_atr(h, l, c, 14)
    atr = np.where(np.isfinite(atr_raw), atr_raw, np.maximum(h - l, mt * 10.0))
    span = np.maximum(h - l, mt)
    vol_sma = pd.Series(v).rolling(20).mean().to_numpy()
    has_vol = (v > 0) & np.isfinite(vol_sma) & (vol_sma > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(has_vol, v / vol_sma, span / np.maximum(atr, mt))
    act_norm = np.clip(rel / 2.0, 0.0, 1.0)
    bw = np.where(has_vol, np.maximum(v, 1e-6), np.maximum(rel, 0.1))

    absd = np.abs(np.diff(c, prepend=c[0]))
    path = pd.Series(absd).rolling(10).sum().to_numpy()
    net = np.zeros(n)
    net[10:] = np.abs(c[10:] - c[:-10])
    with np.errstate(divide="ignore", invalid="ignore"):
        er = np.where(np.isfinite(path) & (path > 0), np.clip(net / path * 100.0, 0.0, 100.0), 0.0)
    er_norm = np.clip(er / 55.0, 0.0, 1.0)

    bull_share = np.clip((c - l) / span, 0.0, 1.0)
    bear_share = np.clip((h - c) / span, 0.0, 1.0)
    bull_q = np.round(np.clip((0.40 * bull_share + 0.35 * er_norm + 0.25 * act_norm) * 100.0
                              * np.where(c > o, 1.0, 0.85), 0.0, 100.0), 1)
    bear_q = np.round(np.clip((0.40 * bear_share + 0.35 * er_norm + 0.25 * act_norm) * 100.0
                              * np.where(c < o, 1.0, 0.85), 0.0, 100.0), 1)

    c5 = np.where(np.arange(n) >= 5, np.roll(c, 5), c)
    move5 = (c - c5) / np.maximum(atr, mt)
    bear_crash = (move5 < -3.6) & (c < o)
    bull_crash = (move5 > 3.6) & (c > o)

    hlc3 = (h + l + c) / 3.0
    ph, pl = _pivots(h, l, L)

    # ---- motores -----------------------------------------------------------
    engines = [_Engine(i, *p) for i, p in enumerate(PROFILES)]
    engines.append(_Engine(6, "Custom Thresholds", cfg.custom_band, cfg.custom_band + 1.0,
                           cfg.custom_er, 50.0, 1.00, 0.35, 0.00))

    bull, bear = _Anchor(1), _Anchor(-1)
    bias = 0
    rec_avwap = np.full(n, np.nan)
    rec_std = np.full(n, np.nan)
    rec_bias = np.zeros(n, dtype=int)
    rec_anc = np.full(n, -1, dtype=int)

    for i in range(n):
        hi, lo, cl, op, a_t = h[i], l[i], c[i], o[i], atr[i]

        # A) resolve planos abertos --------------------------------------------
        for e in engines:
            e.ev_take = 0
            e.ev_skip = 0
            e.ev_tp = [False, False, False]
            e.ev_sl = False
            p = e.active
            if p is not None and p.status == 0 and i > p.entry_bar:
                _resolve(e, p, i, hi, lo, cl, cfg, mt)

        # B) atualiza AVWAPs ativos --------------------------------------------
        for side, a in ((0, bull), (1, bear)):
            if not a.active:
                continue
            w, p3 = bw[i], hlc3[i]
            a.swp += w * p3
            a.swp2 += w * p3 * p3
            a.sw += w
            a.avwap = a.swp / max(a.sw, 1e-9)
            var = max(0.0, a.swp2 / max(a.sw, 1e-9) - a.avwap * a.avwap)
            a.std = max(np.sqrt(var), a_t * 0.25)
            ext = hi if a.d == 1 else lo
            if np.isnan(a.imp) or ext * a.d >= a.imp * a.d:
                a.imp, a.imp_bar = ext, i
            if not a.armed and (a.imp - a.price) * a.d >= k_imp * a_t:
                a.armed = True
            if (cl - a.price) * a.d < 0 or (cl - a.avwap) * a.d < -2.6 * a.std:
                a.active = False
                a.armed = False
                for e in engines:
                    e.zone[side] = False

        # C) semeia novas âncoras (reconstrução exata a partir do pivô) --------
        pbar = i - L
        if pbar >= 0:
            for side, a, pv in ((0, bull, pl[i]), (1, bear, ph[i])):
                if np.isnan(pv):
                    continue
                dd = a.d
                opp = hi if dd == 1 else lo
                replace = (
                    (not a.active)
                    or (pv - a.price) * dd < 0
                    or engines[0].pb_used[side] >= cfg.max_pb
                    or (a.armed and (pv - a.price) * dd > 0 and (opp - pv) * dd >= k_imp * a_t)
                )
                if not (replace and (cl - pv) * dd > 0):
                    continue
                swp = swp2 = sw = 0.0
                best = hi if dd == 1 else lo
                best_bar = i
                for k in range(L, -1, -1):
                    j = i - k
                    if has_vol[i]:
                        wk = max(v[j], 1e-6)
                    else:
                        wk = max(max(h[j] - l[j], mt) / max(a_t, mt), 0.1)
                    pk = hlc3[j]
                    swp += wk * pk
                    swp2 += wk * pk * pk
                    sw += wk
                    extj = h[j] if dd == 1 else l[j]
                    if extj * dd >= best * dd:
                        best, best_bar = extj, j
                a.active = True
                a.bar = pbar
                a.price = pv
                a.swp, a.swp2, a.sw = swp, swp2, sw
                a.avwap = swp / max(sw, 1e-9)
                a.std = max(np.sqrt(max(0.0, swp2 / max(sw, 1e-9) - a.avwap ** 2)), a_t * 0.25)
                a.imp, a.imp_bar = best, best_bar
                a.armed = (best - pv) * dd >= k_imp * a_t
                for e in engines:
                    e.zone[side] = False
                    e.pb_ext[side] = NAN
                    e.pb_bar[side] = pbar
                    e.pb_used[side] = 0

        # viés estrutural dominante ---------------------------------------------
        bu, be_ = bull.active and bull.armed, bear.active and bear.armed
        if bu and not be_:
            bias = 1
        elif be_ and not bu:
            bias = -1
        elif bu and be_:
            bias = 1 if bull.bar >= bear.bar else -1
        elif bull.active:
            bias = 1
        elif bear.active:
            bias = -1
        else:
            bias = 0

        # D) pullback + reclaim em cada perfil -----------------------------------
        prev_high = h[i - 1] if i > 0 else hi
        prev_low = l[i - 1] if i > 0 else lo
        for e in engines:
            open_dir = e.active.dir if (e.active is not None and e.active.status == 0) else -99
            take = 0
            for side, a in ((0, bull), (1, bear)):
                dd = a.d
                if side == 1 and take == 1:
                    continue
                if not (a.active and a.armed and e.pb_used[side] < cfg.max_pb and np.isfinite(a.avwap)):
                    continue
                near = a.avwap + dd * e.band * a.std
                deep = a.avwap - dd * e.outer * a.std
                touch = lo <= near if dd == 1 else hi >= near
                inside = hi < a.imp if dd == 1 else lo > a.imp
                if touch and (cl - deep) * dd >= 0 and (cl - a.price) * dd > 0 and inside:
                    ext = lo if dd == 1 else hi
                    if not e.zone[side]:
                        e.zone[side] = True
                        e.pb_ext[side] = ext
                        e.pb_bar[side] = i
                    elif np.isfinite(e.pb_ext[side]) and (ext < e.pb_ext[side] if dd == 1 else ext > e.pb_ext[side]):
                        e.pb_ext[side] = ext
                elif (cl - deep) * dd < 0:
                    e.zone[side] = False

                if dd == 1:
                    reclaim = e.zone[0] and cl > a.avwap and cl > op and cl >= prev_high - 0.20 * a_t
                else:
                    reclaim = e.zone[1] and cl < a.avwap and cl < op and cl <= prev_low + 0.20 * a_t
                if not (reclaim and open_dir != dd):
                    continue

                leg = max(abs(a.imp - a.price), a_t * 0.5)
                pb_ext = e.pb_ext[side] if np.isfinite(e.pb_ext[side]) else (lo if dd == 1 else hi)
                depth = (a.imp - pb_ext) * dd / leg
                qual = bull_q[i] if dd == 1 else bear_q[i]
                crash = bear_crash[i] if dd == 1 else bull_crash[i]
                ok = (er[i] >= e.min_er and qual >= e.min_qual and rel[i] >= e.min_rel_act
                      and 0.12 <= depth <= 0.85 and not crash)
                if ok:
                    take = dd
                    e.ev_take = dd
                    e.last_dir = dd
                    e.last_sig_bar = i
                    e.last_text = f"{'BUY' if dd == 1 else 'SELL'} (AVWAP · {qual:.0f}%)"
                else:
                    e.ev_skip = dd
                    e.zone[side] = False
                    e.last_sig_bar = i
                    e.last_text = f"SKIP (CHOP · {er[i]:.0f}%)"

            # E) abre plano no TAKE confirmado ------------------------------------
            if take == 0:
                continue
            side = 0 if take == 1 else 1
            a = bull if take == 1 else bear
            if e.active is not None and e.active.status == 0:
                _close_on_flip(e, e.active, i, cl, mt)

            entry = cl
            eff_sl = cfg.sl_buffer_atr * e.sl_scale
            if take == 1:
                pb_low = e.pb_ext[0] if np.isfinite(e.pb_ext[0]) else lo
                raw_sl = min(pb_low, a.avwap - e.band * a.std) - eff_sl * a_t
            else:
                pb_high = e.pb_ext[1] if np.isfinite(e.pb_ext[1]) else hi
                raw_sl = max(pb_high, a.avwap + e.band * a.std) + eff_sl * a_t
            risk = min(max(abs(entry - raw_sl), a_t * e.min_risk_atr), a_t * 3.0)
            final_sl = entry - take * risk
            tp1 = entry + take * 1.0 * risk
            tp2 = entry + take * 2.0 * risk
            tp3 = entry + take * 3.0 * risk
            tp2_r, tp3_r, is_mag = 2.0, 3.0, False
            if cfg.target_mode == "hybrid" and np.isfinite(a.imp):
                dist_r = (a.imp - entry) * take / risk
                if 1.3 <= dist_r <= 2.4:
                    tp2, tp2_r, is_mag = a.imp, round(dist_r, 1), True
                elif 2.4 < dist_r <= 4.5:
                    tp3, tp3_r, is_mag = a.imp, round(dist_r, 1), True

            pb_left = max(i - 12 if i >= 12 else i, e.pb_bar[side])
            if take == 1:
                pb_top = a.avwap + e.band * a.std
                pb_bot = min(lo, e.pb_ext[0] if np.isfinite(e.pb_ext[0]) else lo)
                sig_y = lo - a_t * 0.15
            else:
                pb_top = max(hi, e.pb_ext[1] if np.isfinite(e.pb_ext[1]) else hi)
                pb_bot = a.avwap - e.band * a.std
                sig_y = hi + a_t * 0.15

            plan = Plan(
                prof=e.id, dir=take, entry_bar=i, entry=entry, init_sl=final_sl, active_sl=final_sl,
                risk=risk, tp1=tp1, tp2=tp2, tp3=tp3, tp1_r=1.0, tp2_r=tp2_r, tp3_r=tp3_r,
                tp_is_mag=is_mag, qual=float(bull_q[i] if take == 1 else bear_q[i]),
                pb_left_bar=pb_left, pb_top=pb_top, pb_bot=pb_bot, signal_y=sig_y,
            )
            e.plans.append(plan)
            if len(e.plans) > 8:
                e.plans.pop(0)
            e.active = plan
            e.zone[side] = False
            e.pb_used[side] += 1

        # registro da curva do AVWAP ativo ---------------------------------------
        live = bull if bias == 1 else bear if bias == -1 else None
        rec_bias[i] = bias
        if live is not None:
            rec_avwap[i], rec_std[i], rec_anc[i] = live.avwap, live.std, live.bar

    # ---- seleção do perfil e montagem do resultado -----------------------------
    sel_idx = _select_engine(engines, cfg.mode)
    sel = engines[sel_idx]

    switched = np.zeros(n, dtype=bool)
    switched[1:] = (rec_bias[1:] != rec_bias[:-1]) | (rec_anc[1:] != rec_anc[:-1])
    recent = (n - 1 - np.arange(n)) <= RECENT_BARS
    ok = recent & ~switched & np.isfinite(rec_avwap) & (rec_bias != 0)
    bars = pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c}, index=d.index)
    bars["AVWAP"] = np.where(ok, rec_avwap, np.nan)
    bars["TOP"] = np.where(ok & np.isfinite(rec_std), rec_avwap + sel.band * rec_std, np.nan)
    bars["BOT"] = np.where(ok & np.isfinite(rec_std), rec_avwap - sel.band * rec_std, np.nan)

    table = []
    for e in engines:
        table.append({
            "id": e.id, "Perfil": e.name, "Trades": e.total, "W": e.wins, "L": e.losses,
            "Win Rate (%)": e.win_rate() if e.total else np.nan, "Net R": e.cum_r,
            "TP1": e.tp[0], "TP2": e.tp[1], "TP3": e.tp[2],
        })

    live = bull if bias == 1 else bear if bias == -1 else None
    since = (n - 1 - sel.last_sig_bar) if sel.last_sig_bar >= 0 else -1
    return AvptResult(
        bars=bars, n=n, bias=bias,
        avwap=float(rec_avwap[-1]) if np.isfinite(rec_avwap[-1]) else NAN,
        sigma_price=float(rec_std[-1]) if np.isfinite(rec_std[-1]) else NAN,
        er_pct=float(er[-1]), atr=float(atr[-1]), last_close=float(c[-1]),
        sel_idx=sel_idx, sel_name=sel.name, auto=cfg.mode == "auto",
        engines=table, plans=list(sel.plans), active_plan=sel.active,
        last_sig_text=sel.last_text, last_sig_dir=sel.last_dir, bars_since_sig=since,
        anchor_price=live.price if live else NAN, anchor_bar=live.bar if live else -1,
        imp_level=live.imp if live else NAN, band_sigma=sel.band,
        ev_take=sel.ev_take, ev_tp=list(sel.ev_tp), ev_sl=sel.ev_sl,
    )
