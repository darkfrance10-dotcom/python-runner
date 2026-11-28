import math
from .config import Config
from .lpi import LPI
from .execution import PaperAccount
from .survivor import Survivor
from .arbiter import decide


def run(ticks, cfg=Config(), lpi=None, tp_bps=40.0, sl_bps=25.0,
        warmup_gate=True, day_ticks=20000, store=None, run_id="",
        save_every_ticks=0, save_name="default", details=False):
    """Event-driven backtest over core Ticks.

    Stage 10 addition: ``details=True`` returns a dict with the usual
    report plus ``ledger`` (per-trade dicts) and ``equity_curve`` — the
    Stage 10 walk-forward / regime-split / Monte Carlo code needs the
    trade list, and re-deriving it from the summary would be lossy.
    Default (``details=False``) returns exactly the Stage 2 report dict,
    so every existing caller is unaffected.

    Stage 2 additions (defaults keep the v0 call shape working):
    - ``warmup_gate``: while ``lpi.warmed_up`` is False the engine observes
      only — ``lpi.step`` still runs (learning continues) but no decision is
      taken and no order is queued. The cold model used to burn the Survivor
      daily-loss budget on coin-flip trades.
    - ``day_ticks``: simulated day length in ticks. At each boundary
      ``sv.new_day`` re-anchors the daily-loss budget and clears a daily-loss
      halt (max-drawdown stays latched). Without this a 40k-tick run is a
      single "day" and one bad morning ends the run.
    - ``store`` / ``save_every_ticks``: when a Stage 1 ``StateStore`` is
      passed, the LPI learned state is saved every ``save_every_ticks`` ticks
      and once at the end (shutdown save). ``run_id`` tags the saved rows.
      The demo script passes no store on purpose: it trains on synthetic
      data and must never pollute the production state.db.
    """
    lpi = lpi or LPI(cfg.horizon)
    acct, sv = PaperAccount(cfg.initial_capital, cfg.fee if hasattr(cfg, "fee") else cfg.taker_fee), Survivor(cfg)
    pending, eq_curve, briers = None, [], []
    probs = []
    n_ticks = 0
    for t in ticks:
        n_ticks += 1
        if day_ticks and n_ticks > 1 and (n_ticks - 1) % day_ticks == 0:
            sv.new_day(acct.equity)
        if store is not None and save_every_ticks and n_ticks % save_every_ticks == 0:
            from .persistence import save_lpi
            save_lpi(store, save_name, lpi, run_id)
        # 1) execute orders queued earlier (latency) on THIS tick's book
        if pending and t.ts >= pending[0]:
            _, side, qty = pending; pending = None
            e = t.asks[0][0] if side > 0 else t.bids[0][0]
            tp, sl = e * tp_bps / 1e4, e * sl_bps / 1e4
            acct.open(side, qty, t, e - side * sl, e + side * tp)
        # 2) manage open position
        if acct.pos:
            p = acct.pos
            hit_stop = (t.bids[0][0] <= p.stop) if p.side > 0 else (t.asks[0][0] >= p.stop)
            hit_tp = (t.bids[0][0] >= p.target) if p.side > 0 else (t.asks[0][0] <= p.target)
            if hit_stop: acct.close(t, "stop")
            elif hit_tp: acct.close(t, "target")
            elif t.ts - p.open_ts >= cfg.horizon: acct.close(t, "time")
        eq = acct.mark(t); eq_curve.append(eq)
        sv.check(eq, acct.peak)
        # 3) predict + decide (observe-only until the LPI warm-up gate opens)
        pu = lpi.step(t)
        if pu is None: continue
        probs.append(pu)
        if warmup_gate and not getattr(lpi, "warmed_up", True):
            continue
        if acct.pos or pending: continue
        spread_bps = (t.asks[0][0] - t.bids[0][0]) / t.mid * 1e4
        cost = 2 * cfg.taker_fee * 1e4 + spread_bps
        act, edge = decide(pu, cfg, tp_bps, sl_bps, cost)
        if act == "WAIT": continue
        side = 1 if act == "BUY" else -1
        q = sv.size(eq, acct.peak, t.mid, t.mid * sl_bps / 1e4, False)
        if q > 0: pending = (t.ts + cfg.latency_ticks, side, q)
    if acct.pos: acct.close(t, "end")
    if store is not None:
        from .persistence import save_lpi
        save_lpi(store, save_name, lpi, run_id)
    rep = report(acct, eq_curve, cfg)
    if details:
        rep = dict(rep)
        rep["ledger"] = [dict(x) for x in acct.ledger]
        rep["equity_curve"] = list(eq_curve)
    return rep

def report(acct, eq, cfg):
    L = acct.ledger; n = len(L)
    w = [x["pnl"] for x in L if x["pnl"] > 0]; l = [x["pnl"] for x in L if x["pnl"] <= 0]
    peak, mdd = eq[0], 0.0
    for v in eq:
        peak = max(peak, v); mdd = max(mdd, (peak - v) / peak)
    pn = [x["pnl"] for x in L]
    mean = sum(pn) / n if n else 0.0
    sd = math.sqrt(sum((x - mean) ** 2 for x in pn) / n) if n > 1 else 0.0
    return dict(trades=n, win_rate=len(w) / n if n else 0.0,
                profit_factor=(sum(w) / -sum(l)) if l and sum(l) < 0 else float("inf") if w else 0.0,
                expectancy=mean, avg_win=sum(w) / len(w) if w else 0.0, avg_loss=sum(l) / len(l) if l else 0.0,
                max_drawdown=mdd, trade_sharpe=mean / sd if sd else 0.0,
                fees=acct.fees_paid, net_pnl=acct.equity - cfg.initial_capital,
                first_trade_ts=L[0]["open_ts"] if L else None)
