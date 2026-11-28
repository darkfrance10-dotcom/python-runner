import math
from .config import Config
from .lpi import LPI
from .execution import PaperAccount
from .survivor import Survivor
from .arbiter import decide

def run(ticks, cfg=Config(), lpi=None, tp_bps=40.0, sl_bps=25.0):
    lpi = lpi or LPI(cfg.horizon)
    acct, sv = PaperAccount(cfg.initial_capital, cfg.fee if hasattr(cfg, "fee") else cfg.taker_fee), Survivor(cfg)
    pending, eq_curve, briers = None, [], []
    probs = []
    for t in ticks:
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
        # 3) predict + decide
        pu = lpi.step(t)
        if pu is None: continue
        probs.append(pu)
        if acct.pos or pending: continue
        spread_bps = (t.asks[0][0] - t.bids[0][0]) / t.mid * 1e4
        cost = 2 * cfg.taker_fee * 1e4 + spread_bps
        act, edge = decide(pu, cfg, tp_bps, sl_bps, cost)
        if act == "WAIT": continue
        side = 1 if act == "BUY" else -1
        q = sv.size(eq, acct.peak, t.mid, t.mid * sl_bps / 1e4, False)
        if q > 0: pending = (t.ts + cfg.latency_ticks, side, q)
    if acct.pos: acct.close(t, "end")
    return report(acct, eq_curve, cfg)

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
                fees=acct.fees_paid, net_pnl=acct.equity - cfg.initial_capital)
