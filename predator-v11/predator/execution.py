import time
from .models import Position
class PaperBroker:
    def __init__(self,cfg):
        self.cfg=cfg; self.cash=cfg.initial_capital; self.positions={}; self.closed=[]; self.realized=0.0
    @property
    def equity(self): return self.cash + sum(self.mark_value(p) for p in self.positions.values())
    def mark_value(self,p): return p.unrealized
    def exposure(self): return sum(p.qty*p.entry for p in self.positions.values())
    def mark(self,symbol,bid,ask):
        p=self.positions.get(symbol)
        if not p:return None
        px=bid if p.side=='BUY' else ask
        p.unrealized=(px-p.entry)*p.qty*(1 if p.side=='BUY' else -1)
        if (p.side=='BUY' and (bid<=p.stop or bid>=p.target)) or (p.side=='SELL' and (ask>=p.stop or ask<=p.target)):
            reason='STOP' if (p.side=='BUY' and bid<=p.stop) or (p.side=='SELL' and ask>=p.stop) else 'TARGET'
            return self.close(symbol,px,reason)
        return None
    def open(self,sig,qty,bid,ask):
        if qty<=0 or sig.symbol in self.positions:return None
        slip=self.cfg.slippage_bps/10000
        px=ask*(1+slip) if sig.action=='BUY' else bid*(1-slip)
        fee=px*qty*self.cfg.fee_rate
        p=Position(sig.symbol,sig.action,qty,px,sig.stop,sig.target,fee,time.time(),sig.score)
        self.cash-=fee; self.positions[sig.symbol]=p
        return p
    def close(self,symbol,reference,reason='MANUAL'):
        p=self.positions.pop(symbol,None)
        if not p:return None
        slip=self.cfg.slippage_bps/10000
        px=reference*(1-slip) if p.side=='BUY' else reference*(1+slip)
        gross=(px-p.entry)*p.qty*(1 if p.side=='BUY' else -1)
        fee=px*p.qty*self.cfg.fee_rate
        net=gross-fee-p.entry_fee
        self.cash+=net; self.realized+=net
        row={'position':p,'exit':px,'pnl':net,'reason':reason,'closed':time.time()}; self.closed.append(row)
        return row
    def close_all(self,quotes,reason='CLOSE_ALL'):
        return [r for s in list(self.positions) if s in quotes for r in [self.close(s,quotes[s][0 if self.positions[s].side=='BUY' else 1],reason)] if r]
