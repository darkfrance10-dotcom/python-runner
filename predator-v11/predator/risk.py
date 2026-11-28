import time, datetime
class Survivor:
    def __init__(self,cfg):
        self.cfg=cfg; self.peak=cfg.initial_capital; self.day=datetime.date.today(); self.day_start=cfg.initial_capital; self.daily_realized=0.0; self.halted=False; self.reason=''; self.cooldowns={}
    def _roll_day(self,equity):
        today=datetime.date.today()
        if today!=self.day: self.day=today; self.day_start=equity; self.daily_realized=0; self.halted=False; self.reason=''
    def register_pnl(self,pnl): self.daily_realized+=pnl
    def approve(self,sig,equity,positions,now=None):
        now=now or time.time(); self._roll_day(equity); self.peak=max(self.peak,equity)
        if self.halted:return False,self.reason
        if self.day_start>0 and self.daily_realized<=-self.day_start*self.cfg.max_daily_loss:
            self.halted=True; self.reason='Daily loss limit'; return False,self.reason
        if self.peak>0 and (self.peak-equity)/self.peak>=self.cfg.max_drawdown:
            self.halted=True; self.reason='Maximum drawdown'; return False,self.reason
        if len(positions)>=self.cfg.max_open_positions:return False,'Maximum open positions'
        if sig.symbol in positions:return False,'Position already open'
        if now-self.cooldowns.get(sig.symbol,0)<self.cfg.cooldown_seconds:return False,'Cooldown'
        if sig.score<self.cfg.min_score:return False,'Score below threshold'
        if not sig.features or sig.features.get('spread',1)>.0015:return False,'Spread too wide'
        if sig.features.get('realized_vol',0)>.008:return False,'Volatility safety gate'
        return True,'APPROVED'
    def size(self,equity,entry,stop,side,exposure):
        distance=abs(entry-stop)
        if distance<=0:return 0
        risk_cash=equity*self.cfg.risk_per_trade
        qty=risk_cash/distance
        max_notional=max(0,equity*self.cfg.max_gross_exposure-exposure)
        return max(0,min(qty,max_notional/entry))
    def opened(self,symbol): self.cooldowns[symbol]=time.time()
