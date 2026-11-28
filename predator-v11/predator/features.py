import math, statistics, time
from collections import deque
from .research import fit_exponential_hawkes, RegimeClassifier, CUSUMDetector

def entropy(values, bins=8):
    if len(values)<4: return 0.0
    lo,hi=min(values),max(values)
    if hi<=lo: return 0.0
    counts=[0]*bins
    for v in values: counts[min(bins-1,int((v-lo)/(hi-lo)*bins))]+=1
    n=len(values); return -sum((c/n)*math.log(c/n) for c in counts if c)/math.log(bins)

class FeatureEngine:
    def __init__(self, max_trades=500):
        self.trades=deque(maxlen=max_trades); self.mids=deque(maxlen=300); self.event_gaps=deque(maxlen=100); self.last_event=None
        self.regimes=RegimeClassifier(); self.cusum=CUSUMDetector(drift=.5, threshold=5.0); self._hawkes=None; self._hawkes_at=0.0; self._last_regime='WARMUP'
    def add_trade(self, price, qty, buyer_maker, ts):
        signed=-qty if buyer_maker else qty
        self.trades.append((ts,price,qty,signed)); self.mids.append(price)
        if self.last_event is not None: self.event_gaps.append(max(0,ts-self.last_event))
        self.last_event=ts
    def calculate(self, book):
        if not book or not book['bids'] or not book['asks']: return {}
        bid,ask=book['bid'],book['ask']; mid=(bid+ask)/2
        spread=(ask-bid)/mid if mid else 1
        bdepth=sum(q for _,q in book['bids']); adepth=sum(q for _,q in book['asks']); depth_imb=(bdepth-adepth)/(bdepth+adepth+1e-12)
        recent=list(self.trades)[-100:]; buy=sum(x[3] for x in recent); total=sum(x[2] for x in recent); flow=buy/(total+1e-12)
        prices=[x[1] for x in recent]; signed=[x[3] for x in recent]
        ret=(prices[-1]/prices[0]-1) if len(prices)>1 and prices[0] else 0
        # A simple price response / absorption proxy, not a claim of hidden orders.
        flow_strength=sum(signed)/(sum(abs(x) for x in signed)+1e-12)
        absorption=-flow_strength if abs(flow_strength)>.25 and abs(ret)<.00015 else 0.0
        mids=list(self.mids); rets=[mids[i]/mids[i-1]-1 for i in range(1,len(mids)) if mids[i-1]]
        if mids:
            self._last_regime=self.regimes.update(mids[-1], mids[-2] if len(mids)>1 else None)
        # Hawkes MLE is deliberately throttled: it is research context, not a hot-path trigger.
        now=time.time()
        if now-self._hawkes_at>=10.0:
            self._hawkes=fit_exponential_hawkes([x[0] for x in list(self.trades)[-250:]], min_events=30)
            self._hawkes_at=now
        vol=statistics.pstdev(rets[-60:]) if len(rets)>2 else 0
        ent=entropy(rets[-100:])
        gaps=list(self.event_gaps); intensity=1/(statistics.mean(gaps)+1e-6) if gaps else 0
        micro=(ask*bdepth+bid*adepth)/(bdepth+adepth+1e-12)
        micro_displacement=(micro-mid)/mid if mid else 0
        regime='HIGH_VOL' if vol>0.0008 else ('TREND' if self._last_regime=='TREND' or abs(ret)>.0004 else ('RANGE' if self._last_regime!='WARMUP' else 'WARMUP'))
        hawkes_intensity=self._hawkes.intensity([x[0] for x in list(self.trades)[-250:]], now) if self._hawkes else 0.0
        return {'mid':mid,'spread':spread,'depth_imbalance':depth_imb,'flow_imbalance':flow,'flow_strength':flow_strength,'price_response':ret,'absorption_proxy':absorption,'realized_vol':vol,'entropy':ent,'event_intensity_proxy':intensity,'hawkes_intensity':hawkes_intensity,'hawkes_branching_ratio':self._hawkes.branching_ratio if self._hawkes else None,'microprice_displacement':micro_displacement,'regime':regime,'trade_count':len(recent),'bid_depth':bdepth,'ask_depth':adepth}
