import math, time
from .models import Signal

class RadarAgent:
    def assess(self, f):
        return {'market_active': bool(f) and f.get('spread',1)<.003, 'regime':f.get('regime','UNKNOWN')}
class FlowAgent:
    def assess(self,f): return {'flow':f.get('flow_imbalance',0.0),'absorption':f.get('absorption_proxy',0.0)}
class LiquidityAgent:
    def assess(self,f): return {'book_imbalance':f.get('depth_imbalance',0.0),'microprice':f.get('microprice_displacement',0.0),'spread_ok':f.get('spread',1)<.0015}
class QuantAgent:
    def assess(self,f):
        # Transparent baseline; robust scaling and bounded contribution.
        raw=.42*f.get('flow_imbalance',0)+.28*f.get('depth_imbalance',0)+.20*(f.get('microprice_displacement',0)*1000)+.10*f.get('absorption_proxy',0)
        return {'quant_score':max(-1,min(1,raw)), 'volatility':f.get('realized_vol',0), 'entropy':f.get('entropy',0)}
class PredictorAgent:
    def predict(self,f,q):
        score=q['quant_score']; vol=f.get('realized_vol',0)
        # Conservative heuristic probability; not a trained/calibrated ML model.
        p_up=max(.05,min(.95,.5+.34*score)); p_down=1-p_up
        expected=score*max(vol,.00015)*2.5
        return {'p_up':p_up,'p_down':p_down,'expected_move':expected,'uncertainty':1-abs(p_up-.5)*2}
class MemoryAgent:
    def __init__(self): self.outcomes=[]
    def observe(self,pnl): self.outcomes.append(float(pnl)); self.outcomes=self.outcomes[-500:]
    def stats(self):
        if not self.outcomes:return {'observations':0,'recent_win_rate':None}
        return {'observations':len(self.outcomes),'recent_win_rate':sum(x>0 for x in self.outcomes)/len(self.outcomes)}
class MacroAgent:
    def assess(self): return {'status':'NOT_CONNECTED','note':'No macro feed configured; no macro claims used in decisions.'}
class ExecutionAgent:
    def plan(self, side, mid, atr, stop_mult, target_r):
        risk=max(atr*stop_mult,mid*.0008)
        return {'entry_reference':mid,'stop':mid-risk if side=='BUY' else mid+risk,'target':mid+risk*target_r if side=='BUY' else mid-risk*target_r,'risk_distance':risk}
class ArbiterAgent:
    def __init__(self,min_score=.62): self.min_score=min_score
    def decide(self,symbol,f,q,p,plan):
        side='BUY' if q['quant_score']>0 else 'SELL'
        strength=abs(q['quant_score']); directional=p['p_up'] if side=='BUY' else p['p_down']
        score=.55*strength+.45*directional
        if not f or f.get('spread',1)>.0015 or abs(q['quant_score'])<.12: action='WAIT'
        elif score>=self.min_score: action=side
        else: action='WAIT'
        return Signal(symbol,action,score,p['p_up'],p['p_down'],p['expected_move'],plan['stop'],plan['target'],f"score={score:.3f}; q={q['quant_score']:.3f}; regime={f.get('regime')}",time.time(),f)
