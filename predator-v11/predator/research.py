"""Statistical research primitives. Transparent estimators; no pretrained-model claims."""
from __future__ import annotations
from dataclasses import dataclass
import math
from collections import deque
from typing import Iterable

@dataclass(frozen=True)
class HawkesFit:
    mu: float
    alpha: float
    beta: float
    branching_ratio: float
    log_likelihood: float
    events: int
    duration: float

    def intensity(self, event_times: Iterable[float], at: float) -> float:
        return self.mu + self.alpha * sum(math.exp(-self.beta * (at-t)) for t in event_times if t <= at)


def fit_exponential_hawkes(event_times: Iterable[float], *, min_events: int = 30) -> HawkesFit | None:
    """Fit a stationary univariate exponential Hawkes process by bounded grid MLE.

    Event times must be seconds on one monotonic clock. The stability constraint
    alpha < beta is enforced. Returns None rather than inventing a fit on sparse data.
    """
    ts = sorted(float(t) for t in event_times)
    if len(ts) < min_events or any(not math.isfinite(t) for t in ts):
        return None
    start, end = ts[0], ts[-1]
    t = [x-start for x in ts]
    T = t[-1]
    if T <= 0:
        return None
    # Coarse but deterministic search; likelihood uses the exact exponential kernel.
    best = None
    n = len(t)
    for beta in (0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 3.0, 6.0):
        decays=[]; prev=0.0; last=0.0
        for ti in t:
            prev *= math.exp(-beta*(ti-last))
            decays.append(prev)
            prev += 1.0
            last=ti
        for ratio in (0.05,0.15,0.3,0.5,0.7,0.85,0.95):
            alpha=beta*ratio
            for base_fraction in (0.1,0.25,0.5,0.75,0.9):
                mu=(n/T)*(1-ratio)*base_fraction
                if mu <= 0: continue
                ll=0.0
                for d in decays:
                    lam=mu+alpha*d
                    if lam <= 0: ll=-math.inf; break
                    ll += math.log(lam)
                # Integral mu*T + alpha/beta * sum(1-exp(-beta*(T-ti)))
                compensator=mu*T+(alpha/beta)*sum(1-math.exp(-beta*(T-ti)) for ti in t)
                ll-=compensator
                if best is None or ll>best[0]: best=(ll,mu,alpha,beta)
    if best is None: return None
    ll,mu,alpha,beta=best
    return HawkesFit(mu,alpha,beta,alpha/beta,ll,n,T)


class CUSUMDetector:
    """Two-sided standardized CUSUM change detector."""
    def __init__(self, drift: float = 0.5, threshold: float = 5.0):
        if drift < 0 or threshold <= 0: raise ValueError('invalid CUSUM parameters')
        self.drift, self.threshold = drift, threshold
        self.pos = self.neg = 0.0
    def update(self, value: float) -> str | None:
        if not math.isfinite(value): return None
        self.pos=max(0.0,self.pos+value-self.drift)
        self.neg=min(0.0,self.neg+value+self.drift)
        if self.pos>self.threshold:
            self.pos=self.neg=0.0; return 'UPSHIFT'
        if self.neg < -self.threshold:
            self.pos=self.neg=0.0; return 'DOWNSHIFT'
        return None


class ProbabilityMonitor:
    """Rolling Brier score and calibration buckets for binary forecasts."""
    def __init__(self, capacity: int = 2000, buckets: int = 10):
        if capacity < 1 or buckets < 2: raise ValueError('invalid monitor dimensions')
        self.rows=deque(maxlen=capacity); self.buckets=buckets
    def add(self, probability: float, outcome: int):
        if not 0 <= probability <= 1 or outcome not in (0,1): raise ValueError('invalid forecast/outcome')
        self.rows.append((float(probability),int(outcome)))
    @property
    def brier(self):
        return sum((p-y)**2 for p,y in self.rows)/len(self.rows) if self.rows else None
    def calibration(self):
        result=[]
        for i in range(self.buckets):
            lo=i/self.buckets; hi=(i+1)/self.buckets
            group=[(p,y) for p,y in self.rows if lo <= p < hi or (i==self.buckets-1 and p==1)]
            if group: result.append({'lower':lo,'upper':hi,'count':len(group),'mean_probability':sum(p for p,_ in group)/len(group),'observed_rate':sum(y for _,y in group)/len(group)})
        return result


class RegimeClassifier:
    """Causal rolling volatility/trend classifier; uses only observations so far."""
    def __init__(self, window: int = 60):
        if window < 10: raise ValueError('window must be >= 10')
        self.returns=deque(maxlen=window)
    def update(self, close: float, previous_close: float | None):
        if previous_close and close>0 and previous_close>0:
            self.returns.append(math.log(close/previous_close))
        if len(self.returns)<10: return 'WARMUP'
        vals=list(self.returns); mean=sum(vals)/len(vals)
        vol=math.sqrt(sum((x-mean)**2 for x in vals)/len(vals))
        drift=abs(sum(vals))
        if vol>0.002: return 'HIGH_VOL'
        if drift>vol*math.sqrt(len(vals))*0.8: return 'TREND'
        return 'RANGE'
