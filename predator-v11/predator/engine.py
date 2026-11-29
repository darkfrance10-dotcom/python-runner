import asyncio, time, logging
from .config import CONFIG
from .storage import Store
from .features import FeatureEngine
from .agents import RadarAgent,FlowAgent,LiquidityAgent,QuantAgent,PredictorAgent,MemoryAgent,MacroAgent,ExecutionAgent,ArbiterAgent
from .risk import Survivor
from .execution import PaperBroker
from .exchange import BinanceFeed

log=logging.getLogger('predator')
class PredatorEngine:
    def __init__(self,cfg=CONFIG):
        self.cfg=cfg; self.store=Store(cfg.db_path); self.features={s:FeatureEngine() for s in cfg.symbols}; self.quotes={}; self.latest={}; self.paused=False; self.running=True
        self.radar=RadarAgent(); self.flow=FlowAgent(); self.liquidity=LiquidityAgent(); self.quant=QuantAgent(); self.predictor=PredictorAgent(); self.memory=MemoryAgent(); self.macro=MacroAgent(); self.planner=ExecutionAgent(); self.arbiter=ArbiterAgent(cfg.min_score); self.survivor=Survivor(cfg); self.broker=PaperBroker(cfg)
        self.feed=BinanceFeed(cfg,self.on_market,lambda e:log.error('feed: %s',e)); self.queue=asyncio.Queue(maxsize=20000)
        self._last_snapshot=0  # throttle snapshots (voir process) : 1/min suffit
    async def on_market(self,symbol,kind,data):
        try:self.queue.put_nowait((symbol,kind,data))
        except asyncio.QueueFull: log.error('Market event queue full; event dropped for %s',symbol)
    async def process(self,symbol,kind,d):
        # Stockage allégé (29 nov.) : les vues de carnet (~27/s, ~2 Ko chacune)
        # faisaient gonfler la base à 1 Go en un run et GitHub refuse les
        # fichiers >100 Mo — la base du run de nuit n'a jamais pu être commitée.
        # On ne garde que les trades (audit du flux), les signaux d'action et
        # les snapshots throttlés : ~10 Mo par run. Rien ne lit `events` au
        # runtime (write-only), le trading n'est pas touché.
        if kind=='trade': self.store.event(symbol,kind,d)
        fe=self.features[symbol]
        if kind=='trade': fe.add_trade(d['price'],d['qty'],d['buyer_maker'],d['ts'])
        else:
            self.quotes[symbol]=(d['bid'],d['ask']); self.latest[symbol]=d
            closed=self.broker.mark(symbol,d['bid'],d['ask'])
            if closed:
                self.survivor.register_pnl(closed['pnl']); self.memory.observe(closed['pnl']); self.store.trade(closed['position'],closed['exit'],closed['pnl'],closed['reason'],closed['closed'])
        if kind!='book' or self.paused:return
        f=fe.calculate(d)
        if not f:return
        radar=self.radar.assess(f); flow=self.flow.assess(f); liq=self.liquidity.assess(f); q=self.quant.assess(f); pred=self.predictor.predict(f,q)
        atr=max(f['mid']*max(f['realized_vol'],.00015)*2, f['mid']*.0003)
        side='BUY' if q['quant_score']>=0 else 'SELL'; plan=self.planner.plan(side,f['mid'],atr,self.cfg.stop_atr_mult,self.cfg.target_r_mult)
        sig=self.arbiter.decide(symbol,f,q,pred,plan); self.latest[symbol]['analysis']={'radar':radar,'flow':flow,'liquidity':liq,'quant':q,'prediction':pred,'macro':self.macro.assess()}
        if sig.action in ('BUY','SELL'): self.store.signal(sig)  # WAIT = bruit (~27/s), non stocké
        if sig.action in ('BUY','SELL'):
            ok,reason=self.survivor.approve(sig,self.broker.equity,self.broker.positions)
            if ok:
                qty=self.survivor.size(self.broker.equity,f['mid'],sig.stop,sig.action,self.broker.exposure())
                p=self.broker.open(sig,qty,d['bid'],d['ask'])
                if p:self.survivor.opened(symbol); log.info('PAPER OPEN %s %s qty=%.6f entry=%.4f score=%.3f',symbol,p.side,p.qty,p.entry,sig.score)
            else: log.info('SURVIVOR veto %s: %s',symbol,reason)
        now=time.time()
        if now-self._last_snapshot>=60:  # snapshot toutes les 60 s, pas à chaque tick
            self._last_snapshot=now
            self.store.snapshot(self.broker.equity,self.broker.cash,self.survivor.daily_realized,(self.survivor.peak-self.broker.equity)/self.survivor.peak if self.survivor.peak else 0,{'positions':list(self.broker.positions)})
    async def worker(self):
        while self.running:
            item=await self.queue.get()
            try: await self.process(*item)
            except Exception: log.exception('event processing failure')
            finally:self.queue.task_done()
    async def run(self):
        worker=asyncio.create_task(self.worker()); feed=asyncio.create_task(self.feed.run())
        try: await asyncio.gather(worker,feed)
        finally:self.running=False; self.feed.stop(); worker.cancel(); feed.cancel()
    def stop(self):self.running=False;self.feed.stop()
