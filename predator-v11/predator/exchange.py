import asyncio, json, time
import requests, websockets
from .book import OrderBook, BookSyncError

class BinanceFeed:
    def __init__(self,cfg,on_market,on_error=None):
        self.cfg=cfg; self.on_market=on_market; self.on_error=on_error or (lambda e:None); self.books={s:OrderBook(cfg.book_levels) for s in cfg.symbols}; self.last_seen={s:0 for s in cfg.symbols}; self.running=True
    def snapshot(self,symbol):
        r=requests.get(self.cfg.rest_url+self.cfg.depth_path,params={'symbol':symbol,'limit':1000},timeout=10); r.raise_for_status(); return r.json()
    async def bootstrap(self,symbol):
        snap=await asyncio.to_thread(self.snapshot,symbol); self.books[symbol].load_snapshot(snap)
    async def run(self):
        streams=[]
        for s in self.cfg.symbols:
            x=s.lower(); streams += [f'{x}@aggTrade',f'{x}@depth@100ms']
        url=self.cfg.ws_url+'?streams='+'/'.join(streams)
        while self.running:
            try:
                for s in self.cfg.symbols: await self.bootstrap(s)
                async with websockets.connect(url,ping_interval=20,ping_timeout=20,max_queue=10000) as ws:
                    async for raw in ws:
                        if not self.running: break
                        msg=json.loads(raw); d=msg.get('data',{}); sym=d.get('s')
                        if sym not in self.books: continue
                        self.last_seen[sym]=time.time()
                        if 'a' in d and 'b' in d and 'U' in d:
                            try: self.books[sym].apply(d)
                            except BookSyncError:
                                self.books[sym].valid=False
                                await self.bootstrap(sym)
                                continue
                        elif 'p' in d and 'q' in d:
                            # trade payload: m=True means buyer was maker => aggressive sell
                            await self.on_market(sym,'trade',{'price':float(d['p']),'qty':float(d['q']),'buyer_maker':bool(d['m']),'ts':int(d['T'])/1000})
                        view=self.books[sym].view() if self.books[sym].valid else None
                        if view:
                            await self.on_market(sym,'book',{**view,'ts':time.time()})
            except asyncio.CancelledError: raise
            except Exception as e:
                self.on_error(str(e)); await asyncio.sleep(3)
    def stop(self): self.running=False
