class BookSyncError(RuntimeError): pass

class OrderBook:
    """Sequenced Binance USD-M local book: REST snapshot + diff depth U/u/pu."""
    def __init__(self, levels=20):
        self.levels=levels; self.bids={}; self.asks={}; self.last_update_id=None; self.valid=False; self.buffer=[]; self.first_update=True
    def buffer_event(self, event): self.buffer.append(event)
    def load_snapshot(self, snapshot):
        self.bids={float(p):float(q) for p,q in snapshot['bids'] if float(q)>0}
        self.asks={float(p):float(q) for p,q in snapshot['asks'] if float(q)>0}
        self.last_update_id=int(snapshot['lastUpdateId']); self.valid=True; self.first_update=True
        pending=sorted(self.buffer,key=lambda x:int(x['u'])); self.buffer=[]
        for ev in pending:
            if int(ev['u']) <= self.last_update_id: continue
            if int(ev['U']) <= self.last_update_id+1 <= int(ev['u']): self.apply(ev, first=True)
            elif self.last_update_id and int(ev['U']) > self.last_update_id+1: self.valid=False; raise BookSyncError('Gap while bootstrapping; snapshot required again')
        return self.valid
    def apply(self, ev, first=False):
        if not self.valid: raise BookSyncError('Book is not initialized')
        U,u=int(ev['U']),int(ev['u']); pu=int(ev.get('pu', self.last_update_id))
        if u <= self.last_update_id: return False
        if first or self.first_update:
            if not (U <= self.last_update_id <= u):
                if u < self.last_update_id: return False
                self.valid=False; raise BookSyncError('Initial update does not bridge snapshot')
            self.first_update=False
        elif pu != self.last_update_id:
            self.valid=False; raise BookSyncError(f'Update sequence gap: pu={pu}, local={self.last_update_id}')
        for p,q in ev.get('b',[]):
            p=float(p); q=float(q)
            if q==0: self.bids.pop(p,None)
            else: self.bids[p]=q
        for p,q in ev.get('a',[]):
            p=float(p); q=float(q)
            if q==0: self.asks.pop(p,None)
            else: self.asks[p]=q
        self.last_update_id=u
        return True
    def view(self):
        bids=sorted(self.bids.items(),reverse=True)[:self.levels]; asks=sorted(self.asks.items())[:self.levels]
        if not bids or not asks: return None
        return {'bids':bids,'asks':asks,'bid':bids[0][0],'ask':asks[0][0],'bid_qty':bids[0][1],'ask_qty':asks[0][1]}
