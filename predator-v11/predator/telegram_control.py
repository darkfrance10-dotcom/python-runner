import asyncio, requests, time, logging
log=logging.getLogger('predator.telegram')
class TelegramController:
    def __init__(self,engine,token,allowed):self.engine=engine;self.token=token;self.allowed=set(str(x) for x in allowed);self.offset=0;self.base=f'https://api.telegram.org/bot{token}'
    def send(self,chat,text):
        try:requests.post(self.base+'/sendMessage',json={'chat_id':chat,'text':text},timeout=8)
        except Exception:log.exception('Telegram send failed')
    def handle(self,m):
        chat=m.get('chat',{}).get('id'); user=str(m.get('from',{}).get('id','')); cmd=(m.get('text') or '').split()[0].lower()
        if user not in self.allowed:return
        e=self.engine; b=e.broker
        if cmd in ['/start','/help']:
            out='PREDATOR PAPER\n/status /dashboard /balance /positions /performance /profit /history /analysis /signals /market /opportunities /confidence /risk /drawdown /exposure /pause /resume /closeall /shutdown /daily /weekly'
        elif cmd=='/status':out=f"Running={e.running} paused={e.paused} equity=${b.equity:.2f} cash=${b.cash:.2f} positions={len(b.positions)} queue={e.queue.qsize()}"
        elif cmd in ['/balance','/profit']:out=f"Equity ${b.equity:.2f}\nCash ${b.cash:.2f}\nRealized PnL ${b.realized:.2f}"
        elif cmd=='/positions':out='\n'.join(f"{p.symbol} {p.side} qty={p.qty:.6f} entry={p.entry:.4f} uPnL={p.unrealized:.3f}" for p in b.positions.values()) or 'No open positions'
        elif cmd in ['/performance','/daily','/weekly']:
            wins=sum(x['pnl']>0 for x in b.closed); n=len(b.closed);out=f"Closed={n} win_rate={(wins/n*100 if n else 0):.1f}% realized=${b.realized:.2f} memory={e.memory.stats()}"
        elif cmd in ['/history','/report']:out='\n'.join(f"{x['position'].symbol} {x['reason']} net={x['pnl']:.3f}" for x in b.closed[-10:]) or 'No closed trades'
        elif cmd in ['/analysis','/signals','/market','/opportunities','/confidence']:
            out='\n'.join(f"{s}: {v.get('analysis','No analysis yet')}" for s,v in e.latest.items()) or 'No market analysis yet'
        elif cmd in ['/risk','/drawdown','/exposure']:out=f"Daily PnL={e.survivor.daily_realized:.2f} halted={e.survivor.halted} reason={e.survivor.reason} exposure={b.exposure():.2f}"
        elif cmd=='/pause':e.paused=True;out='Engine paused: new entries disabled; position monitoring continues.'
        elif cmd=='/resume':e.paused=False;out='New paper entries resumed.'
        elif cmd=='/closeall':
            rows=b.close_all(e.quotes)
            for r in rows:e.survivor.register_pnl(r['pnl']);e.store.trade(r['position'],r['exit'],r['pnl'],r['reason'],r['closed'])
            out=f'Closed {len(rows)} simulated positions.'
        elif cmd=='/shutdown':e.stop();out='Paper engine shutdown requested.'
        elif cmd=='/restart':out='Restart requires the process supervisor; no hidden process will be spawned.'
        elif cmd=='/dashboard':out='Start dashboard with: streamlit run dashboard.py'
        else:out='Unknown command. Use /help.'
        self.send(chat,out[:3900])
    async def run(self):
        while self.engine.running:
            try:
                data=await asyncio.to_thread(lambda:requests.get(self.base+'/getUpdates',params={'offset':self.offset,'timeout':25},timeout=30).json())
                for u in data.get('result',[]):self.offset=u['update_id']+1;self.handle(u.get('message',{}))
            except Exception as ex:log.warning('Telegram polling error: %s',ex);await asyncio.sleep(4)
