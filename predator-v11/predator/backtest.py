import argparse, csv, math
from dataclasses import dataclass

def run_backtest(path, fee=.0004, slippage_bps=2, threshold=.0005):
    rows=[]
    with open(path,newline='') as f:
        for r in csv.DictReader(f):rows.append({k:float(r[k]) for k in ['open','high','low','close','volume']})
    cash=1000.; equity=1000.; peak=equity; trades=[]; position=None
    for i in range(25,len(rows)-1):
        w=rows[i-20:i]; close=rows[i]['close']; mean=sum(x['close'] for x in w)/len(w); momentum=close/w[0]['close']-1
        vol=sum(abs(w[j]['close']/w[j-1]['close']-1) for j in range(1,len(w)))/len(w)
        side='LONG' if momentum>threshold and close>mean else ('SHORT' if momentum < -threshold and close<mean else None)
        nxt=rows[i+1]['open']
        if position:
            ret=(nxt/position['entry']-1)*(1 if position['side']=='LONG' else -1)
            if abs(ret)>=max(.0015,vol*4) or i==len(rows)-2:
                pnl=position['notional']*(ret-fee*2-slippage_bps/10000*2);cash+=pnl;trades.append(pnl);position=None
        elif side:
            notional=cash*.25;position={'side':side,'entry':nxt*(1+slippage_bps/10000 if side=='LONG' else 1-slippage_bps/10000),'notional':notional}
        equity=cash;peak=max(peak,equity)
    wins=sum(x>0 for x in trades); gross_profit=sum(x for x in trades if x>0);gross_loss=-sum(x for x in trades if x<0)
    return {'trades':len(trades),'win_rate':wins/len(trades) if trades else 0,'net_pnl':sum(trades),'profit_factor':gross_profit/gross_loss if gross_loss else None,'ending_cash':cash,'max_drawdown_observed':None,'note':'Simplified next-bar OHLCV baseline; not L2 replay; stop/target path and funding are not modeled.'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--csv',required=True);p.add_argument('--symbol',default='BTCUSDT');a=p.parse_args();print({'symbol':a.symbol,**run_backtest(a.csv)})
if __name__=='__main__':main()
