import tempfile, unittest, os
from types import SimpleNamespace
from predator.book import OrderBook, BookSyncError
from predator.config import Config
from predator.risk import Survivor
from predator.execution import PaperBroker
from predator.models import Signal

class CoreTests(unittest.TestCase):
 def cfg(self,**kw):
  d=dict(trading_mode='PAPER',live_enabled=False,initial_capital=1000,symbols=('BTCUSDT',),ws_url='x',rest_url='x',db_path=':memory:',fee_rate=.0004,slippage_bps=2,risk_per_trade=.005,max_daily_loss=.03,max_drawdown=.1,max_open_positions=3,max_gross_exposure=1.,stop_atr_mult=1.8,target_r_mult=2.,cooldown_seconds=60,min_score=.62,stale_seconds=8,book_levels=20,telegram_token='',telegram_users=())
  d.update(kw);return SimpleNamespace(**d)
 def test_book_sequence(self):
  b=OrderBook();b.load_snapshot({'lastUpdateId':10,'bids':[['99','2']],'asks':[['101','3']]})
  b.apply({'U':9,'u':11,'pu':8,'b':[['100','1']],'a':[]})
  self.assertEqual(b.view()['bid'],100)
 def test_book_gap_invalidates(self):
  b=OrderBook();b.load_snapshot({'lastUpdateId':10,'bids':[['99','2']],'asks':[['101','3']]})
  with self.assertRaises(BookSyncError):b.apply({'U':12,'u':12,'pu':11,'b':[],'a':[]})
  self.assertFalse(b.valid)
 def test_risk_sizing(self):
  c=self.cfg();r=Survivor(c);q=r.size(1000,100,99,'BUY',0);self.assertAlmostEqual(q,5)
 def test_paper_roundtrip_costs(self):
  c=self.cfg();b=PaperBroker(c);s=Signal('BTCUSDT','BUY',.8,.8,.2,.001,99,102,'test',features={'spread':.0001})
  p=b.open(s,1,99.9,100);self.assertIsNotNone(p);row=b.close('BTCUSDT',99,'test');self.assertLess(row['pnl'],0)
 def test_config_live_rejected(self):
  from predator.config import Config
  c=Config(live_enabled=True)
  with self.assertRaises(ValueError):c.validate()

if __name__=='__main__':unittest.main()
