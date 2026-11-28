import streamlit as st
from predator.config import CONFIG
from predator.storage import Store
st.set_page_config(page_title='PROJECT PREDATOR',layout='wide')
st.title('PROJECT PREDATOR — Paper Trading Control')
st.caption('Public market data research | PAPER ONLY | Not a profitability claim')
s=Store(CONFIG.db_path)
a,b,c=st.columns(3)
trades=s.rows('trades',500); snaps=s.rows('snapshots',1); signals=s.rows('signals',20)
if snaps:
    x=snaps[0];a.metric('Latest equity',f"${x['equity']:.2f}");b.metric('Cash',f"${x['cash']:.2f}");c.metric('Daily realized P&L',f"${x['daily_pnl']:.2f}")
else: st.info('No engine snapshots yet. Start python -m predator first.')
st.subheader('Recent signals');st.dataframe(signals,use_container_width=True)
st.subheader('Closed paper trades');st.dataframe(trades,use_container_width=True)
st.subheader('Recent snapshots');st.dataframe(s.rows('snapshots',100),use_container_width=True)
