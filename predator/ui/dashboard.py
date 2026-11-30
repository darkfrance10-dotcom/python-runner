"""Streamlit dashboard:  streamlit run predator/ui/dashboard.py   (reads data/state.json + data/predator.db; no demo data)."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import streamlit as st
import pandas as pd
from predator.ui import dashboard_data as D

STATE = os.getenv("STATE_PATH", "data/state.json"); DB = os.getenv("DB_PATH", "data/predator.db")
st.set_page_config(page_title="PROJECT PREDATOR", layout="wide")
st.title("PROJECT PREDATOR — PAPER trading research console")
st.caption("PAPER ONLY. Real public market data, simulated fills. Nothing here is evidence of live profitability.")
state, warn = D.load_state(STATE)
if warn: (st.error if state is None else st.warning)(warn)
if state is None: st.stop()
r = state["risk"]; s = state["stats"]
c = st.columns(6)
c[0].metric("Equity", f"${state['equity']:.2f}", f"{state['equity'] - state['initial']:+.2f}")
c[1].metric("Daily P&L", f"${r['daily_pnl']:.2f}", f"{r['daily_pnl_pct'] * 100:.2f}%")
c[2].metric("Drawdown", f"{r['drawdown'] * 100:.2f}%"); c[3].metric("Closed trades", s["trades"])
c[4].metric("Win rate", "n/a" if s["win_rate"] is None else f"{s['win_rate'] * 100:.1f}%"); c[5].metric("Profit factor", "n/a" if not s["profit_factor"] else f"{s['profit_factor']:.2f}")
(st.success if r["state"] == "ACTIVE" else st.error)(f"SURVIVOR: {r['state']} {r['reason']}")
t1, t2, t3, t4, t5, t6 = st.tabs(["Markets & predictions", "Opportunities", "Positions & orders", "Performance", "Agents & models", "Data & system health"])
with t1:
    rows = []
    for sym, d in state["symbols"].items():
        p = d.get("pred") or {}; h = d.get("hunter") or {}
        rows.append({"symbol": sym, "mid": d.get("mid"), "regime": d.get("regime"), "P(up)": p.get("p_up"), "P(down)": p.get("p_down"), "P(flat)": p.get("p_flat"), "uncertainty": p.get("uncertainty"),
                     "reliability": p.get("reliability"), "model": p.get("version"), "tier": h.get("tier"), "data quality": d.get("data_quality")})
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
with t2:
    st.write("Tier counts:", state["tiers"]); st.dataframe(pd.DataFrame(D.recent_opps(DB)), use_container_width=True)
with t3:
    st.subheader("Open positions"); st.dataframe(pd.DataFrame(state["positions"]), use_container_width=True)
    st.subheader("Working orders"); st.dataframe(pd.DataFrame(state["open_orders"]), use_container_width=True)
    st.subheader("Recent closed trades"); st.dataframe(pd.DataFrame(D.recent_trades(DB)), use_container_width=True)
with t4:
    eq = pd.DataFrame(D.equity_series(DB))
    if len(eq): eq["time"] = pd.to_datetime(eq["ts"], unit="s"); st.line_chart(eq.set_index("time")["equity"]); st.line_chart(eq.set_index("time")["drawdown"])
    st.write("Costs:", state["costs"])
with t5:
    st.dataframe(pd.DataFrame(state["agents"]), use_container_width=True); st.json(state["models"]); st.dataframe(pd.DataFrame(D.model_events(DB)), use_container_width=True)
with t6:
    st.dataframe(pd.DataFrame(state["quality"]).T, use_container_width=True); st.dataframe(pd.DataFrame(state["alerts"]), use_container_width=True)
time.sleep(2); st.rerun()
