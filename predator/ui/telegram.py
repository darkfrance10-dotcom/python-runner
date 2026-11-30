"""Telegram control center. Reads real engine state only. Token comes from the environment, never logged.

Security: allow-list of numeric user IDs (others are ignored and audited), per-user rate limiting, confirmation codes
for dangerous commands, JSONL audit log. The trading engine never depends on Telegram availability.
"""
from __future__ import annotations
import asyncio, json, logging, os, random, time
from collections import deque

log = logging.getLogger("predator.telegram")
DANGEROUS = {"/closeall", "/shutdown", "/restart"}
ALERT_KINDS = {"opportunity", "trade_open", "trade_close", "risk_warning", "risk_pause", "risk_halt", "data_gap", "liquidation", "error", "model_promote", "model_rollback", "entry_expired"}


class RedactFilter(logging.Filter):
    def __init__(self, token): super().__init__(); self.token = token
    def filter(self, record):
        if self.token: record.msg = str(record.msg).replace(self.token, "***"); record.args = tuple(str(a).replace(self.token, "***") for a in (record.args or ()))
        return True


class HttpTransport:
    def __init__(self, token): self.token = token; self.base = f"https://api.telegram.org/bot{token}"
    def _clean(self, ex): return str(ex).replace(self.token, "***")
    async def get_updates(self, offset, timeout=25):
        import requests
        def go():
            r = requests.get(self.base + "/getUpdates", params={"offset": offset, "timeout": timeout}, timeout=timeout + 8); r.raise_for_status(); return r.json().get("result", [])
        try: return await asyncio.to_thread(go)
        except Exception as ex: raise RuntimeError(self._clean(ex)) from None
    async def send(self, chat_id, text):
        import requests
        def go(): requests.post(self.base + "/sendMessage", json={"chat_id": chat_id, "text": text[:3900]}, timeout=10).raise_for_status()
        try: await asyncio.to_thread(go)
        except Exception as ex: raise RuntimeError(self._clean(ex)) from None


class TelegramBot:
    def __init__(self, engine, token, allowed_users, transport=None, audit_path=None, rate_per_10s=6, now=time.time, dashboard_url=""):
        self.e = engine; self.token = token; self.allowed = {str(u) for u in allowed_users}; self.t = transport or HttpTransport(token)
        self.audit_path = audit_path; self.rate = rate_per_10s; self.now = now; self.hist = {}; self.pending = {}; self.offset = 0
        self.outbox = deque(maxlen=200); self.recent_alerts = {}; self.alert_times = deque(maxlen=60); self.dashboard_url = dashboard_url; self.errors = 0
        logging.getLogger().addFilter(RedactFilter(token)); logging.getLogger("predator").addFilter(RedactFilter(token))
        engine.alert_hooks.append(self.on_alert)

    # ---------------- audit / limits ----------------
    def _audit(self, user, text, outcome):
        if not self.audit_path: return
        os.makedirs(os.path.dirname(self.audit_path) or ".", exist_ok=True)
        with open(self.audit_path, "a") as f: f.write(json.dumps({"ts": self.now(), "user": str(user), "cmd": text.split()[0][:40] if text else "", "outcome": outcome}) + "\n")

    def _rate_ok(self, user):
        q = self.hist.setdefault(str(user), deque()); t = self.now()
        while q and t - q[0] > 10: q.popleft()
        if len(q) >= self.rate: return False
        q.append(t); return True

    # ---------------- alerts ----------------
    def on_alert(self, kind, msg, data):
        if kind not in ALERT_KINDS: return
        t = self.now(); key = (kind, msg[:60])
        if t - self.recent_alerts.get(key, -1e9) < 60: return
        self.recent_alerts[key] = t
        while self.alert_times and t - self.alert_times[0] > 60: self.alert_times.popleft()
        if len(self.alert_times) >= 20 and kind not in ("risk_halt", "risk_pause"): return
        self.alert_times.append(t)
        icon = {"opportunity": "🎯", "trade_open": "🟢", "trade_close": "🔴", "risk_halt": "🛑", "risk_pause": "⏸", "risk_warning": "⚠️", "data_gap": "📡", "liquidation": "💥"}.get(kind, "ℹ️")
        for u in self.allowed: self.outbox.append((u, f"{icon} {msg}"))

    async def flush_alerts(self):
        n = 0
        while self.outbox and n < 10:
            chat, text = self.outbox.popleft(); n += 1
            try: await self.t.send(chat, text)
            except Exception as ex: self.errors += 1; log.warning("telegram send failed: %s", ex)

    # ---------------- commands ----------------
    def _fmt_pos(self, sn):
        return "\n".join(f"{p['symbol']} {p['side']} qty={p['qty']:.4f} entry={p['entry']:.4f} mark={p['mark']:.4f} uPnL=${p['upnl']:.3f}" for p in sn["positions"]) or "No open positions."

    def _trades_since(self, secs):
        t0 = self.e.last_ts - secs; tl = [t for t in self.e.trade_log if t["closed_ts"] >= t0]; n = len(tl); net = sum(t["net"] for t in tl)
        w = sum(1 for t in tl if t["net"] > 0); return n, net, (w / n * 100 if n else 0.0), sum(t["fees"] for t in tl)

    def reply(self, user, text):
        cmd = text.split()[0].lower().split("@")[0]; args = text.split()[1:]; e = self.e; sn = e.snapshot(); st = sn["stats"]
        if cmd in ("/start", "/help"):
            return "PROJECT PREDATOR — PAPER ONLY\n/status /dashboard /balance /positions /performance /profit /history /analysis /signals /market /opportunities /confidence /risk /drawdown /exposure /report /daily /weekly\n/pause /resume (/resume force)\nDangerous (need /confirm CODE): /closeall /shutdown /restart"
        if cmd == "/status":
            return f"Mode PAPER | engine={'paused' if e.manual_pause else 'running'} | SURVIVOR={sn['survivor_state']} {sn['risk']['reason']}\nEquity ${sn['equity']:.2f} | open={len(sn['positions'])} | events={sn['events']}\nData: " + ", ".join(f"{k}={v['score']}" for k, v in sn["quality"].items())
        if cmd in ("/balance",): return f"Equity ${sn['equity']:.2f}\nCash ${sn['cash']:.2f}\nUnrealized ${sn['unrealized']:.3f}\nInitial ${sn['initial']:.2f}"
        if cmd == "/profit": return f"Net P&L ${sn['equity'] - sn['initial']:.2f} ({(sn['equity'] / sn['initial'] - 1) * 100:.2f}%)\nClosed trades {st['trades']} | realized net ${st['net']:.2f}\nFees ${sn['costs']['fees']:.2f} funding ${sn['costs']['funding']:.3f}"
        if cmd == "/positions": return self._fmt_pos(sn)
        if cmd == "/performance":
            wr = f"{st['win_rate'] * 100:.1f}%" if st["win_rate"] is not None else "n/a"; pf = f"{st['profit_factor']:.2f}" if st["profit_factor"] else "n/a"
            return f"Trades {st['trades']} | win rate {wr} | profit factor {pf}\nNet ${st['net']:.2f} | fees ${st['fees']:.2f}\n(real paper-simulation results; NOT evidence of live profitability)"
        if cmd in ("/history",):
            return "\n".join(f"{t['symbol']} {t['side']} {t['reason']} net=${t['net']:.3f}" for t in e.trade_log[-10:]) or "No closed trades yet."
        if cmd in ("/analysis", "/market"):
            out = []
            for s, d in sn["symbols"].items():
                if not d.get("mid"): continue
                p = d.get("pred") or {}
                out.append(f"{s} mid={d['mid']:.2f} regime={d['regime']} dq={d['data_quality']:.2f} P(up/dn/flat)=" + (f"{p['p_up']:.2f}/{p['p_down']:.2f}/{p['p_flat']:.2f}" if p else "n/a"))
            return "\n".join(out) or "No market analysis yet (waiting for synchronized books)."
        if cmd in ("/signals", "/opportunities"):
            op = sn["opportunities"][-8:]
            head = "Tiers: " + ", ".join(f"{k}={v}" for k, v in sn["tiers"].items())
            return head + "\n" + ("\n".join(f"{o['symbol']} {o['tier']} {o['side']} EV={o['ev_bps']:.2f} lcb={o['ev_lcb_bps']:.2f} | {'; '.join(o['reasons'][:2])}" for o in op) or "none")
        if cmd == "/confidence":
            out = []
            for s, d in sn["symbols"].items():
                p = d.get("pred")
                if p: out.append(f"{s}: reliability={p['reliability']:.2f} uncertainty={p['uncertainty']:.2f} model v{p['version']} tradable={p['tradable']}")
            return "\n".join(out) or "No predictions yet."
        if cmd in ("/risk", "/drawdown", "/exposure"):
            r = sn["risk"]; gross = sum(p["qty"] * p["mark"] for p in sn["positions"])
            return f"SURVIVOR {r['state']} {r['reason']}\nDrawdown {r['drawdown'] * 100:.2f}% (limit {e.cfg.max_drawdown * 100:.0f}%)\nDaily P&L ${r['daily_pnl']:.2f} ({r['daily_pnl_pct'] * 100:.2f}%, limit -{e.cfg.max_daily_loss * 100:.0f}%)\nGross exposure ${gross:.2f} ({gross / max(sn['equity'], 1e-9):.2f}x equity)\nVetoes {r['vetoes']}"
        if cmd in ("/daily", "/weekly", "/report"):
            secs = 604800 if cmd == "/weekly" else 86400; n, net, wr, fees = self._trades_since(secs)
            return f"{'Weekly' if cmd == '/weekly' else 'Daily' if cmd == '/daily' else 'Report (24h)'}: trades={n} net=${net:.2f} win_rate={wr:.1f}% fees=${fees:.2f}\nEquity ${sn['equity']:.2f} | drawdown {sn['risk']['drawdown'] * 100:.2f}%"
        if cmd == "/dashboard": return "Dashboard: " + (self.dashboard_url or "run `streamlit run predator/ui/dashboard.py` on the host (default http://localhost:8501)")
        if cmd == "/pause": e.manual_pause = True; e.survivor.pause(e.last_ts, f"telegram:{user}"); return "Trading paused (new entries disabled; open positions stay managed)."
        if cmd == "/resume":
            e.manual_pause = False; ok, msg = e.survivor.resume(e.last_ts, f"telegram:{user}", force=("force" in args)); return ("Resumed." if ok else "Cannot resume: " + msg)
        return "Unknown command. /help"

    def _execute_dangerous(self, user, cmd):
        e = self.e
        if cmd == "/closeall": e.flatten_all(e.last_ts, f"telegram:{user}"); return "Close-all submitted for simulated positions (fills subject to simulated latency)."
        if cmd == "/shutdown": e.shutdown_requested = True; return "Graceful shutdown requested."
        if cmd == "/restart": e.restart_requested = True; e.shutdown_requested = True; return "Restart requested: graceful shutdown with exit code 75 (a supervisor / `--supervise` restarts the process)."

    async def handle_update(self, upd):
        m = upd.get("message") or {}; text = (m.get("text") or "").strip(); user = (m.get("from") or {}).get("id"); chat = (m.get("chat") or {}).get("id", user)
        if not text or user is None: return None
        if str(user) not in self.allowed: self._audit(user, text, "UNAUTHORIZED"); return None
        if not self._rate_ok(user): self._audit(user, text, "RATE_LIMITED"); return "Rate limit exceeded; slow down."
        cmd = text.split()[0].lower().split("@")[0]
        try:
            if cmd in DANGEROUS:
                code = "%04d" % random.randint(0, 9999); self.pending[str(user)] = (cmd, code, self.now() + 30)
                out = f"Confirm {cmd}: send /confirm {code} within 30 seconds."; self._audit(user, text, "CONFIRM_REQUESTED")
            elif cmd == "/confirm":
                p = self.pending.pop(str(user), None)
                if not p or self.now() > p[2] or (text.split() + [""])[1] != p[1]: out = "No valid pending confirmation."; self._audit(user, text, "CONFIRM_FAILED")
                else: out = self._execute_dangerous(user, p[0]); self._audit(user, text, "EXECUTED " + p[0])
            else: out = self.reply(user, text); self._audit(user, text, "OK")
        except Exception as ex:
            self.errors += 1; log.exception("command failed"); out = "Internal error while handling command."; self._audit(user, text, "ERROR")
        try: await self.t.send(chat, out)
        except Exception as ex: self.errors += 1; log.warning("telegram send failed: %s", ex)
        return out

    async def run(self):
        while not self.e.shutdown_requested:
            try:
                for u in await self.t.get_updates(self.offset):
                    self.offset = max(self.offset, u["update_id"] + 1); await self.handle_update(u)
                await self.flush_alerts()
            except asyncio.CancelledError: raise
            except Exception as ex:
                self.errors += 1; log.warning("telegram polling error: %s", ex); await asyncio.sleep(5)   # engine is unaffected
