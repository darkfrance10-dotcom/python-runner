"""Telegram interface. Thin layer over the REAL engine; never bypasses RiskManager. Independent of the trading loop:
if Telegram is down the engine keeps running and notifications queue (see Notifier). Never logs request URLs (token)."""
import asyncio, logging
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import Application, CommandHandler, CallbackQueryHandler, ContextTypes
from telegram_ui.authentication import Authenticator, Confirmations
from telegram_ui import dashboard as D

log = logging.getLogger("predator.telegram")
for noisy in ("httpx", "httpcore", "telegram", "telegram.ext"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

COMMANDS = ("start help status dashboard balance positions performance profit history analysis signals market "
            "opportunities confidence risk drawdown exposure pause resume closeall shutdown restart report daily weekly confirm").split()


def keyboard():
    b = InlineKeyboardButton
    return InlineKeyboardMarkup([
        [b("Market Intelligence", callback_data="analysis"), b("Trading Signals", callback_data="signals")],
        [b("Open Positions", callback_data="positions"), b("Account Balance", callback_data="balance")],
        [b("Performance", callback_data="performance"), b("Risk Monitor", callback_data="risk")],
        [b("Pause Trading", callback_data="pause"), b("Resume Trading", callback_data="resume")],
        [b("Refresh Dashboard", callback_data="dashboard")],
    ])


class PredatorBot:
    def __init__(self, cfg, engine):
        self.cfg, self.engine = cfg, engine
        self.pf, self.risk = engine.pf, engine.risk
        self.auth = Authenticator(cfg.authorized_user_id)
        self.conf = Confirmations()
        self.connected, self.stopping = False, False
        self.app = None
        self._build()

    def _build(self):
        self.app = Application.builder().token(self.cfg.telegram_token).build()
        for name in COMMANDS:
            self.app.add_handler(CommandHandler(name, self._wrap(name)))
        self.app.add_handler(CallbackQueryHandler(self._callback))

    # ---- security gate: EVERY entry point passes through here ----
    def _gate(self, uid, action):
        if not self.auth.is_authorized(uid):
            self.auth.audit(uid, action, False, "unauthorized")
            return False
        if not self.auth.rate_ok():
            self.auth.audit(uid, action, False, "rate limited")
            return False
        self.auth.audit(uid, action, True)
        return True

    def _wrap(self, name):
        async def h(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
            if not self._gate(update.effective_user.id, name):
                return
            await update.message.reply_text(self.answer(name, ctx.args),
                                            reply_markup=keyboard() if name in ("start", "dashboard", "status") else None)
        return h

    async def _callback(self, update: Update, ctx):
        q = update.callback_query
        await q.answer()
        if not self._gate(q.from_user.id, f"btn:{q.data}"):
            return
        try:
            await q.edit_message_text(self.answer(q.data, []), reply_markup=keyboard())
        except Exception as e:      # "message not modified" on identical refresh
            log.debug("edit failed: %s", type(e).__name__)

    # ---- command logic (pure, testable) ----
    def answer(self, name, args):
        e, m = self.engine, self.engine.marks
        if name in ("start", "help"):
            return ("PROJECT PREDATOR control. MODE: PAPER (simulated, no real orders). /dashboard\n"
                    "Info: /status /balance /positions /performance /profit /history /report /daily /weekly\n"
                    "Intelligence: /analysis /signals /market /opportunities /confidence (optional symbol, e.g. /analysis BTCUSDT)\n"
                    "Risk: /risk /drawdown /exposure | Control: /pause /resume /closeall /shutdown /restart")
        if name in ("status", "dashboard"):
            st = e.status()
            return D.render_dashboard(self.pf, self.risk, m, regime=st["regime"], intelligence=st["intelligence"])
        if name == "balance":
            return f"SIMULATED balance\nEquity: ${self.pf.equity(m, e.now):,.2f}\nCash: ${self.pf.cash:,.2f}\nInitial: ${self.pf.initial:,.2f}"
        if name == "positions":
            return D.render_positions(self.pf, m)
        if name == "history":
            return D.render_history(self.pf)
        if name in ("performance", "profit", "report"):
            return e.report("all")
        if name in ("daily", "weekly"):
            return e.report(name)
        if name in ("risk", "drawdown", "exposure"):
            return D.render_risk(self.pf, self.risk, m)
        if name in ("analysis", "signals", "market", "opportunities", "confidence"):
            return e.explain(name, args[0] if args else None)
        if name == "pause":
            self.risk.paused = True
            return "Trading PAUSED: no new simulated entries. Open positions are still managed."
        if name == "resume":
            return self.risk.resume(self.pf, m)[1] if self._health_ok() else "Cannot resume: market data feed unhealthy."
        if name in ("closeall", "shutdown", "restart"):
            return f"Confirm {name.upper()}: send /confirm {self.conf.request(name)} within 60s."
        if name == "confirm":
            action = self.conf.confirm(args[0]) if args else None
            if not action:
                return "Invalid or expired code."
            return {"closeall": e.close_all, "shutdown": lambda: e.request_shutdown(False),
                    "restart": lambda: e.request_shutdown(True)}[action]()
        return "Unknown command."

    def _health_ok(self):
        return bool(self.engine.data_ok())

    # ---- connectivity: independent of the engine ----
    async def send(self, text):
        if not self.connected:
            raise RuntimeError("telegram not connected")
        await self.app.bot.send_message(chat_id=self.cfg.authorized_user_id, text=text[:4000])

    async def run_forever(self):
        backoff = 1
        while not self.stopping:
            try:
                await self.app.initialize()
                await self.app.start()
                await self.app.updater.start_polling(drop_pending_updates=True)
                self.connected, backoff = True, 1
                log.info("telegram connected")
                while not self.stopping:
                    await asyncio.sleep(1)
            except asyncio.CancelledError:
                break
            except Exception as e:          # only the type: messages may contain the token URL
                self.connected = False
                log.warning("telegram unavailable (%s); retry in %ss", type(e).__name__, backoff)
                try:
                    await self.app.shutdown()
                except Exception:
                    pass
                self._build()
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)
        await self.close()

    async def close(self):
        self.connected = False
        try:
            if self.app.updater and self.app.updater.running:
                await self.app.updater.stop()
            if self.app.running:
                await self.app.stop()
            await self.app.shutdown()
        except Exception:
            pass
