"""CLI:  python -m predator <command>
  check-config | initdb | run [--supervise] [--record FILE] | collect FILE | backtest [--synthetic ...|--file F] | research | selftest | verify-audit FILE | propfirm
"""
from __future__ import annotations
import argparse, asyncio, json, logging, os, subprocess, sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="predator"); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check-config"); sub.add_parser("initdb")
    r = sub.add_parser("run"); r.add_argument("--supervise", action="store_true"); r.add_argument("--record"); r.add_argument("--no-telegram", action="store_true")
    c = sub.add_parser("collect"); c.add_argument("file")
    b = sub.add_parser("backtest"); b.add_argument("--file"); b.add_argument("--hours", type=float, default=6.0); b.add_argument("--edge", type=float, default=0.25); b.add_argument("--seed", type=int, default=11)
    b.add_argument("--symbols", default="BTCUSDT,ETHUSDT,SOLUSDT"); b.add_argument("--full", action="store_true", help="add Monte Carlo/ablation/cost sensitivity"); b.add_argument("--out")
    rs = sub.add_parser("research"); rs.add_argument("--file"); rs.add_argument("--hours", type=float, default=3.0); rs.add_argument("--seed", type=int, default=11); rs.add_argument("--out"); rs.add_argument("--null", action="store_true", help="synthetic data with NO planted effects (false-discovery control)")
    sub.add_parser("selftest"); v = sub.add_parser("verify-audit"); v.add_argument("file")
    p = sub.add_parser("propfirm"); p.add_argument("--rules", required=True); p.add_argument("--state", default="data/state.json")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from .config import Config
    if a.cmd == "check-config":
        cfg = Config.from_env(); print(json.dumps({k: ("***" if k == "telegram_token" and v else v) for k, v in cfg.__dict__.items()}, indent=1, default=str)); return 0
    if a.cmd == "initdb":
        cfg = Config.from_env(); from .memory.store import Store; Store(cfg.db_path, sync=True).close(); print("database ready:", cfg.db_path); return 0
    if a.cmd == "run":
        cfg = Config.from_env()
        if a.no_telegram: cfg = cfg.with_(telegram_token="")
        if a.supervise:
            while True:
                rc = subprocess.call([sys.executable, "-m", "predator", "run"] + (["--record", a.record] if a.record else []) + (["--no-telegram"] if a.no_telegram else []))
                if rc != 75: return rc
                logging.info("restart requested; relaunching")
        from .live import run_live; return asyncio.run(run_live(cfg, a.record, not a.no_telegram))
    if a.cmd == "collect":
        cfg = Config.from_env().with_(telegram_token=""); from .live import run_live; return asyncio.run(run_live(cfg, a.file, False))
    if a.cmd == "verify-audit":
        from .risk.survivor import AuditLog; ok, n = AuditLog.verify(a.file); print("OK" if ok else "TAMPERED", n, "records"); return 0 if ok else 2
    if a.cmd == "selftest":
        return subprocess.call([sys.executable, "-m", "pytest", "-q", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests")])
    if a.cmd == "propfirm":
        from .propfirm.rules import RuleSet, PropFirmMonitor
        st = json.load(open(a.state)); eq = [tuple(x) for x in st.get("equity_curve", [])]; res = PropFirmMonitor(RuleSet.load(a.rules)).evaluate(eq, st.get("recent_trades", [])); print(json.dumps(res, indent=1)); return 0
    if a.cmd in ("backtest", "research"):
        from .backtest.cli import run_backtest_cmd, run_research_cmd
        return (run_backtest_cmd if a.cmd == "backtest" else run_research_cmd)(a)
    return 1


if __name__ == "__main__": sys.exit(main())
