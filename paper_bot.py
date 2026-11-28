"""
Bot papier v4 — intraday Londres, signaux vers 09:15 UTC, règlement 16:05 UTC.
Adapté du script local du 28 oct. 2026 pour tourner sur GitHub Actions
(repo public = minutes illimitées). Logique de signal INCHANGÉE.

- Version la moins mauvaise de la grille : TP 2,0R, SANS filtre statistique.
- Backtest à l'équilibre (PF ~1,0 IS, ~0,9 OOS) : outil d'apprentissage
  papier, PAS une machine à cash. Aucun edge démontré (voir RAPPORT-V6).
- Risque 0,5 %/trade, 1 trade/jour/paire max, sortie 16:00 UTC, kill-switch -10 %.
- État durable : state/paper_state_v4.json, committé par le workflow.
  Le runner est effacé à chaque run, l'état survit dans git.

Modes :
  --mode signal  : émet les signaux du jour (après 09:00 UTC, lun-ven)
  --mode settle  : règle les trades SIGNAL_PAPIER ouverts (SL/TP/16h)
  --mode ping    : vérifie juste l'accès aux données Yahoo depuis le runner
"""
import argparse
import json
import os
import sys
import time

import requests
import pandas as pd
from datetime import datetime, timezone

BASE = os.path.dirname(os.path.abspath(__file__))
STATE = os.environ.get("PAPER_STATE", os.path.join(BASE, "state", "paper_state_v4.json"))
SYMBOLS = {"EURUSD": "6E=F", "GBPUSD": "6B=F", "USDJPY": "6J=F"}
RISK_PCT = 0.005
KILL_DD_PCT = -10.0


def load():
    if os.path.exists(STATE):
        return json.load(open(STATE))
    return {"capital": 10000.0, "peak": 10000.0, "trades": [], "killed": False}


def save(st):
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    json.dump(st, open(STATE, "w"), indent=2, ensure_ascii=False)


def fetch(sym):
    now = int(time.time())
    p1 = now - 365 * 86400
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
        f"?period1={p1}&period2={now}&interval=1h"
    )
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    r.raise_for_status()
    j = r.json()["chart"]["result"][0]
    q = j["indicators"]["quote"][0]
    df = pd.DataFrame(
        {
            "ts": pd.to_datetime(j["timestamp"], unit="s", utc=True),
            "open": q["open"],
            "high": q["high"],
            "low": q["low"],
            "close": q["close"],
            "volume": q.get("volume", [0] * len(j["timestamp"])),
        }
    ).dropna()
    df["date"] = df["ts"].dt.date
    df["hour"] = df["ts"].dt.hour
    return df


def kill_check(st):
    dd = (st["capital"] / st["peak"] - 1) * 100
    if st.get("killed") or dd <= KILL_DD_PCT:
        print(f"KILL-SWITCH : DD {dd:.2f}% — arrêt. Capital {st['capital']:.2f} $")
        st["killed"] = True
        save(st)
        return True
    return False


def do_signal():
    st = load()
    now_utc = datetime.now(timezone.utc)
    if now_utc.hour < 9:
        print(
            f"Trop tôt : barre 08:00 UTC pas encore clôturée "
            f"(il est {now_utc:%H:%M} UTC) — relancer après 09:00 UTC, aucun signal deviné."
        )
        return 0
    if kill_check(st):
        return 0
    dd = (st["capital"] / st["peak"] - 1) * 100
    print(
        f"Capital démo v4 : {st['capital']:.2f} $ | DD {dd:.2f}% | "
        f"Trades papier : {len(st['trades'])}"
    )
    for name, sym in SYMBOLS.items():
        df = fetch(sym)
        today = df["ts"].max().date()
        utc_today = now_utc.date()
        if today != utc_today:
            print(
                f"{name} : données Yahoo pas à jour ({today} au lieu de {utc_today}) "
                f"— aucun signal, on ne devine rien."
            )
            continue
        g = df[df["date"] == today]
        asian = g[(g["hour"] >= 0) & (g["hour"] < 7)]
        b8 = g[g["hour"] == 8]
        if len(asian) < 4 or len(b8) == 0:
            print(f"{name} : pas assez de données aujourd'hui ({today})")
            continue
        ah, al = asian["high"].max(), asian["low"].min()
        b = b8.iloc[0]
        vol_med = df["volume"].tail(20).median()
        print(
            f"{name} {today} : range asiatique {al:.4f}-{ah:.4f}, "
            f"barre 08h close {b['close']:.4f}, vol {b['volume']:.0f} vs médiane {vol_med:.0f} — ",
            end="",
        )
        direction = 1 if b["close"] > ah else (-1 if b["close"] < al else 0)
        if direction == 0 or b["volume"] < 1.2 * vol_med:
            print("aucun signal (pas de breakout avec volume)")
            continue
        entry = float(b["close"])
        sl = float(al if direction == 1 else ah)
        risk = abs(entry - sl)
        tp = entry + 2.0 * risk if direction == 1 else entry - 2.0 * risk
        risk_usd = round(st["capital"] * RISK_PCT, 2)
        print(
            f"SIGNAL {'LONG' if direction == 1 else 'SHORT'} entrée {entry:.4f} "
            f"SL {sl:.4f} TP {tp:.4f} (risque 0,5% = {risk_usd:.2f} $, sortie 16h UTC si rien touché)"
        )
        st["trades"].append(
            {
                "date": str(today),
                "pair": name,
                "dir": direction,
                "entry": entry,
                "entry_time_utc": f"{today} 09:00",
                "sl": sl,
                "tp": tp,
                "risk_usd": risk_usd,
                "status": "SIGNAL_PAPIER",
            }
        )
    save(st)
    print(f"État : {STATE}")
    return 0


def do_settle():
    st = load()
    now_utc = datetime.now(timezone.utc)
    open_trades = [t for t in st["trades"] if t.get("status") == "SIGNAL_PAPIER"]
    if not open_trades:
        print("Aucun trade papier ouvert — rien à régler.")
        return 0
    changed = False
    for t in open_trades:
        sym = SYMBOLS[t["pair"]]
        df = fetch(sym)
        entry_date = pd.to_datetime(t["date"]).date()
        bars = df[(df["date"] == entry_date) & (df["hour"] >= 9)].sort_values("ts")
        if len(bars) == 0:
            print(f"{t['pair']} {t['date']} : pas de barres après l'entrée — on attend.")
            continue
        risk = abs(t["entry"] - t["sl"])
        settled = False
        for _, b in bars.iterrows():
            hour = int(b["hour"])
            if hour > 15:
                break
            if t["dir"] == 1:
                if float(b["low"]) <= t["sl"]:
                    t.update(status="STOP_TOUCHE", exit=float(t["sl"]), r=-1.0)
                    settled = True
                    break
                if float(b["high"]) >= t["tp"]:
                    t.update(status="TP_TOUCHE", exit=float(t["tp"]), r=2.0)
                    settled = True
                    break
            else:
                if float(b["high"]) >= t["sl"]:
                    t.update(status="STOP_TOUCHE", exit=float(t["sl"]), r=-1.0)
                    settled = True
                    break
                if float(b["low"]) <= t["tp"]:
                    t.update(status="TP_TOUCHE", exit=float(t["tp"]), r=2.0)
                    settled = True
                    break
        if not settled:
            last = bars[bars["hour"] <= 15].iloc[-1]
            close = float(last["close"])
            t.update(
                status="FERME_16H",
                exit=close,
                r=round((close - t["entry"]) / risk * t["dir"], 3),
            )
        t["exit_time_utc"] = f"{t['date']} 16:00"
        t["exit_source"] = f"{sym} Yahoo, barre 15:00 UTC (clôture 16:00 UTC)"
        t["pnl_usd"] = round(t["r"] * t["risk_usd"], 2)
        st["capital"] = round(st["capital"] + t["pnl_usd"], 2)
        st["peak"] = max(st["peak"], st["capital"])
        print(
            f"{t['pair']} {t['date']} : {t['status']} exit {t['exit']} "
            f"r={t['r']} pnl={t['pnl_usd']} $ — capital {st['capital']:.2f} $"
        )
        changed = True
    if changed:
        save(st)
        kill_check(st)
    return 0


def do_ping():
    df = fetch("6E=F")
    last = df.tail(3)[["ts", "close"]]
    print("Yahoo OK depuis ce runner :")
    print(last.to_string(index=False))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["signal", "settle", "ping"], default="signal")
    args = ap.parse_args()
    sys.exit({"signal": do_signal, "settle": do_settle, "ping": do_ping}[args.mode]())
