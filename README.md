# Bot papier forex v4 — 100 % démo, tourne gratuit illimité

> **Démo d'abord, réel seulement si rentable prouvé.** Aucun ordre réel,
> aucun broker connecté, aucune clé API. Le jour du réel, ce ne sera pas
> ici (Actions a des coupures toutes les 6 h) mais sur un vrai VPS.

## 🟢 LIVE — 28 nov. 2026
- Repo : https://github.com/darkfrance10-dotcom/python-runner (PUBLIC)
- Test ping sur Actions : **PASS** — run 46089971757, 19 s, « Yahoo OK depuis
  ce runner » (6E=F, dernier close 27 nov. 18:00 UTC, 1,0944).
- Prochain signal : lun. 30 nov. 09:15 UTC, règlement 16:05 UTC (lun-ven).
- **Chaîne never-stop PROUVÉE** : run test 3 min 46090618630 SUCCESS
  (3 passages bot, arrêt propre, 0 relance) → run suivant 46090892966
  déclenché tout seul, en cours (340 min, jusqu'à ~06:40 UTC).
  Correctif appliqué : `pull --rebase` avant chaque push d'état (un push
  avait été perdu en course pendant le test).

## VPS « qui ne s'arrête (presque) jamais » — never-stop

- `bot.py` = le bot (placeholder pour l'instant — l'agent de Zod le
  remplace, contrat dans `BOT_CONTRACT.md`). `host.py` = superviseur
  (relance le bot en cas de crash, arrêt propre à 5 h 40).
- `never-stop.yml` : run de 5 h 40, puis le run se relance tout seul ;
  cron toutes les 6 h + `watchdog.yml` toutes les 30 min en filet.
  Trou résiduel : ~1-3 min par relais. Kill-switch : créer `state/STOP`.
- Honnêteté : ce n'est pas un vrai VPS permanent — GitHub Actions est
  fait pour du CI, un enchaînement 24/7 peut être vu comme un détournement
  (bannissement du repo possible). Le vrai 24/7 sans coupure reste Oracle
  Always Free (carte exigée). Le bot papier v4 quotidien n'est pas
  concerné : ce sont de courtes tâches planifiées, l'usage normal d'Actions.

## État démo (28 nov. 2026)

- Capital : **9 997,11 $** (départ 10 000 $) — 3 trades papier :
  +47,35 $ le 27 oct. (2 shorts EURUSD/GBPUSD), −50,24 $ le 28 oct. (USDJPY stoppé).
- Stratégie v4 : breakout range asiatique, barre 08:00 UTC, TP 2,0R,
  risque 0,5 %/trade, sortie 16:00 UTC, kill-switch −10 %.
- Backtest v4 : PF ~1,0 en échantillon, ~0,9 hors échantillon.
  Après 6 versions testées (v2-v6), **aucun edge durable démontré** —
  la v6, la meilleure, est à PF 1,01 hors échantillon = bruit.
  Ce bot sert à MESURER en avant-test, pas à promettre des gains.

## Comment ça tourne (gratuit illimité)

Repo **public** = minutes GitHub Actions illimitées.
- `paper-bot.yml` : signaux lun-ven 09:15 UTC, règlement 16:05 UTC.
- `paper_bot.py --mode signal|settle|ping` ; état dans
  `state/paper_state_v4.json`, committé après chaque run (la machine est
  effacée à chaque fois, l'état survit dans git).
- Test manuel : Actions → `paper-bot` → Run workflow → mode `ping`
  (vérifie Yahoo), `signal` ou `settle`.

## Barre de passage au réel (à valider ensemble, pas au feeling)

Pas de réel tant que la démo n'a pas prouvé, sur des trades réels
avant-test : au moins 30 trades, profit factor > 1,2, drawdown < 10 %,
sur plusieurs semaines. Tant que ce n'est pas atteint, ça reste du papier.
Le passage au réel demandera en plus : un vrai VPS permanent (Oracle
Always Free, 2 OCPU / 12 Go, carte bancaire exigée), clés API en Secrets
GitHub (jamais dans le code, sans droit de retrait), et un stop global.
