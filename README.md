# Bot papier forex v4 — 100 % démo, tourne gratuit illimité

> **Démo d'abord, réel seulement si rentable prouvé.** Aucun ordre réel,
> aucun broker connecté, aucune clé API. Le jour du réel, ce ne sera pas
> ici (Actions a des coupures toutes les 6 h) mais sur un vrai VPS.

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
