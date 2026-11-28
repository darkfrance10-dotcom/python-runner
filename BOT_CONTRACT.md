# Contrat pour l'agent qui écrit le bot (à lire avant de toucher à bot.py)

## Où mettre le bot

- **Fichier : `bot.py`** (à la racine du repo). C'est le seul fichier à
  remplacer. `host.py` (superviseur) et les workflows ne changent pas.
- **Dépendances : `requirements.txt`** (une par ligne, versions épinglées).
- **État durable : `state/`** — tout ce qui doit survivre au redémarrage
  (positions, capital, journal de trades) vit ici, en JSON. Le workflow
  committe `state/` en fin de chaque run. Ne JAMAIS écrire ailleurs
  (la machine est effacée à chaque run).

## Interface obligatoire

1. **Boucle longue, pas un one-shot.** Le bot tourne jusqu'à recevoir
   SIGTERM/SIGINT, puis s'arrête proprement en quelques secondes
   (fermer les positions à risque / sauver l'état, puis sortir).
2. **Heartbeat toutes les 60 s** dans `state/bot_heartbeat.json`
   (`last_beat_utc`, `uptime_seconds`, `mode`). Sans heartbeat, le
   superviseur ne peut pas prouver que le bot est vivant.
3. **Jamais de boucle vide.** Chaque passage fait un vrai travail
   (poll API, calcul, trade) ou dort jusqu'à la prochaine échéance.
   Un job qui dort juste pour « garder une machine » est le motif
   de ban le plus net côté GitHub.
4. **Secrets : uniquement `os.environ`.** Clés API, tokens, mots de passe
   → Settings → Secrets → Actions. JAMAIS en dur dans le code, JAMAIS
   dans `state/`, JAMAIS dans les logs (ne pas `print` une clé).
5. **Crash-safe.** Toute exception d'un passage est attrapée (le bot
   ne meurt pas sur une erreur réseau). `host.py` relance le bot
   s'il sort quand même (backoff 5 s → 60 s).
6. **Durée de vie.** Un run dure max ~5 h 40, puis `host.py` envoie
   SIGTERM et le workflow relance un nouveau run. Le bot doit donc
   redémarrer proprement depuis `state/` seul, sans rien en mémoire.

## Le bot de trading : règles démo d'abord

- 100 % démo tant que la rentabilité n'est pas prouvée en avant-test
  (barre : ≥ 30 trades, profit factor > 1,2, drawdown < 10 %).
- Le bot papier forex v4 (`paper_bot.py`, signaux quotidiens) reste
  séparé : ne pas mélanger son état (`paper_state_v4.json`) avec
  celui du nouveau bot.
- Clés d'exchange (quand le réel viendra) : droits trade-only, JAMAIS
  de retrait, IP whitelist si l'exchange le permet. Le passage au réel
  se fera sur un vrai VPS permanent, pas sur Actions.

## Kill-switch

Pour arrêter toute la chaîne : créer le fichier `state/STOP` (vide)
et pusher, ou annuler le run en cours. Le workflow ne se relance plus
tant que `state/STOP` existe. Supprimer le fichier relance la chaîne
(au prochain cron, ≤ 30 min via le watchdog).
