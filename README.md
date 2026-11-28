# Script Python illimité (gratuit) — GitHub Actions, repo PUBLIC

> **Règle d'or : repo PUBLIC = minutes illimitées.** En privé c'est 2 000 min/mois.
> Ne mets JAMAIS de clé/token/mot de passe dans le code : ils vont dans
> Settings → Secrets → Actions, lus via `os.environ`.

## Comment ça marche

- Le workflow `python-24-7.yml` démarre toutes les 6 h (`cron: '0 */6 * * *'`)
  et lance `main.py` pendant max 5 h 45, puis s'arrête proprement.
- `main.py` écrit son état dans `state/heartbeat.json` (dernière activité).
- À la fin du job, le workflow committe cet état dans le repo (`[skip ci]`) :
  la machine est effacée à chaque run, **l'état survit dans git**.
- Couverture : ~99 % du temps (quelques minutes de redémarrage toutes les 6 h,
  + retards cron possibles de 5-30 min aux heures de pointe).

## Limites honnêtes (vérifiées 28 nov. 2026)

- Job max 6 h, machine 4 vCPU / 16 Go sur repo public, 2 vCPU / 7 Go en privé.
- Pas de persistance disque, pas de port entrant, pas de websocket permanent
  garanti : un bot qui doit écouter en continu sans coupure n'est pas le bon
  usage — pour ça, la seule vraie machine 24/7 gratuite est Oracle Always
  Free (2 OCPU / 12 Go depuis juin 2026, carte bancaire exigée pour la
  vérification, capacité souvent saturée, reclaim si idle 7 jours).
- Interdits GitHub : minage crypto et ferme de calcul général. Un script
  périodique qui fait un vrai travail (scrape, API, calcul, bot par polling)
  est toléré ; un job qui dort juste pour « garder une machine » ne l'est pas.
- Cron auto-désactivé après 60 jours sans activité du repo — les commits
  d'état du bot lui-même comptent comme activité, donc ça ne s'arrête pas.
- Render gratuit (750 h/mois) dort après 15 min sans trafic, PythonAnywhere
  gratuit n'a pas de tâche always-on (~100 CPU-s/jour) : pas du 24/7.

## Mettre ton script

1. Remplace le contenu de `main.py` par ton script (garde la boucle et
   l'écriture de `state/heartbeat.json`, ou adapte).
2. Ajoute tes dépendances dans `requirements.txt`.
3. Mets tes secrets dans Settings → Secrets → Actions (ex. `API_KEY`),
   lis-les avec `os.environ["API_KEY"]`.
4. Push : le prochain run cron (ou `Run workflow` manuel) prend le relais.

## Lancer / vérifier

- Manuel : onglet Actions → `python-24-7` → Run workflow.
- Logs : chaque run affiche `heartbeat` toutes les 60 s.
- État : `state/heartbeat.json` sur la branche `main`.
