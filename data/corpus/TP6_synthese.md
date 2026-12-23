# TP6 : synthèse

## 2. TP6 : conteneuriser l'API

**Idée.** Une **image** est un modèle figé, construit en couches. Un **conteneur** est une instance de l'image qui tourne. Compose décrit plusieurs conteneurs, leur réseau et leurs volumes dans un seul fichier.

| Étape | Ce qu'on fait, et pourquoi | Commande clé | Attendu |
|---|---|---|---|
| T0 | Vérifier Docker et pré-télécharger l'image de base | `docker run --rm hello-world` ; `docker pull python:3.12-slim` | « Hello from Docker! » |
| T1 | Appliquer le kit, créer `.env`, constater l'état de départ | `python appliquer_tp6.py` ; `Copy-Item .env.example .env` ; `pytest -q tests\test_tp6_conformite.py` | 19 failed, 1 passed : normal, le TP va les faire passer |
| T2 | Lire le chemin du modèle dans une variable, pour pouvoir le monter depuis l'extérieur | Modifier `api\model.py` (1.3) | L'API marche toujours en local |
| T3 | Dockerfile v1, puis `.dockerignore`. Le **contexte** est tout ce que Docker reçoit | `docker build -t sentiment-api:v1 .` | Contexte de 557 Mo à 1,35 ko ; image de 1,46 Go à 707 Mo |
| T4 | Mesurer la taille, les couches et le cache | `docker image ls sentiment-api` ; `docker history sentiment-api:v1` | v1 : une ligne de code changée relance `pip install` (environ 30 s) |
| T5 | Dockerfile v2 : `requirements.txt` copié avant le code, utilisateur non root (uid 10001), `HEALTHCHECK` | `docker build -t sentiment-api:v2 .` | 557 Mo ; reconstruction en 0,6 s après un changement de code |
| T6 | Lancer à la main, avec le port publié et le modèle monté en lecture seule | `docker run -d --name api-tp6 -p 8000:8000 -v "${PWD}/models:/models:ro" sentiment-api:v2` | `/health` répond ; deux pannes provoquées : sans volume, puis serveur sur 127.0.0.1 |
| T7 | Dockerfile v3 en deux étapes (`builder`, puis `runtime`) | `docker build -t sentiment-api:v3 .` | 574 Mo : pas plus petite ici, car il n'y a rien à compiler |
| T8, T9 | Compose : services `api` et `ui` sur le réseau `backend`. `ui` attend que `api` soit saine (`service_healthy`) | `docker compose up -d --build --wait` | `docker compose ps` : deux services `healthy` ; interface sur http://localhost:8501 |
| T10 | Configuration par `.env`, lecture des journaux | `docker compose logs api --since 1m` ; `docker compose exec api env` | `UVICORN_LOG_LEVEL=warning` masque les journaux d'accès |
| T11 | MLflow facultatif : profil `tracking`, volume nommé | `docker compose --profile tracking up -d mlflow` | Les données survivent à `down`, pas à `down -v` |
| T12 | Test de réception, puis tous les tests | `python scripts\smoke_test.py` ; `pytest -q` | 9/9 ; 25 passed |
| T13, T14 | Versionner, puis compléter le rapport | `git add ...` ; `git tag tp6` ; `git push --follow-tags` | `.env` n'apparaît pas dans `git status` |

**Les trois pièges du TP6**

1. Si `./models` n'existe pas, Docker crée un dossier vide sans erreur, puis l'API plante.
2. Dans un conteneur, uvicorn doit écouter sur `0.0.0.0`, pas sur `127.0.0.1`.
3. Dans Compose, l'interface joint l'API par `http://api:8000`, jamais par `localhost`.

Pour arrêter les services : `docker compose down`. Ils libèrent alors la mémoire utile au TP7.
