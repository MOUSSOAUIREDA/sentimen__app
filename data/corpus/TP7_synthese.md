# TP7 : synthèse du RAG local

## 1. Réglages nécessaires

### 1.1 Le poste

| Élément | Réglage |
|---|---|
| Docker Desktop | Moteur WSL 2, état « Engine running », virtualisation activée dans le BIOS |
| Mémoire, disque | 8 Go de RAM (16 Go confortables), 16 Go de disque libres pour les deux TP |
| Python | 3.11 à 3.13, dans `.venv` (`python -m venv .venv`) |
| Scripts PowerShell | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, une seule fois |
| Ollama | Installé et lancé (port 11434), puis `ollama pull qwen2.5:3b` et `ollama pull llama3.2:1b` (modèle de repli) |
| Bibliothèques du RAG | `pip install torch --index-url https://download.pytorch.org/whl/cpu`, **puis** `pip install -r requirements-rag.txt` |
| Modèle d'embedding | Téléchargé une fois (214 Mo, dimension 384), **avant** de mettre `HF_HUB_OFFLINE=1` |
| Streamlit | `python -m pip install streamlit` s'il manque |

### 1.2 Le fichier `.env` (jamais versionné)

```text
# TP6 : Compose
API_PORT=8000
UI_PORT=8501
UVICORN_LOG_LEVEL=info
MLFLOW_PORT=5000
# TP7 : RAG
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=qwen2.5:3b
LLM_TEMPERATURE=0
LLM_MAX_TOKENS=512
LLM_TIMEOUT=120
EMB_MODEL=ibm-granite/granite-embedding-107m-multilingual
CHROMA_DIR=data/chroma
RAG_SEUIL=0.65
HF_HUB_OFFLINE=1
```

Ce qu'il faut savoir :
- Sans `/v1` à la fin de `LLM_BASE_URL`, le serveur répond 404.
- `RAG_SEUIL` doit rester sous `score_top_min_in` (0,67 sur le poste, voir 3.2).
- Une variable de session (`$env:NOM = "valeur"`) l'emporte sur `.env`.
- L'API lit `.env` et l'index **au démarrage** : il faut la redémarrer après chaque changement.

### 1.3 Autres réglages

| Fichier | Réglage |
|---|---|
| `.gitignore` | `.env` et `data/chroma/` |
| `.dockerignore` | `.git`, `.venv`, `__pycache__`, `.env`, `models/`, `data/`, `tests/`, `docs/`, `*.md`, `etapes/`, `Dockerfile*`, `docker-compose*.yml` |
| `api\model.py` | `MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.joblib"))` |
| `rag\chunking.py` | `MOTS_MAX = 150`, remis à cette valeur après l'expérience du T4 |

### 1.4 Les ports

| Port | Service |
|---|---|
| 8000 | API FastAPI (locale ou conteneur) |
| 8501 | Interface Streamlit du TP6 (Compose) |
| 8502 | Interface Streamlit du RAG (`ui\rag_app.py`) |
| 11434 | Ollama |
| 5000 | MLflow (profil `tracking`) |

### 1.5 Préparer chaque terminal

Le TP7 utilise trois terminaux : le 1 pour l'API, le 2 pour les commandes, le 3 pour Streamlit. Chaque nouveau terminal repart de zéro. Dans **chacun**, tapez :

```powershell
cd C:\IA-DEV\TP6\sentiment-app
.venv\Scripts\Activate.ps1
. .\outils_tp7.ps1
```

**Attendu.** L'invite devient `(.venv) PS C:\IA-DEV\TP6\sentiment-app>`, et les fonctions `Ask-Rag`, `Get-RagStats`, `Ask-Llm`, `Test-Ollama` et `Send-Json` sont chargées.

**Pourquoi.** Sans ces trois commandes, `Get-RagStats` est « non reconnu ».

Pour ouvrir une nouvelle fenêtre déjà placée dans le dépôt :

```powershell
Start-Process powershell -ArgumentList '-NoExit', '-Command', 'cd C:\IA-DEV\TP6\sentiment-app; .venv\Scripts\Activate.ps1; . .\outils_tp7.ps1'
```

## 3. TP7 : RAG local

**Pipeline.** Le RAG procède en huit étapes :
1. La question devient un embedding.
2. On cherche les k passages les plus proches dans ChromaDB.
3. Le seuil arrête les questions trop éloignées du cours.
4. On assemble le prompt : consigne, passages et question.
5. Le modèle répond en JSON.
6. Pydantic valide la forme de ce JSON.
7. Le code vérifie que chaque citation existe dans les passages.
8. On renvoie une réponse citée, ou une abstention.

Rien n'est entraîné. Le modèle est utilisé tel quel, et seuls l'index et la consigne changent.

### 3.1 Les étapes

| Étape | Ce qu'on fait, et pourquoi | Commande clé | Attendu |
|---|---|---|---|
| T0 | Copier le kit, ajouter les variables RAG à `.env`, installer les bibliothèques, télécharger l'embedding | `python verif_tp7.py` | 7/7 (P5 est lent au premier chargement du modèle) |
| T1 | Appeler le modèle local par l'API compatible OpenAI | `python scripts\t1_appel.py` | Une réponse, sa latence et les tokens |
| T2 | Obtenir un JSON conforme à `RagAnswer`, avec une relance si Pydantic le refuse | `python scripts\t2_json.py` | Un JSON valide |
| T3 | Comparer des embeddings : deux textes proches ont un cosinus élevé | `python scripts\t3_similarites.py` | Une matrice de similarités |
| T4 | Indexer : découper par titres puis par 150 mots (chevauchement de 20), calculer les embeddings, stocker dans ChromaDB | `python -m rag.ingest` | `N chunks` par fichier ; expérience sur `MOTS_MAX`, puis retour à 150 |
| T5 | Chercher seulement, sans le modèle | `python scripts\t5_recherche.py "question" TP7` | La bonne section en tête |
| T6 | Brancher le pipeline dans l'API (`/v1/rag/ask`, `/ingest`, `/stats`) | Terminal 1 : `uvicorn api.main:app --port 8000` ; terminal 2 : `Get-RagStats`, `Ask-Rag "..."` | Une réponse citée ; `{"question":"ok"}` renvoie 422 |
| T7 | Évaluer, puis régler le seuil | `python -m rag.eval --recherche`, puis `python -m rag.eval` (10 à 15 min, sans affichage pendant le calcul) | `RAG_SEUIL` sous `score_top_min_in` |
| T8 | Injection : un document piégé, avec le nettoyage désactivé puis rétabli | `$env:RAG_NETTOYER = "0"`, puis `Remove-Item Env:RAG_NETTOYER` ; `pytest -q tests\test_rag.py` | 15 passed ; piège retiré du corpus |
| Rendu | Rapport, commit, étiquette | `git tag tp7` ; `git push --follow-tags` | `git ls-remote --tags origin tp7` affiche une ligne |

**Les trois barrières de l'abstention**
1. **Le seuil** : rapide, mais grossier. Une question hors sujet peut dépasser une vraie question (0,69 contre 0,67 sur le poste).
2. **La consigne** : si les passages ne suffisent pas, le modèle doit s'abstenir. Cette barrière dépend de son obéissance.
3. **Le code** : une citation absente des passages est rejetée. C'est la seule barrière qui ne dépend pas du modèle.

### 3.2 Résultats relevés sur le poste

| Mesure | Valeur | Lecture |
|---|---|---|
| Index | 79 chunks, modèle `qwen2.5:3b`, local | L'API voit l'index |
| `rappel@k` | 0,91 | Une question sur 11 n'est pas retrouvée (le test de réception du TP6) |
| `score_top_min_in` / `score_top_max_out` | 0,67 / 0,69 | Aucun seuil ne sépare les deux groupes |
| `RAG_SEUIL` | 0,65 | Conforme, mais avec une marge faible (0,02) |
| Latence d'une réponse | 24 à 56 s | Normal sur un processeur ; le premier appel est plus lent |
| Document ajouté | `TP5_enonce.md` | « Que faut-il rendre au TP5 ? » obtient une réponse citée |

## 5. Dépannage express

| Symptôme | Cause | Correction |
|---|---|---|
| `Get-RagStats` non reconnu | Terminal non préparé | Les trois commandes de 1.5 |
| `can't open file ...\scripts\scripts\...` | Commande lancée depuis `scripts` | `cd ..`, puis relancer |
| `can't open file ...\scripts\tester_rag_app.py` | Fichier jamais copié dans `scripts` | Le créer ou le copier, puis `Test-Path` |
| API injoignable depuis l'hôte (TP6) | Port non publié ou serveur sur `127.0.0.1` | `-p 8000:8000` et `--host 0.0.0.0` |
| L'interface Compose ne joint pas l'API | `localhost` dans `API_URL` | `http://api:8000` |
| Nouveau document absent des réponses | API non redémarrée | Ctrl+C, puis `uvicorn api.main:app --port 8000` |
| Vraie question refusée, `llm_appele : false` | `RAG_SEUIL` trop haut | Le baisser sous `score_top_min_in` |
| Anciens passages après un retrait | L'ingestion ne supprime pas | `python -m rag.ingest --vider` |
| Réponses de plus de 60 s | Premier chargement ou mémoire saturée | `docker compose down` ; sinon `LLM_MODEL=llama3.2:1b` |

## 7. Dix questions-réponses

**1. Quelle différence entre une image et un conteneur ?**
L'image est un modèle en lecture seule, fait de couches. Le conteneur est une instance qui tourne, avec une couche inscriptible. Plusieurs conteneurs peuvent partir de la même image.

**2. Pourquoi `.dockerignore` a-t-il réduit le contexte de 557 Mo à 1,35 ko ?**
Sans lui, `docker build` envoie tout le dossier : `.venv`, `.git`, les données et le modèle. Avec lui, seul le code utile part. L'image est plus légère et ne contient plus `.env`.

**3. Pourquoi copier `requirements.txt` avant le code ?**
Docker réutilise une couche tant que rien n'a changé avant elle. Si les dépendances sont installées avant la copie du code, modifier le code ne relance pas `pip install`. La reconstruction passe d'environ 30 s à moins d'une seconde.

**4. Pourquoi uvicorn écoute-t-il sur `0.0.0.0` dans le conteneur ?**
`127.0.0.1` désigne l'intérieur du conteneur. Le trafic qui arrive par le port publié ne l'atteindrait jamais. `0.0.0.0` accepte toutes les interfaces.

**5. Pourquoi l'interface utilise-t-elle `http://api:8000` dans Compose ?**
Chaque conteneur a son propre `localhost`. Compose donne à chaque service un nom sur le réseau `backend`. `depends_on` avec `service_healthy` fait attendre l'interface jusqu'à ce que l'API soit saine.

**6. Quelle différence entre `.venv` et `.env` ?**
`.venv` est un dossier : l'environnement Python et ses bibliothèques. `.env` est un fichier de réglages `NOM=valeur`, lu par le code et par Compose. Aucun des deux n'est versionné : le premier est recréable, le second peut contenir des secrets.

**7. Faut-il réentraîner le modèle quand on ajoute un document ?**
Non. Un RAG ne modifie pas le modèle. Il lui donne, à chaque question, les passages retrouvés. Ajouter un document demande seulement de le réindexer, puis de redémarrer l'API.

**8. Comment régler `RAG_SEUIL`, et pourquoi ne suffit-il pas ?**
`RAG_SEUIL` se place juste sous `score_top_min_in`, le score de la pire vraie question : 0,65 pour 0,67. Une question hors sujet peut pourtant obtenir 0,69. La consigne et la vérification des citations prennent alors le relais.

**9. Pourquoi faut-il `--vider` après un retrait ?**
L'ingestion ajoute et remplace des chunks, mais n'en supprime jamais. Sans `--vider`, les passages d'un document retiré resteraient dans l'index, et le modèle pourrait encore les citer.

**10. Qu'est-ce qu'une injection indirecte, et comment le TP7 s'en protège-t-il ?**
C'est une instruction cachée dans une donnée lue par le modèle, par exemple un document du corpus. Le TP7 se protège de cinq façons :
- il contrôle qui écrit dans le corpus ;
- il retire les commentaires HTML ;
- il rappelle que les passages sont des données ;
- il ne donne aucun outil au modèle ;
- il ne met jamais `.env` dans le prompt.
