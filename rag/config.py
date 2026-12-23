"""Réglages du RAG, lus une fois au démarrage : une variable de session l'emporte sur .env."""
import os
from pathlib import Path
from urllib.parse import urlparse

RACINE = Path(__file__).resolve().parents[1]

try:
    from dotenv import load_dotenv
except ImportError:  # image Docker : Compose fournit déjà les variables (env_file)
    pass
else:
    load_dotenv(RACINE / ".env", encoding="utf-8-sig")


def _chemin(valeur: str) -> Path:
    chemin = Path(valeur)
    return chemin if chemin.is_absolute() else RACINE / chemin


LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/")
LLM_API_KEY = os.getenv("LLM_API_KEY", "ollama")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "640"))
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "240"))

EMB_MODEL = os.getenv("EMB_MODEL", "ibm-granite/granite-embedding-107m-multilingual")
CHROMA_DIR = _chemin(os.getenv("CHROMA_DIR", "data/chroma"))
CORPUS_DIR = _chemin(os.getenv("CORPUS_DIR", "data/corpus"))
JEU_EVAL = RACINE / "data" / "eval_rag.jsonl"
RAG_SEUIL = float(os.getenv("RAG_SEUIL", "0.62"))


def nettoyage_actif() -> bool:
    """Relu à chaque appel : le T8 le désactive avec $env:RAG_NETTOYER = "0"."""
    return os.getenv("RAG_NETTOYER", "1") != "0"


def llm_local() -> bool:
    """Vrai si les questions ne quittent pas le poste."""
    return urlparse(LLM_BASE_URL).hostname in {"localhost", "127.0.0.1", "::1"}
