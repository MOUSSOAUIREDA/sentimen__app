"""TP7, T1 : un appel au modèle local, avec sa latence et ses tokens."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.client import LLMIndisponible, appeler  # noqa: E402
from rag import config  # noqa: E402

if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "En une phrase, qu'est-ce qu'un conteneur Docker ?"
    try:
        appel = appeler([{"role": "user", "content": question}])
    except LLMIndisponible as erreur:
        raise SystemExit(f"Modèle injoignable : {erreur}\nVérifiez : ollama list") from None
    print(f"Modèle   : {config.LLM_MODEL}\nQuestion : {question}\nRéponse  : {appel.texte}")
    print(f"Latence  : {appel.latence_s} s, tokens : {appel.tokens_entree} lus, {appel.tokens_sortie} écrits")
