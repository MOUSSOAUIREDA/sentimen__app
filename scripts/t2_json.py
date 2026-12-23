"""TP7, T2 : un JSON conforme à RagAnswer, avec une relance si Pydantic le refuse."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.client import LLMIndisponible, ReponseInvalide, appeler_json  # noqa: E402
from rag.generate import construire_messages  # noqa: E402
from rag.schemas import RagAnswer  # noqa: E402
from rag.store import Passage  # noqa: E402

PASSAGE = Passage("exemple.md", "Ports", "AUTRE", "L'API écoute sur le port 8000.", 1.0)

if __name__ == "__main__":
    try:
        reponse = appeler_json(construire_messages("Sur quel port écoute l'API ?", [PASSAGE]), RagAnswer)
    except (LLMIndisponible, ReponseInvalide) as erreur:
        raise SystemExit(f"Échec : {erreur}") from None
    print(reponse.model_dump_json(indent=2))
