"""TP7, T5 : la recherche seule, sans le modèle de langage.

Usage : python scripts/t5_recherche.py "question" [TP7]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag import config  # noqa: E402
from rag.store import chercher  # noqa: E402

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    passages = chercher(sys.argv[1], tp=sys.argv[2].upper() if len(sys.argv) > 2 else None)
    if not passages:
        raise SystemExit("Aucun passage : lancez python -m rag.ingest")
    for p in passages:
        print(f"{p.score:.2f}  {p.source} | {p.section}\n      {' '.join(p.texte.split())[:110]}")
    print(f"\nRAG_SEUIL = {config.RAG_SEUIL} : modèle "
          + ("appelé" if passages[0].score >= config.RAG_SEUIL else "non appelé (abstention)"))
