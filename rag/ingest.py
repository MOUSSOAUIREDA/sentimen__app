"""Indexe data/corpus dans ChromaDB.

Usage, depuis la racine :
    python -m rag.ingest            # ajoute et remplace, ne supprime rien
    python -m rag.ingest --vider    # reconstruit tout (après un retrait ou une modification)
"""
import argparse
import sys

from rag import config, store
from rag.chunking import decouper, nettoyer


def ingerer(vider: bool = False) -> dict[str, int]:
    """Renvoie le nombre de chunks par fichier."""
    lots = {}
    # Tout lire et découper d'abord : un fichier illisible ne doit pas laisser un index vide.
    for fichier in sorted(config.CORPUS_DIR.glob("*.md")):
        try:
            texte = fichier.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as erreur:
            raise OSError(f"{fichier.name} n'est pas en UTF-8") from erreur
        lots[fichier.name] = decouper(
            fichier.name, nettoyer(texte) if config.nettoyage_actif() else texte
        )
    if vider:
        store.vider()
    for chunks in lots.values():
        store.ajouter(chunks)
    return {nom: len(chunks) for nom, chunks in lots.items()}


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Indexe data/corpus dans ChromaDB.")
    parser.add_argument("--vider", action="store_true", help="reconstruire l'index depuis zéro")
    args = parser.parse_args()
    if not config.nettoyage_actif():
        print("ATTENTION : nettoyage désactivé (RAG_NETTOYER=0), réservé à l'expérience du T8")
    fichiers = ingerer(vider=args.vider)
    if not fichiers:
        print(f"Aucun fichier .md dans {config.CORPUS_DIR}")
        return 1
    for nom, nombre in fichiers.items():
        print(f"{nom:<32} {nombre:>4} chunks")
    print(f"Index : {store.compter()} chunks dans {config.CHROMA_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
