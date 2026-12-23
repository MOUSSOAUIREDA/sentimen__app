"""L'index ChromaDB : écrire des chunks, retrouver les plus proches d'une question."""
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from rag import config
from rag.chunking import Chunk
from rag.embeddings import encoder

COLLECTION = "cours"


@dataclass(frozen=True)
class Passage:
    source: str
    section: str
    tp: str
    texte: str
    score: float


@lru_cache(maxsize=1)
def _client() -> Any:
    import chromadb
    from chromadb.config import Settings

    config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(config.CHROMA_DIR), settings=Settings(anonymized_telemetry=False)
    )


def _collection() -> Any:
    return _client().get_or_create_collection(
        COLLECTION, metadata={"hnsw:space": "cosine"}, embedding_function=None
    )


def vider() -> None:
    _collection()  # garantit qu'elle existe avant de la supprimer
    _client().delete_collection(COLLECTION)


def compter() -> int:
    return int(_collection().count())


def ajouter(chunks: list[Chunk]) -> None:
    """Ajoute ou remplace des chunks ; n'en supprime jamais (voir vider)."""
    if not chunks:
        return
    _collection().upsert(
        ids=[c.id for c in chunks],
        documents=[c.texte for c in chunks],
        # Le titre de la section aide la recherche, sans entrer dans le texte cité.
        embeddings=encoder([f"{c.tp} {c.section}\n{c.texte}" for c in chunks]),
        metadatas=[{"source": c.source, "section": c.section, "tp": c.tp} for c in chunks],
    )


def chercher(question: str, k: int = 4, tp: str | None = None) -> list[Passage]:
    """Les k passages les plus proches, du meilleur au moins bon."""
    if compter() == 0:
        return []
    r = _collection().query(
        query_embeddings=encoder([question]), n_results=k, where={"tp": tp} if tp else None
    )
    return [
        Passage(m["source"], m["section"], m["tp"], texte, round(1 - distance, 4))
        for m, texte, distance in zip(
            r["metadatas"][0], r["documents"][0], r["distances"][0], strict=True
        )
    ]
