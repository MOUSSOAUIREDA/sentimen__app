"""Embeddings : un texte devient un vecteur ; deux textes proches ont un cosinus élevé."""
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

from rag import config


@lru_cache(maxsize=1)
def _modele() -> Any:
    """Chargé une seule fois : le premier appel est lent."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(config.EMB_MODEL, device="cpu")


def encoder(textes: Sequence[str]) -> list[list[float]]:
    """Vecteurs de norme 1 : leur produit scalaire est directement le cosinus."""
    vecteurs = _modele().encode(list(textes), normalize_embeddings=True, show_progress_bar=False)
    return [[float(x) for x in v] for v in vecteurs]
