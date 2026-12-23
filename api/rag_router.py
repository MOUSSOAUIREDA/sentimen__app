"""Routes du RAG (TP7) : /v1/rag/ask, /v1/rag/ingest, /v1/rag/stats.

Les bibliothèques du RAG (chromadb, sentence-transformers) ne sont importées qu'au premier
appel : l'API de sentiment démarre sans elles, notamment dans l'image Docker du TP6.
"""
import logging
import threading

from fastapi import APIRouter, HTTPException

from llm.client import LLMIndisponible
from rag import config
from rag.schemas import AskRequest, IngestRequest, IngestResponse, RagResult, StatsResponse

router = APIRouter(prefix="/v1/rag", tags=["rag"])
logger = logging.getLogger("sentiment")
_verrou_ingestion = threading.Lock()
NON_INSTALLE = "RAG non installé : pip install -r requirements-rag.txt"


def _indisponible(erreur: Exception) -> HTTPException:
    """Traduit une panne connue en 503 ; le détail technique reste dans le journal."""
    logger.error("RAG indisponible : %s", erreur)
    if isinstance(erreur, ImportError):
        return HTTPException(503, NON_INSTALLE)
    if isinstance(erreur, LLMIndisponible):
        return HTTPException(503, "Modèle de langage injoignable : vérifiez Ollama et LLM_MODEL")
    return HTTPException(503, "Modèle d'embedding ou index indisponible : python verif_tp7.py")


@router.post("/ask", response_model=RagResult, summary="Poser une question sur le cours")
def ask(requete: AskRequest) -> RagResult:
    try:
        from rag.generate import repondre

        return repondre(requete.question, k=requete.k, tp=requete.tp)
    except (ImportError, LLMIndisponible, OSError) as erreur:
        raise _indisponible(erreur) from None


@router.post("/ingest", response_model=IngestResponse, summary="Réindexer le corpus")
def ingest(requete: IngestRequest) -> IngestResponse:
    if not _verrou_ingestion.acquire(blocking=False):
        raise HTTPException(409, "une réindexation est déjà en cours")
    try:
        from rag.ingest import ingerer
        from rag.store import compter

        fichiers = ingerer(vider=requete.vider)
        return IngestResponse(fichiers=fichiers, total=compter())
    except (ImportError, OSError) as erreur:
        raise _indisponible(erreur) from None
    finally:
        _verrou_ingestion.release()


@router.get("/stats", response_model=StatsResponse, summary="État de l'index")
def stats() -> StatsResponse:
    try:
        from rag.store import compter

        chunks = compter()
    except (ImportError, OSError) as erreur:
        raise _indisponible(erreur) from None
    return StatsResponse(
        chunks=chunks,
        modele_llm=config.LLM_MODEL,
        modele_embedding=config.EMB_MODEL,
        seuil=config.RAG_SEUIL,
        local=config.llm_local(),
    )
