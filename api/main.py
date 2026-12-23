"""L'application FastAPI : démarrage, /health, /predict (TP3, TP4) et /v1/rag (TP7).

Lancer : uvicorn api.main:app --reload
"""
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from api.model import Classifier, load_model
from api.rag_router import router as rag_router
from api.schemas import HealthResponse, PredictRequest, PredictResponse

logging.basicConfig(level=logging.INFO, format="%(levelname)-6s %(message)s")
logger = logging.getLogger("sentiment")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Charge le modèle une seule fois. Sans modèle, l'API refuse de démarrer."""
    logger.info("Démarrage de l'API...")
    app.state.classifier = load_model()
    logger.info("Modèle chargé avec succès : %s", app.state.classifier.name)
    yield


app = FastAPI(
    title="Sentiment Analysis API",
    description="Classe un avis client, et répond aux questions sur le cours (RAG local).",
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(rag_router)


def _classifier(request: Request) -> Classifier:
    classifier = getattr(request.app.state, "classifier", None)
    if classifier is None:
        raise HTTPException(status_code=503, detail="modèle non chargé")
    return classifier


@app.get("/", summary="Accueil")
def root() -> dict[str, str]:
    return {"message": "Sentiment Analysis API", "docs": "/docs", "health": "/health"}


@app.get("/health", response_model=HealthResponse, summary="Santé de l'API")
def health_check(request: Request) -> HealthResponse:
    return HealthResponse(status="OK", model=_classifier(request).name)


@app.post("/predict", response_model=PredictResponse, summary="Classifier un texte")
def predict(requete: PredictRequest, request: Request) -> PredictResponse:
    classifier = _classifier(request)
    try:
        resultat = classifier.predict(requete.text)
    except Exception:
        # Le détail va dans le journal, jamais dans la réponse.
        logger.exception("Échec de la prédiction")
        raise HTTPException(status_code=500, detail="erreur interne") from None
    return PredictResponse(**resultat, text=requete.text[:100])
