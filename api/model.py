"""Le raccord avec predict() : étiquettes du contrat, seuil d'abstention (TP3, TP4)."""
import os
from typing import TypedDict

from api.schemas import Label
from sentiment_app.predict import charger_modele, chemin_modele
from sentiment_app.predict import predict as _predict

MODEL_PATH = chemin_modele()  # MODEL_PATH ou SENTIMENT_MODELE dans l'environnement (TP6)
SEUIL_ABSTENTION = float(os.getenv("SEUIL_ABSTENTION", "0.60"))
NOM = "tfidf-logreg (TP2, models/sentiment.joblib)"
ETIQUETTES: dict[str, Label] = {"positive": "POSITIVE", "negative": "NEGATIVE"}


class Prediction(TypedDict):
    label: Label
    score: float


class Classifier:
    """Le modèle du TP2, vu par l'API."""

    name = NOM

    def predict(self, texte: str) -> Prediction:
        brut = _predict(texte)
        # Sous le seuil, on ne tranche pas : un humain doit lire l'avis.
        incertain = brut["score"] < SEUIL_ABSTENTION
        label: Label = "INDETERMINE" if incertain else ETIQUETTES[brut["label"]]
        return {"label": label, "score": brut["score"]}


def load_model() -> Classifier:
    """Charge le modèle et vérifie ses étiquettes : une surprise doit se voir au démarrage."""
    inconnues = {str(c) for c in charger_modele().classes_} - set(ETIQUETTES)
    if inconnues:
        raise ValueError(f"étiquettes inconnues dans le modèle : {sorted(inconnues)}")
    return Classifier()
