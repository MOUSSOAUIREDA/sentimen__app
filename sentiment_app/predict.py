"""Prédiction unitaire : la fonction que l'API appelle (TP2, déplacée dans le paquet au TP6).

Usage :
  python src/predict.py "Livraison rapide, très satisfait"
  >>> from sentiment_app.predict import predict ; predict("texte")
"""
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, TypedDict

import joblib

RACINE = Path(__file__).resolve().parents[1]


class Sortie(TypedDict):
    """Ce que predict() renvoie : l'étiquette brute du modèle et sa confiance."""

    label: str
    score: float


def chemin_modele() -> Path:
    """SENTIMENT_MODELE (paquet), sinon MODEL_PATH (Docker), sinon le modèle du dépôt."""
    return Path(
        os.environ.get("SENTIMENT_MODELE")
        or os.environ.get("MODEL_PATH")
        or RACINE / "models" / "sentiment.joblib"
    )


MODELE = chemin_modele()


@lru_cache(maxsize=1)
def charger_modele() -> Any:
    """Chargé une seule fois par processus, pas à chaque appel."""
    if not MODELE.exists():
        raise FileNotFoundError(
            f"modèle introuvable : {MODELE}. Lancez python src/train.py, "
            "ou indiquez son chemin dans la variable SENTIMENT_MODELE"
        )
    return joblib.load(MODELE)


def predict(texte: str) -> Sortie:
    """Renvoie {'label': 'positive'|'negative', 'score': float}."""
    if not isinstance(texte, str) or not texte.strip():
        raise ValueError("texte vide")
    pipeline = charger_modele()
    etiquette = str(pipeline.predict([texte])[0])
    score = float(pipeline.predict_proba([texte]).max())
    return {"label": etiquette, "score": round(score, 4)}


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    resultat = predict(" ".join(sys.argv[1:]))
    print(f"{resultat['label']} (confiance {resultat['score']:.0%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
