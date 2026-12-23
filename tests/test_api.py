"""Tests des réponses de l'API (TP3)."""
from pathlib import Path

import pytest

MODELE = Path(__file__).resolve().parents[1] / "models" / "sentiment.joblib"
pytestmark = pytest.mark.skipif(not MODELE.exists(), reason="modèle non produit : python src/train.py")

POSITIF = "Livraison rapide, produit conforme, très satisfait"
NEGATIF = "Produit cassé et service injoignable, à fuir"


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as c:  # le « with » exécute le lifespan : le modèle est chargé
        yield c


def test_root(client):
    reponse = client.get("/")
    assert reponse.status_code == 200
    assert reponse.json()["docs"] == "/docs"


def test_health(client):
    reponse = client.get("/health")
    assert reponse.status_code == 200
    assert reponse.json() == {"status": "OK", "model": "tfidf-logreg (TP2, models/sentiment.joblib)"}


@pytest.mark.parametrize("texte, attendu", [(POSITIF, "POSITIVE"), (NEGATIF, "NEGATIVE")])
def test_predict_avis_evident(client, texte, attendu):
    reponse = client.post("/predict", json={"text": texte})
    assert reponse.status_code == 200
    corps = reponse.json()
    assert corps["label"] == attendu and corps["text"] == texte
    assert 0.6 <= corps["score"] <= 1


def test_predict_mots_inventes_indetermine(client):
    corps = client.post("/predict", json={"text": "xqzvb wlkptr grombu"}).json()
    assert corps["label"] == "INDETERMINE"
    assert corps["score"] < 0.6  # le score reste renvoyé


def test_predict_texte_tronque_a_100_caracteres(client):
    texte = "Très bon produit. " * 20
    assert client.post("/predict", json={"text": texte}).json()["text"] == texte[:100]


@pytest.mark.parametrize("corps", [{"text": ""}, {"text": "   "}, {}, {"text": 42}, {"text": None}])
def test_predict_corps_refuse_422(client, corps):
    assert client.post("/predict", json=corps).status_code == 422


def test_predict_n_accepte_que_post(client):
    assert client.get("/predict").status_code == 405
