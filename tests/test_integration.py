"""Tests d'intégration : l'API telle qu'elle tourne vraiment (TP4, étape D).

Les tests du TP3 vérifient des réponses ; ceux-ci vérifient le démarrage de l'API
et son comportement quand le modèle manque ou tombe en panne.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest

MODELE = Path(__file__).resolve().parents[1] / "models" / "sentiment.joblib"
pytestmark = pytest.mark.skipif(not MODELE.exists(), reason="modèle non produit : python src/train.py")


def test_demarrage_reel_charge_le_modele():
    """D.1 (donné en exemple) : un client ouvert par « with » exécute le lifespan."""
    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as client:
        reponse = client.get("/health")
    assert reponse.status_code == 200
    assert "TP2" in reponse.json()["model"]


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as c:
        yield c


def test_modele_absent_refus_de_demarrer(monkeypatch, tmp_path):
    """D.2 : une API sans modèle ne répondra jamais juste ; la panne doit se voir au démarrage."""
    from fastapi.testclient import TestClient

    from api.main import app
    from sentiment_app import predict as module

    monkeypatch.setattr(module, "MODELE", tmp_path / "absent.joblib")
    module.charger_modele.cache_clear()
    try:
        with pytest.raises(FileNotFoundError, match="SENTIMENT_MODELE"), TestClient(app):
            pass
    finally:
        module.charger_modele.cache_clear()


def test_modele_retire_503(client, monkeypatch):
    """D.3 : indisponibilité passagère, l'API tourne mais ne peut pas répondre."""
    monkeypatch.setattr(client.app.state, "classifier", None)
    assert client.get("/health").status_code == 503
    assert client.post("/predict", json={"text": "Très bien"}).status_code == 503


@pytest.mark.parametrize("panne", [RuntimeError("bug interne"), ValueError("bug interne")])
def test_modele_en_panne_500_sans_detail(client, monkeypatch, panne):
    """D.4 : même un ValueError est une panne du serveur, pas une faute du client."""
    def en_panne(texte):
        raise panne

    monkeypatch.setattr(client.app.state.classifier, "predict", en_panne, raising=False)
    reponse = client.post("/predict", json={"text": "Très bien"})
    assert reponse.status_code == 500
    assert "bug interne" not in reponse.text


def test_etiquettes_inconnues_refusees(monkeypatch):
    import api.model as m

    monkeypatch.setattr(m, "charger_modele", lambda: SimpleNamespace(classes_=["neutre", "positive"]))
    with pytest.raises(ValueError, match="neutre"):
        m.load_model()
