"""Tests aux limites du contrat d'entrée (TP4, étape B).

PredictRequest promet un champ « text », chaîne de 1 à 2000 caractères, pas que des blancs.
Ce fichier vérifie cette promesse à ses frontières, puis au hasard (hypothesis).
"""
import json
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

MODELE = Path(__file__).resolve().parents[1] / "models" / "sentiment.joblib"
pytestmark = pytest.mark.skipif(not MODELE.exists(), reason="modèle non produit : python src/train.py")

ETIQUETTES = {"POSITIVE", "NEGATIVE", "INDETERMINE"}
BLANCS = " \t\n\r\x0b\x0c\x1c\x85\xa0\u2003\u3000"


@pytest.fixture(scope="module")
def client():
    """Portée « module » : l'API démarre une fois pour tout le fichier (hypothesis l'exige)."""
    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as c:  # le « with » exécute le lifespan : le modèle est chargé
        yield c


def en_json(valeur: object) -> bytes:
    """Corps de requête JSON, sous forme d'octets : permet aussi d'envoyer un corps invalide."""
    return json.dumps(valeur).encode("utf-8")


def verifier_forme_422(reponse) -> None:
    """La forme standard de FastAPI : une liste d'erreurs avec loc, msg et type."""
    assert reponse.status_code == 422
    detail = reponse.json()["detail"]
    assert isinstance(detail, list) and detail
    assert all({"loc", "msg", "type"} <= set(erreur) for erreur in detail)


CAS = [
    pytest.param(en_json({"text": ""}), 422, id="texte-vide"),
    pytest.param(en_json({"text": "   "}), 422, id="espaces"),
    pytest.param(en_json({"text": "a"}), 200, id="un-caractere"),
    pytest.param(en_json({"text": "a" * 2000}), 200, id="2000-caracteres"),
    pytest.param(en_json({"text": "a" * 2001}), 422, id="2001-caracteres"),
    pytest.param(en_json({}), 422, id="champ-absent"),
    pytest.param(en_json({"text": 42}), 422, id="nombre"),
    pytest.param(b"pas du json", 422, id="pas-du-json"),
]


@pytest.mark.parametrize("corps, code_attendu", CAS)
def test_frontieres_du_contrat(client, corps, code_attendu):
    reponse = client.post("/predict", content=corps, headers={"Content-Type": "application/json"})
    assert reponse.status_code == code_attendu
    if code_attendu == 422:
        verifier_forme_422(reponse)


@settings(deadline=None)
@given(texte=st.text(min_size=1, max_size=2000).filter(lambda t: t.strip()))
def test_tout_texte_non_blanc_recoit_un_verdict(client, texte):
    reponse = client.post("/predict", json={"text": texte})
    assert reponse.status_code == 200
    assert reponse.json()["label"] in ETIQUETTES
    assert 0 <= reponse.json()["score"] <= 1


@settings(deadline=None)
@given(texte=st.text(alphabet=BLANCS, min_size=1, max_size=50))
def test_tout_texte_de_blancs_est_refuse(client, texte):
    verifier_forme_422(client.post("/predict", json={"text": texte}))
