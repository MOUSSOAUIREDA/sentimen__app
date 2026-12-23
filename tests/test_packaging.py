"""Tests du paquet installable (TP6)."""
import json
import tomllib
from pathlib import Path

import pytest

from sentiment_app import __version__, cli

RACINE = Path(__file__).resolve().parents[1]
sans_modele = pytest.mark.skipif(
    not (RACINE / "models" / "sentiment.joblib").exists(), reason="modèle non produit"
)


def test_version_a_une_seule_source(capsys):
    projet = tomllib.loads((RACINE / "pyproject.toml").read_text(encoding="utf-8"))
    assert "version" in projet["project"]["dynamic"]
    with pytest.raises(SystemExit) as sortie:
        cli.main(["--version"])
    assert sortie.value.code == 0
    assert capsys.readouterr().out.strip() == f"sentiment-app {__version__}"


def test_le_paquet_ne_contient_que_du_code():
    projet = tomllib.loads((RACINE / "pyproject.toml").read_text(encoding="utf-8"))
    paquets = set(projet["tool"]["setuptools"]["packages"])
    assert {"sentiment_app", "api", "ui"} <= paquets
    assert not paquets & {"tests", "data", "models", "src"}


def test_le_modele_se_place_ou_l_on_veut(monkeypatch, tmp_path):
    from sentiment_app.predict import chemin_modele

    monkeypatch.delenv("SENTIMENT_MODELE", raising=False)
    monkeypatch.delenv("MODEL_PATH", raising=False)
    assert chemin_modele() == RACINE / "models" / "sentiment.joblib"
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "docker.joblib"))
    assert chemin_modele() == tmp_path / "docker.joblib"
    monkeypatch.setenv("SENTIMENT_MODELE", str(tmp_path / "ailleurs.joblib"))
    assert chemin_modele() == tmp_path / "ailleurs.joblib"


def test_l_api_ne_bricole_plus_le_chemin_de_python():
    for fichier in (RACINE / "api").glob("*.py"):
        assert "sys.path" not in fichier.read_text(encoding="utf-8"), fichier.name


@sans_modele
@pytest.mark.parametrize("texte, attendu", [
    ("Livraison rapide, produit conforme, très satisfait", "POSITIVE"),
    ("xqzvb wlkptr grombu", "INDETERMINE"),
])
def test_commande_predict(capsys, texte, attendu):
    assert cli.main(["predict", texte]) == 0
    sortie = json.loads(capsys.readouterr().out)
    assert sortie["label"] == attendu and sortie["text"] == texte


def test_commande_sans_modele_code_1(capsys, monkeypatch, tmp_path):
    from sentiment_app import predict as module

    monkeypatch.setattr(module, "MODELE", tmp_path / "absent.joblib")
    module.charger_modele.cache_clear()
    try:
        assert cli.main(["predict", "Très bien"]) == 1
    finally:
        module.charger_modele.cache_clear()
    assert "modèle introuvable" in capsys.readouterr().err
