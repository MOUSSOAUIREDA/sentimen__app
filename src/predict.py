"""Compatibilité (TP6) : predict() vit maintenant dans sentiment_app/predict.py.

Les tests du TP2 et du TP4 écrivent encore « import predict ». À l'import, ce fichier se
remplace par le vrai module : les deux noms désignent le même objet.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # la racine
from sentiment_app import predict as _module  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(_module.main())

sys.modules[__name__] = _module
