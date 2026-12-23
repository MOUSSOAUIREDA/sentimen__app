"""La commande sentiment (TP6) : predict, serve, ui et --version."""
import argparse
import json
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

from sentiment_app import __version__


def _predict(texte: str) -> int:
    """Passe par api/model.py, comme l'API : le seuil d'abstention s'applique aussi ici."""
    from api.model import load_model

    if not texte.strip():
        print("texte vide", file=sys.stderr)
        return 2
    try:
        resultat = load_model().predict(texte)
    except FileNotFoundError as erreur:
        print(erreur, file=sys.stderr)
        return 1
    print(json.dumps({**resultat, "text": texte[:100]}, ensure_ascii=False))
    return 0


def _serve(host: str, port: int) -> int:
    import uvicorn

    uvicorn.run("api.main:app", host=host, port=port)
    return 0


def _ui(port: int) -> int:
    if find_spec("streamlit") is None:
        print("Streamlit absent : pip install 'sentiment-app[ui]'", file=sys.stderr)
        return 1
    import ui

    page = Path(str(ui.__file__)).with_name("app.py")
    return subprocess.call(
        [sys.executable, "-m", "streamlit", "run", str(page), "--server.port", str(port)]
    )


def main(argv: list[str] | None = None) -> int:
    for flux in (sys.stdout, sys.stderr):
        if hasattr(flux, "reconfigure"):
            flux.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="sentiment", description="Analyse de sentiment des avis")
    parser.add_argument("--version", action="version", version=f"sentiment-app {__version__}")
    commandes = parser.add_subparsers(dest="commande", required=True)

    p = commandes.add_parser("predict", help="classer un avis")
    p.add_argument("texte")
    s = commandes.add_parser("serve", help="lancer l'API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    u = commandes.add_parser("ui", help="lancer la page Streamlit")
    u.add_argument("--port", type=int, default=8501)

    args = parser.parse_args(argv)
    if args.commande == "predict":
        return _predict(args.texte)
    if args.commande == "serve":
        return _serve(args.host, args.port)
    return _ui(args.port)
