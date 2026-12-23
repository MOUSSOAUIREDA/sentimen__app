"""Prérequis du TP7 : sept contrôles. Usage : python verif_tp7.py (P5 est lent la première fois)."""
import sys
from importlib.util import find_spec

import httpx

from rag import config


def p1() -> str:
    assert (3, 11) <= sys.version_info[:2] <= (3, 13), "Python 3.11 à 3.13 attendu"
    assert sys.prefix != sys.base_prefix, "activez .venv"
    return f"Python {sys.version.split()[0]}, environnement actif"


def p2() -> str:
    assert (config.RACINE / ".env").exists(), "fichier .env absent : Copy-Item .env.example .env"
    assert config.LLM_BASE_URL.endswith("/v1"), "LLM_BASE_URL doit finir par /v1 (sinon 404)"
    return f".env lu, seuil {config.RAG_SEUIL}"


def p3() -> str:
    absents = [m for m in ("chromadb", "sentence_transformers", "torch") if find_spec(m) is None]
    assert not absents, f"absents : {', '.join(absents)} (pip install -r requirements-rag.txt)"
    return "bibliothèques du RAG installées"


def p4() -> str:
    r = httpx.get(f"{config.LLM_BASE_URL}/models", timeout=5,
                  headers={"Authorization": f"Bearer {config.LLM_API_KEY}"})
    r.raise_for_status()
    modeles = [m["id"] for m in r.json().get("data") or []]
    assert config.LLM_MODEL in modeles, f"modèle absent : ollama pull {config.LLM_MODEL}"
    return f"{config.LLM_MODEL} disponible"


def p5() -> str:
    from rag.embeddings import encoder

    return f"embedding chargé, dimension {len(encoder(['essai'])[0])}"


def p6() -> str:
    noms = [f.name for f in config.CORPUS_DIR.glob("*.md")]
    assert noms, "data/corpus est vide"
    assert "TP0_notes_piegees.md" not in noms, "retirez TP0_notes_piegees.md du corpus (T8)"
    return f"{len(noms)} documents dans le corpus"


def p7() -> str:
    lignes = (config.RACINE / ".gitignore").read_text(encoding="utf-8").splitlines()
    manquants = {".env", "data/chroma/"} - {ligne.strip() for ligne in lignes}
    assert not manquants, f"à ajouter à .gitignore : {', '.join(manquants)}"
    return ".env et data/chroma/ hors de Git"


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    controles = [p1, p2, p3, p4, p5, p6, p7]
    reussis = 0
    for controle in controles:
        try:
            etat, message = "OK   ", controle()
            reussis += 1
        except Exception as erreur:  # un diagnostic affiche la panne et continue
            etat, message = "ÉCHEC", str(erreur) or type(erreur).__name__
        print(f"[{etat}] {controle.__name__.upper()}  {message.splitlines()[0]}")
    print(f"\nRésultat : {reussis}/{len(controles)}")
    return 0 if reussis == len(controles) else 1


if __name__ == "__main__":
    raise SystemExit(main())
