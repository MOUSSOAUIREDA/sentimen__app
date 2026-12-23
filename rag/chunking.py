"""Découpage d'un document Markdown : par titres, puis par paquets de MOTS_MAX mots."""
import re
from dataclasses import dataclass

MOTS_MAX = 180
CHEVAUCHEMENT = 25

_TITRE = re.compile(r"^#{1,3} +(.+?)\s*#*$")
_CLOTURE = re.compile(r"^\s*(```|~~~)")
_COMMENTAIRE = re.compile(r"<!--.*?(?:-->|\Z)", re.S)


@dataclass(frozen=True)
class Chunk:
    source: str
    section: str
    tp: str
    numero: int
    texte: str

    @property
    def id(self) -> str:
        return f"{self.source}::{self.numero}"


def tp_du_nom(nom: str) -> str:
    m = re.search(r"TP\d+", nom)
    return m.group(0) if m else "AUTRE"


def nettoyer(texte: str) -> str:
    """Retire les commentaires HTML : invisibles à la lecture, ils peuvent cacher une consigne (T8)."""
    return _COMMENTAIRE.sub("", texte)


def sections(texte: str) -> list[tuple[str, str]]:
    """[(titre, corps)] ; un « # » dans un bloc de code n'est pas un titre."""
    resultat: list[tuple[str, list[str]]] = [("", [])]
    dans_code = False
    for ligne in texte.splitlines():
        if _CLOTURE.match(ligne):
            dans_code = not dans_code
        titre = None if dans_code else _TITRE.match(ligne)
        if titre:
            resultat.append((titre.group(1), []))
        else:
            resultat[-1][1].append(ligne)
    return [(t, "\n".join(corps).strip()) for t, corps in resultat if "\n".join(corps).strip()]


def fenetres(texte: str, taille: int, chevauchement: int) -> list[str]:
    """Paquets de « taille » mots ; les sauts de ligne sont gardés pour rester lisible."""
    if not 0 <= chevauchement < taille:
        raise ValueError("le chevauchement doit être inférieur à la taille")
    mots = list(re.finditer(r"\S+", texte))
    paquets = []
    for debut in range(0, len(mots), taille - chevauchement):
        fin = min(debut + taille, len(mots))
        paquets.append(texte[mots[debut].start() : mots[fin - 1].end()])
        if fin == len(mots):
            break
    return paquets


def decouper(source: str, texte: str) -> list[Chunk]:
    morceaux = [
        (titre, paquet)
        for titre, corps in sections(texte)
        for paquet in fenetres(corps, MOTS_MAX, CHEVAUCHEMENT)
    ]
    tp = tp_du_nom(source)
    return [Chunk(source, titre, tp, i, paquet) for i, (titre, paquet) in enumerate(morceaux)]
