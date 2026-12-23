"""TP7, T3 : matrice de cosinus ; deux textes proches ont un score élevé."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag.embeddings import encoder  # noqa: E402

TEXTES = [
    "Comment construire une image Docker ?",
    "Quelle commande crée une image de conteneur ?",
    "Le modèle hésite et préfère s'abstenir.",
    "La recette de la pâte à crêpes.",
]

if __name__ == "__main__":
    vecteurs = encoder(TEXTES)
    print(f"Dimension : {len(vecteurs[0])}\n")
    for i, texte in enumerate(TEXTES):
        print(f"[{i}] {texte}")
    print("\n     " + "".join(f"  [{i}] " for i in range(len(TEXTES))))
    for i, a in enumerate(vecteurs):
        print(f"[{i}]  " + "".join(f"{sum(x * y for x, y in zip(a, b, strict=True)):>6.2f}" for b in vecteurs))
