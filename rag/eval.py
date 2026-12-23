"""Évalue le RAG sur data/eval_rag.jsonl (11 questions du cours, 6 hors sujet).

Usage :
    python -m rag.eval --recherche   # recherche seule, sans le modèle de langage
    python -m rag.eval               # pipeline complet (10 à 15 minutes sur un processeur)
"""
import argparse
import json
import sys
from typing import Any

from rag import config
from rag.store import chercher


def lire_questions() -> list[dict[str, Any]]:
    lignes = config.JEU_EVAL.read_text(encoding="utf-8").splitlines()
    return [json.loads(ligne) for ligne in lignes if ligne.strip()]


def evaluer_recherche(questions: list[dict[str, Any]], k: int) -> dict[str, float]:
    """Un passage est le bon s'il contient le texte attendu : la bonne source ne suffit pas."""
    trouvees, scores_in, scores_out = 0, [], []
    for q in questions:
        passages = chercher(q["question"], k=k)
        score = passages[0].score if passages else 0.0
        if q["attendu"] is None:
            scores_out.append(score)
            etat = "hors"
        else:
            scores_in.append(score)
            ok = any(q["attendu"] in p.texte for p in passages)
            trouvees += ok
            etat = "ok" if ok else "RATÉ"
        print(f"{etat:<5} {score:.2f}  {q['question']}")
    return {
        "rappel@k": trouvees / len(scores_in),
        "score_top_min_in": min(scores_in),
        "score_top_max_out": max(scores_out),
    }


def evaluer_complet(questions: list[dict[str, Any]], k: int) -> dict[str, float]:
    from rag.generate import repondre

    repondues = abstentions = rejetees = 0
    latences = []
    for q in questions:
        r = repondre(q["question"], k=k)
        repondues += q["attendu"] is not None and not r.answer.hors_corpus
        abstentions += q["attendu"] is None and r.answer.hors_corpus
        rejetees += r.citations_rejetees
        latences.append(r.latence_s)
        print(f"{'abstention' if r.answer.hors_corpus else 'réponse':<11}{r.latence_s:>6.1f} s  {q['question']}")
    n_in = sum(q["attendu"] is not None for q in questions)
    return {
        "taux_reponse_in": repondues / n_in,
        "taux_abstention_out": abstentions / (len(questions) - n_in),
        "citations_rejetees": float(rejetees),
        "latence_moyenne_s": sum(latences) / len(latences),
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Évalue la recherche, puis le pipeline complet.")
    parser.add_argument("--recherche", action="store_true", help="sans le modèle de langage")
    parser.add_argument("-k", type=int, default=4)
    args = parser.parse_args()

    questions = lire_questions()
    print(f"{len(questions)} questions, k = {args.k}, RAG_SEUIL = {config.RAG_SEUIL}\n")
    mesures = evaluer_recherche(questions, args.k)
    if not args.recherche:
        print()
        mesures |= evaluer_complet(questions, args.k)
    print()
    for nom, valeur in mesures.items():
        print(f"{nom:<20} {valeur:.2f}")
    if config.RAG_SEUIL >= mesures["score_top_min_in"]:
        print(f"RAG_SEUIL refuse de vraies questions : essayez {mesures['score_top_min_in'] - 0.02:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
