"""Client du modèle de langage, par l'API compatible OpenAI (Ollama par défaut).

Changer de serveur ne demande que LLM_BASE_URL, LLM_API_KEY et LLM_MODEL dans .env.
"""
import json
import time
from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from rag import config

M = TypeVar("M", bound=BaseModel)


class LLMIndisponible(RuntimeError):
    """Serveur arrêté, modèle absent, délai dépassé ou réponse illisible."""


class ReponseInvalide(ValueError):
    """Le modèle n'a pas produit un JSON conforme, même après une relance."""


@dataclass
class Appel:
    texte: str
    latence_s: float
    tokens_entree: int
    tokens_sortie: int


def appeler(messages: list[dict[str, str]], schema: dict[str, Any] | None = None) -> Appel:
    """Un appel au modèle. Avec un schéma, le serveur contraint la sortie à ce JSON."""
    import httpx

    corps: dict[str, Any] = {
        "model": config.LLM_MODEL,
        "messages": messages,
        "temperature": config.LLM_TEMPERATURE,
        "max_tokens": config.LLM_MAX_TOKENS,
    }
    if schema is not None:
        corps["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "reponse", "schema": schema},
        }
    debut = time.perf_counter()
    try:
        r = httpx.post(
            f"{config.LLM_BASE_URL}/chat/completions",
            json=corps,
            headers={"Authorization": f"Bearer {config.LLM_API_KEY}"},
            timeout=config.LLM_TIMEOUT,
        )
        r.raise_for_status()
        donnees = r.json()
        texte = donnees["choices"][0]["message"]["content"] or ""
    except (httpx.HTTPError, json.JSONDecodeError, KeyError, IndexError, TypeError) as erreur:
        raise LLMIndisponible(f"{config.LLM_BASE_URL} ({config.LLM_MODEL}) : {erreur!r}") from erreur
    usage = donnees.get("usage") or {}
    return Appel(
        texte=texte,
        latence_s=round(time.perf_counter() - debut, 2),
        tokens_entree=usage.get("prompt_tokens", 0),
        tokens_sortie=usage.get("completion_tokens", 0),
    )


def appeler_json(messages: list[dict[str, str]], modele: type[M], essais: int = 2) -> M:
    """Obtient un objet Pydantic ; si le JSON est refusé, relance avec le message d'erreur."""
    echange = list(messages)
    for _ in range(essais):
        appel = appeler(echange, schema=modele.model_json_schema())
        try:
            return modele.model_validate_json(appel.texte)
        except ValidationError as erreur:
            detail = "; ".join(f"{e['loc']} : {e['msg']}" for e in erreur.errors()[:3])
            echange = [
                *messages,
                {"role": "assistant", "content": appel.texte},
                {"role": "user", "content": f"JSON refusé ({detail}). Renvoie uniquement le JSON corrigé."},
            ]
    raise ReponseInvalide(f"JSON non conforme après {essais} essais")
