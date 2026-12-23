"""Le contrat de l'API : ce qu'une requête doit contenir, ce qu'une réponse peut contenir."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Label = Literal["POSITIVE", "NEGATIVE", "INDETERMINE"]


class PredictRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"example": {"text": "Livraison rapide, produit conforme, très satisfait"}}
    )

    text: str = Field(min_length=1, max_length=2000, description="L'avis à classer")

    @field_validator("text")
    @classmethod
    def pas_que_des_blancs(cls, valeur: str) -> str:
        """Même règle que predict() : un texte de blancs est refusé ici, avec un 422 standard."""
        if not valeur.strip():
            raise ValueError("texte vide")
        return valeur


class PredictResponse(BaseModel):
    label: Label
    score: float = Field(ge=0, le=1, description="Confiance dans la classe prédite")
    text: str = Field(description="Les 100 premiers caractères de l'avis")


class HealthResponse(BaseModel):
    status: str
    model: str
