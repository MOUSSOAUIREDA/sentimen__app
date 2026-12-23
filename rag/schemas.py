"""Les contrats du RAG : ce que le modèle doit produire, ce que l'API accepte et renvoie."""
from pydantic import BaseModel, Field, field_validator


class Citation(BaseModel):
    source: str = Field(description="Nom du fichier du passage")
    section: str = Field(default="", description="Titre de la section du passage")
    extrait: str = Field(description="Phrase recopiée mot pour mot depuis le passage")


class RagAnswer(BaseModel):
    """Le JSON que le modèle de langage doit produire."""

    reponse: str = Field(min_length=1)
    citations: list[Citation] = Field(description="Au moins une citation si hors_corpus est false ; [] sinon")
    hors_corpus: bool = Field(description="Vrai si les passages ne permettent pas de répondre")
    confiance: float = Field(ge=0, le=1)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    tp: str | None = Field(default=None, description="Limiter la recherche à un TP, par exemple TP7")
    k: int = Field(default=5, ge=1, le=8, description="Nombre de passages")

    @field_validator("question")
    @classmethod
    def pas_que_des_blancs(cls, valeur: str) -> str:
        if len(valeur.strip()) < 3:
            raise ValueError("la question doit contenir au moins 3 caractères")
        return valeur.strip()

    @field_validator("tp")
    @classmethod
    def tp_en_majuscules(cls, valeur: str | None) -> str | None:
        return valeur.strip().upper() or None if valeur else None


class Source(BaseModel):
    source: str
    section: str
    tp: str
    score: float


class RagResult(BaseModel):
    answer: RagAnswer
    sources: list[Source]
    llm_appele: bool
    citations_rejetees: int
    latence_s: float


class IngestRequest(BaseModel):
    vider: bool = Field(default=False, description="Reconstruire l'index depuis zéro")


class IngestResponse(BaseModel):
    fichiers: dict[str, int]
    total: int


class StatsResponse(BaseModel):
    chunks: int
    modele_llm: str
    modele_embedding: str
    seuil: float
    local: bool
