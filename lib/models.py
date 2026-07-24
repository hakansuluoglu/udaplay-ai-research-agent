from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator


class GameRecord(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    name: str = Field(alias="Name", min_length=1)
    platform: str = Field(alias="Platform", min_length=1)
    genre: str = Field(alias="Genre", min_length=1)
    publisher: str = Field(alias="Publisher", min_length=1)
    description: str = Field(alias="Description", min_length=1)
    year_of_release: int = Field(alias="YearOfRelease", ge=1950, le=2100)
    source_path: str = ""


class RetrievedDocument(BaseModel):
    document_id: str
    content: str
    metadata: dict[str, Any]
    distance: float
    similarity: float
    collection_name: Literal["games", "web_memory"]
    source_type: Literal["dataset", "web_memory"]
    source: str


class RetrievalEvaluation(BaseModel):
    useful: bool
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str
    missing_information: list[str] = Field(default_factory=list)
    relevant_sources: list[str] = Field(default_factory=list)

    @field_validator("missing_information", "relevant_sources", mode="before")
    @classmethod
    def normalize_string_lists(cls, value):
        if value is None:
            return []
        if isinstance(value, str):
            return [value] if value.strip() else []
        return value


class WebSearchResult(BaseModel):
    title: str
    url: HttpUrl
    content: str
    score: float = Field(default=0.0, ge=0.0)


class WebKnowledgeRecord(BaseModel):
    fact_text: str
    original_question: str
    source_title: str
    source_url: HttpUrl
    accessed_at: datetime


class SourceCitation(BaseModel):
    title: str
    location: str
    source_type: Literal["dataset", "web"]


class AnswerReport(BaseModel):
    question: str
    answer: str
    confidence: Literal["high", "medium", "low"]
    source_type: Literal["dataset", "web", "web_memory", "mixed", "none"]
    citations: list[SourceCitation]
    tool_trace: list[str]
    decision_summary: str


class UdaPlayState(BaseModel):
    session_id: str
    original_question: str
    resolved_question: str = ""
    retrieved_documents: list[RetrievedDocument] = Field(default_factory=list)
    accepted_internal_documents: list[RetrievedDocument] = Field(default_factory=list)
    evaluation: RetrievalEvaluation | None = None
    web_results: list[WebSearchResult] = Field(default_factory=list)
    accepted_web_documents: list[RetrievedDocument] = Field(default_factory=list)
    final_report: AnswerReport | None = None
    tool_trace: list[str] = Field(default_factory=list)
    error_category: str | None = None
