from datetime import datetime
from typing import Protocol

from .models import (
    RetrievalEvaluation,
    RetrievedDocument,
    WebKnowledgeRecord,
    WebSearchResult,
)
from .vector_store import VectorStoreManager


class RetrievalEvaluator(Protocol):
    def evaluate(
        self, query: str, documents: list[RetrievedDocument]
    ) -> RetrievalEvaluation: ...


class SearchClient(Protocol):
    def search(self, query: str, max_results: int) -> list[dict]: ...


def retrieve_game(
    query: str, store: VectorStoreManager, n_results: int = 4
) -> list[RetrievedDocument]:
    """Search both the supplied game dataset and learned web memory."""
    return store.query_internal(query, n_results=n_results)


def evaluate_retrieval(
    query: str,
    documents: list[RetrievedDocument],
    evaluator: RetrievalEvaluator,
    threshold: float = 0.75,
) -> RetrievalEvaluation:
    """Accept retrieval only when it is citable, useful, and confident."""
    if not documents or any(not document.source for document in documents):
        return RetrievalEvaluation(
            useful=False,
            confidence=0.0,
            reason="Internal retrieval returned no citable evidence.",
            missing_information=["citable evidence"],
        )
    evaluation = evaluator.evaluate(query, documents)
    if not evaluation.useful or evaluation.confidence < threshold:
        return evaluation.model_copy(update={"useful": False})
    return evaluation


def game_web_search(
    query: str, search_client: SearchClient, max_results: int = 5
) -> list[WebSearchResult]:
    """Search Tavily-compatible web results and normalize valid evidence."""
    raw_results = search_client.search(query, max_results=max_results)
    return [
        WebSearchResult.model_validate(result)
        for result in raw_results
        if result.get("url") and result.get("content")
    ]


def _web_documents(results: list[WebSearchResult]) -> list[RetrievedDocument]:
    return [
        RetrievedDocument(
            document_id=f"web-{index}",
            content=result.content,
            metadata={
                "source_title": result.title,
                "source": str(result.url),
            },
            distance=max(0.0, 1.0 - min(1.0, result.score)),
            similarity=min(1.0, result.score),
            collection_name="web_memory",
            source_type="web_memory",
            source=str(result.url),
        )
        for index, result in enumerate(results)
    ]


def validate_web_results(
    query: str,
    results: list[WebSearchResult],
    evaluator: RetrievalEvaluator,
    threshold: float,
) -> tuple[list[RetrievedDocument], RetrievalEvaluation]:
    documents = _web_documents(results)
    if not documents:
        return [], evaluate_retrieval(query, [], evaluator, threshold)

    accepted: list[RetrievedDocument] = []
    accepted_evaluations: list[RetrievalEvaluation] = []
    rejected_evaluations: list[RetrievalEvaluation] = []
    for document in documents:
        evaluation = evaluate_retrieval(query, [document], evaluator, threshold)
        if evaluation.useful:
            accepted.append(document)
            accepted_evaluations.append(evaluation)
        else:
            rejected_evaluations.append(evaluation)

    if accepted:
        return accepted, RetrievalEvaluation(
            useful=True,
            confidence=min(item.confidence for item in accepted_evaluations),
            reason=(
                f"{len(accepted)} of {len(documents)} web sources individually "
                "passed relevance evaluation."
            ),
            missing_information=[],
            relevant_sources=[document.source for document in accepted],
        )

    strongest = max(
        rejected_evaluations,
        key=lambda item: item.confidence,
        default=RetrievalEvaluation(
            useful=False,
            confidence=0.0,
            reason="Web search returned no citable evidence.",
            missing_information=["citable web evidence"],
        ),
    )
    return [], strongest.model_copy(
        update={"useful": False, "relevant_sources": []}
    )


def persist_web_results(
    question: str,
    documents: list[RetrievedDocument],
    store: VectorStoreManager,
    accessed_at: datetime,
) -> int:
    records = [
        WebKnowledgeRecord(
            fact_text=document.content,
            original_question=question,
            source_title=str(document.metadata.get("source_title", "Web source")),
            source_url=document.source,
            accessed_at=accessed_at,
        )
        for document in documents
        if document.source.startswith(("http://", "https://"))
        and document.content.strip()
    ]
    return store.upsert_web_knowledge(records)
