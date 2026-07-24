from .models import (
    AnswerReport,
    RetrievalEvaluation,
    RetrievedDocument,
    SourceCitation,
)


def _confidence_label(value: float) -> str:
    if value >= 0.85:
        return "high"
    if value >= 0.60:
        return "medium"
    return "low"


def build_report(
    *,
    question: str,
    answer: str,
    documents: list[RetrievedDocument],
    evaluation: RetrievalEvaluation,
    trace: list[str],
    used_web_now: bool,
    decision_summary: str,
) -> AnswerReport:
    citations: list[SourceCitation] = []
    seen: set[str] = set()
    for document in documents:
        if document.source in seen:
            continue
        seen.add(document.source)
        title = str(
            document.metadata.get("source_title")
            or document.metadata.get("name")
            or document.document_id
        )
        citations.append(
            SourceCitation(
                title=title,
                location=document.source,
                source_type=(
                    "dataset" if document.source_type == "dataset" else "web"
                ),
            )
        )

    source_types = {document.source_type for document in documents}
    if not documents:
        source_type = "none"
    elif source_types == {"dataset"}:
        source_type = "dataset"
    elif used_web_now:
        source_type = "web" if len(source_types) == 1 else "mixed"
    elif source_types == {"web_memory"}:
        source_type = "web_memory"
    else:
        source_type = "mixed"

    return AnswerReport(
        question=question,
        answer=answer,
        confidence=_confidence_label(evaluation.confidence),
        source_type=source_type,
        citations=citations,
        tool_trace=trace,
        decision_summary=decision_summary,
    )


def render_report(report: AnswerReport) -> str:
    source_lines = "\n".join(
        f"- {citation.title}: {citation.location}"
        for citation in report.citations
    ) or "- No citable source was available."
    trace = " -> ".join(report.tool_trace)
    return (
        f"{report.answer}\n\n"
        f"Confidence: {report.confidence}\n"
        f"Source type: {report.source_type}\n"
        f"Sources:\n{source_lines}\n\n"
        f"Decision: {report.decision_summary}\n"
        f"Tool trace: {trace}"
    )

