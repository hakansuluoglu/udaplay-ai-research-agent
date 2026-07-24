from collections import defaultdict
from datetime import datetime, timezone
from typing import Protocol

from .models import AnswerReport, RetrievalEvaluation, RetrievedDocument, UdaPlayState
from .reporting import build_report
from .state_machine import StateMachine, Step
from .tools import (
    RetrievalEvaluator,
    SearchClient,
    evaluate_retrieval,
    game_web_search,
    persist_web_results,
    retrieve_game,
    validate_web_results,
)
from .vector_store import VectorStoreManager


class AnswerComposer(Protocol):
    def compose(self, query: str, documents: list[RetrievedDocument]) -> str: ...


class UdaPlayAgent:
    """Stateful internal-first research agent with persistent learned memory."""

    def __init__(
        self,
        *,
        store: VectorStoreManager,
        evaluator: RetrievalEvaluator,
        answer_composer: AnswerComposer,
        search_client: SearchClient,
        confidence_threshold: float = 0.75,
    ):
        self.store = store
        self.evaluator = evaluator
        self.answer_composer = answer_composer
        self.search_client = search_client
        self.confidence_threshold = confidence_threshold
        self.sessions: dict[str, list[str]] = defaultdict(list)
        self.machine = self._build_machine()

    def _trace(self, state: UdaPlayState, name: str, **updates) -> UdaPlayState:
        return state.model_copy(
            update={"tool_trace": [*state.tool_trace, name], **updates}
        )

    def _prepare_query(self, state: UdaPlayState) -> UdaPlayState:
        history = self.sessions[state.session_id]
        question = state.original_question.strip()
        pronouns = (" it ", " its ", " that game", " this game")
        padded = f" {question.casefold()} "
        resolved = question
        if history and any(token in padded for token in pronouns):
            resolved = f"{question} Context from the previous turn: {history[-1]}"
        return self._trace(state, "prepare_query", resolved_question=resolved)

    def _retrieve(self, state: UdaPlayState) -> UdaPlayState:
        try:
            documents = retrieve_game(state.resolved_question, self.store)
            return self._trace(state, "retrieve_game", retrieved_documents=documents)
        except Exception:
            return self._trace(
                state,
                "retrieve_game",
                retrieved_documents=[],
                error_category="retrieval_error",
            )

    def _evaluate(self, state: UdaPlayState) -> UdaPlayState:
        try:
            evaluation = evaluate_retrieval(
                state.resolved_question,
                state.retrieved_documents,
                self.evaluator,
                self.confidence_threshold,
            )
        except Exception:
            evaluation = RetrievalEvaluation(
                useful=False,
                confidence=0.0,
                reason="Internal evidence evaluation failed.",
                missing_information=["validated evidence"],
            )
            return self._trace(
                state,
                "evaluate_retrieval",
                evaluation=evaluation,
                accepted_internal_documents=[],
                error_category="evaluation_error",
            )
        accepted_documents: list[RetrievedDocument] = []
        if evaluation.useful:
            if evaluation.relevant_sources:
                selectors = {
                    selector.strip().casefold()
                    for selector in evaluation.relevant_sources
                    if selector.strip()
                }
                accepted_documents = [
                    document
                    for document in state.retrieved_documents
                    if document.source.casefold() in selectors
                ]
                if not accepted_documents:
                    accepted_documents = [
                        document
                        for document in state.retrieved_documents
                        if any(
                            selector in document.content.casefold()
                            for selector in selectors
                        )
                    ]
                if not accepted_documents:
                    accepted_documents = state.retrieved_documents
            else:
                accepted_documents = state.retrieved_documents
        return self._trace(
            state,
            "evaluate_retrieval",
            evaluation=evaluation,
            accepted_internal_documents=accepted_documents,
        )

    def _search_web(self, state: UdaPlayState) -> UdaPlayState:
        try:
            results = game_web_search(
                state.resolved_question, self.search_client, max_results=5
            )
            return self._trace(state, "game_web_search", web_results=results)
        except Exception:
            return self._trace(
                state,
                "game_web_search",
                error_category="service_error",
                web_results=[],
            )

    def _validate_web(self, state: UdaPlayState) -> UdaPlayState:
        if state.error_category == "service_error":
            evaluation = RetrievalEvaluation(
                useful=False,
                confidence=0.0,
                reason="Web search service failed.",
                missing_information=["web evidence"],
            )
            return self._trace(
                state,
                "validate_web_results",
                accepted_web_documents=[],
                evaluation=evaluation,
            )
        try:
            documents, evaluation = validate_web_results(
                state.resolved_question,
                state.web_results,
                self.evaluator,
                self.confidence_threshold,
            )
        except Exception:
            evaluation = RetrievalEvaluation(
                useful=False,
                confidence=0.0,
                reason="Web evidence evaluation failed.",
                missing_information=["validated web evidence"],
            )
            return self._trace(
                state,
                "validate_web_results",
                accepted_web_documents=[],
                evaluation=evaluation,
                error_category="evaluation_error",
            )
        return self._trace(
            state,
            "validate_web_results",
            accepted_web_documents=documents,
            evaluation=evaluation,
        )

    def _persist(self, state: UdaPlayState) -> UdaPlayState:
        try:
            persist_web_results(
                state.resolved_question,
                state.accepted_web_documents,
                self.store,
                datetime.now(timezone.utc),
            )
            return self._trace(state, "persist_web_memory")
        except Exception:
            return self._trace(
                state,
                "persist_web_memory",
                error_category="persistence_error",
            )

    def _build_report(self, state: UdaPlayState) -> UdaPlayState:
        web_route = "game_web_search" in state.tool_trace
        documents = (
            state.accepted_web_documents
            if web_route
            else state.accepted_internal_documents
        )
        evaluation = state.evaluation or RetrievalEvaluation(
            useful=False,
            confidence=0.0,
            reason="No evaluation was available.",
            missing_information=["answer evidence"],
        )
        error_category = state.error_category
        if documents and evaluation.useful:
            try:
                answer = self.answer_composer.compose(
                    state.resolved_question, documents
                )
            except Exception:
                answer = (
                    "I found relevant evidence but could not compose a reliable "
                    "answer."
                )
                evaluation = evaluation.model_copy(
                    update={
                        "useful": False,
                        "confidence": 0.0,
                        "reason": "Answer composition failed.",
                    }
                )
                error_category = "composition_error"
        else:
            answer = (
                "I could not find enough reliable, citable information to answer "
                "this question."
            )
        route_text = (
            f"Resolved query: {state.resolved_question}. "
            f"Evaluation confidence: {evaluation.confidence:.2f}. "
            f"Reason: {evaluation.reason}."
        )
        if error_category:
            route_text += f" Error category: {error_category}."
        traced = [*state.tool_trace, "build_report"]
        report = build_report(
            question=state.original_question,
            answer=answer,
            documents=documents,
            evaluation=evaluation,
            trace=traced,
            used_web_now=web_route,
            decision_summary=route_text,
        )
        return state.model_copy(
            update={
                "tool_trace": traced,
                "final_report": report,
                "error_category": error_category,
            }
        )

    def _build_machine(self) -> StateMachine:
        machine = StateMachine()
        for step in (
            Step("prepare_query", self._prepare_query),
            Step("retrieve_internal", self._retrieve),
            Step("evaluate_internal", self._evaluate),
            Step("search_web", self._search_web),
            Step("validate_web", self._validate_web),
            Step("persist_web_memory", self._persist),
            Step("build_report", self._build_report),
        ):
            machine.add_step(step)
        machine.connect("__entry__", "prepare_query")
        machine.connect("prepare_query", "retrieve_internal")
        machine.connect("retrieve_internal", "evaluate_internal")
        machine.connect_conditional(
            "evaluate_internal",
            lambda state: (
                "build_report"
                if state.error_category == "evaluation_error"
                or (state.evaluation and state.evaluation.useful)
                else "search_web"
            ),
        )
        machine.connect("search_web", "validate_web")
        machine.connect("validate_web", "persist_web_memory")
        machine.connect("persist_web_memory", "build_report")
        machine.connect("build_report", "__termination__")
        return machine

    def ask(self, question: str, session_id: str = "default") -> AnswerReport:
        final = self.machine.run(
            UdaPlayState(session_id=session_id, original_question=question)
        )
        if final.final_report is None:
            raise RuntimeError("Workflow terminated without a report")
        self.sessions[session_id].append(final.resolved_question)
        return final.final_report
