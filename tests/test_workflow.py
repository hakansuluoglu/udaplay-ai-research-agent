from conftest import FakeEvaluator, FakeSearchClient
from lib.game_loader import load_game_records
from lib.models import RetrievalEvaluation
from lib.vector_store import VectorStoreManager
from lib.workflow import UdaPlayAgent


class FakeComposer:
    def compose(self, query, documents):
        return documents[0].content.splitlines()[0]


class RoutingEvaluator:
    def __init__(self):
        self.calls = []

    def evaluate(self, query, documents):
        self.calls.append(query)
        fifa_documents = [
            document for document in documents if "EA Vancouver" in document.content
        ]
        has_fifa_fact = bool(fifa_documents)
        if "FIFA 21" in query and not has_fifa_fact:
            return RetrievalEvaluation(
                useful=False,
                confidence=0.3,
                reason="Developer absent from internal evidence.",
                missing_information=["developer"],
            )
        return RetrievalEvaluation(
            useful=True,
            confidence=0.9,
            reason="The requested fact is present.",
            relevant_sources=(
                [document.source for document in fifa_documents]
                if fifa_documents
                else [documents[0].source]
            ),
        )


def _agent(tmp_path, solution_dir, embedding_function, search_client, evaluator=None):
    store = VectorStoreManager(tmp_path / "chroma", embedding_function)
    store.upsert_games(load_game_records(solution_dir / "games"))
    return UdaPlayAgent(
        store=store,
        evaluator=evaluator or RoutingEvaluator(),
        answer_composer=FakeComposer(),
        search_client=search_client,
        confidence_threshold=0.75,
    )


def test_accepted_internal_answer_never_calls_tavily(
    tmp_path, solution_dir, embedding_function
):
    search = FakeSearchClient()
    agent = _agent(tmp_path, solution_dir, embedding_function, search)

    report = agent.ask(
        "When were Pokémon Gold and Silver released?", session_id="pokemon"
    )

    assert search.calls == []
    assert report.tool_trace == [
        "prepare_query",
        "retrieve_game",
        "evaluate_retrieval",
        "build_report",
    ]
    assert report.source_type == "dataset"


def test_rejected_internal_answer_searches_once_and_persists(
    tmp_path, solution_dir, embedding_function
):
    search = FakeSearchClient(
        [
            {
                "title": "FIFA 21",
                "url": "https://example.test/fifa-21",
                "content": (
                    "FIFA 21 was developed by EA Vancouver and EA Romania. "
                    "It was released for Windows, PlayStation, Xbox, and Nintendo Switch."
                ),
                "score": 0.95,
            }
        ]
    )
    agent = _agent(tmp_path, solution_dir, embedding_function, search)

    report = agent.ask("Who developed FIFA 21?", session_id="fifa")

    assert len(search.calls) == 1
    assert report.source_type == "web"
    assert report.tool_trace == [
        "prepare_query",
        "retrieve_game",
        "evaluate_retrieval",
        "game_web_search",
        "validate_web_results",
        "persist_web_memory",
        "build_report",
    ]
    assert agent.store.web_memory_count == 1


def test_fresh_agent_reuses_web_memory_without_tavily(
    tmp_path, solution_dir, embedding_function
):
    path = tmp_path / "chroma"
    first_search = FakeSearchClient(
        [
            {
                "title": "FIFA 21",
                "url": "https://example.test/fifa-21",
                "content": "FIFA 21 was developed by EA Vancouver and EA Romania.",
                "score": 0.95,
            }
        ]
    )
    first = _agent(tmp_path, solution_dir, embedding_function, first_search)
    first.ask("Who developed FIFA 21?", session_id="first")

    second_search = FakeSearchClient()
    reopened_store = VectorStoreManager(path, embedding_function)
    second = UdaPlayAgent(
        store=reopened_store,
        evaluator=RoutingEvaluator(),
        answer_composer=FakeComposer(),
        search_client=second_search,
        confidence_threshold=0.75,
    )
    report = second.ask("Who developed FIFA 21?", session_id="second")

    assert second_search.calls == []
    assert report.source_type == "web_memory"


def test_evaluator_selected_memory_evidence_drives_the_report():
    class MixedStore:
        web_memory_count = 1

        def query_internal(self, query, n_results=4):
            from lib.models import RetrievedDocument

            return [
                RetrievedDocument(
                    document_id="dataset-first",
                    content="Title: Unrelated Game",
                    metadata={"name": "Unrelated Game", "source": "games/001.json"},
                    distance=0.05,
                    similarity=0.95,
                    collection_name="games",
                    source_type="dataset",
                    source="games/001.json",
                ),
                RetrievedDocument(
                    document_id="learned-fifa",
                    content="FIFA 21 was developed by EA Vancouver.",
                    metadata={
                        "source_title": "FIFA 21",
                        "source": "https://example.test/fifa",
                    },
                    distance=0.20,
                    similarity=0.80,
                    collection_name="web_memory",
                    source_type="web_memory",
                    source="https://example.test/fifa",
                ),
            ]

    class SnippetSelectingEvaluator:
        def evaluate(self, query, documents):
            return RetrievalEvaluation(
                useful=True,
                confidence=0.9,
                reason="The developer fact is present.",
                relevant_sources=["EA Vancouver"],
            )

    agent = UdaPlayAgent(
        store=MixedStore(),
        evaluator=SnippetSelectingEvaluator(),
        answer_composer=FakeComposer(),
        search_client=FakeSearchClient(),
        confidence_threshold=0.75,
    )

    report = agent.ask("Who developed FIFA 21?", session_id="mixed")

    assert report.answer == "FIFA 21 was developed by EA Vancouver."
    assert report.source_type == "web_memory"
    assert report.citations[0].location == "https://example.test/fifa"


def test_follow_up_is_resolved_with_only_its_session(
    tmp_path, solution_dir, embedding_function
):
    search = FakeSearchClient(
        [
            {
                "title": "FIFA 21",
                "url": "https://example.test/fifa-21",
                "content": (
                    "FIFA 21 was developed by EA Vancouver. "
                    "It was released for Windows and PlayStation 4."
                ),
                "score": 0.95,
            }
        ]
    )
    agent = _agent(tmp_path, solution_dir, embedding_function, search)
    agent.ask("Who developed FIFA 21?", session_id="fifa")

    follow_up = agent.ask("What platforms was it released on?", session_id="fifa")
    isolated = agent.ask("What platforms was it released on?", session_id="new")

    assert "FIFA 21" in follow_up.decision_summary
    assert "FIFA 21" not in isolated.decision_summary


def test_service_failure_returns_structured_low_confidence_report(
    tmp_path, solution_dir, embedding_function
):
    agent = _agent(
        tmp_path,
        solution_dir,
        embedding_function,
        FakeSearchClient(error=RuntimeError("service unavailable")),
        evaluator=FakeEvaluator(False, 0.1),
    )

    report = agent.ask("Who developed FIFA 21?", session_id="error")

    assert report.confidence == "low"
    assert report.source_type == "none"
    assert "service_error" in report.decision_summary
    assert report.citations == []


def test_retrieval_failure_falls_back_to_a_structured_report():
    class FailingRetrievalStore:
        web_memory_count = 0

        def query_internal(self, query, n_results=4):
            raise RuntimeError("vector store unavailable")

        def upsert_web_knowledge(self, records):
            return 0

    agent = UdaPlayAgent(
        store=FailingRetrievalStore(),
        evaluator=FakeEvaluator(False, 0.1),
        answer_composer=FakeComposer(),
        search_client=FakeSearchClient(),
        confidence_threshold=0.75,
    )

    report = agent.ask("Who developed FIFA 21?", session_id="retrieval-error")

    assert report.confidence == "low"
    assert report.source_type == "none"
    assert "retrieval_error" in report.decision_summary


def test_evaluator_failure_returns_a_structured_report(
    tmp_path, solution_dir, embedding_function
):
    class FailingEvaluator:
        def evaluate(self, query, documents):
            raise RuntimeError("evaluation unavailable")

    search = FakeSearchClient()
    agent = _agent(
        tmp_path,
        solution_dir,
        embedding_function,
        search,
        evaluator=FailingEvaluator(),
    )

    report = agent.ask("Who developed FIFA 21?", session_id="evaluation-error")

    assert search.calls == []
    assert report.confidence == "low"
    assert report.source_type == "none"
    assert "evaluation_error" in report.decision_summary


def test_composer_failure_returns_a_structured_report(
    tmp_path, solution_dir, embedding_function
):
    class FailingComposer:
        def compose(self, query, documents):
            raise RuntimeError("composition unavailable")

    store = VectorStoreManager(tmp_path / "chroma", embedding_function)
    store.upsert_games(load_game_records(solution_dir / "games"))
    agent = UdaPlayAgent(
        store=store,
        evaluator=RoutingEvaluator(),
        answer_composer=FailingComposer(),
        search_client=FakeSearchClient(),
        confidence_threshold=0.75,
    )

    report = agent.ask(
        "When were Pokémon Gold and Silver released?",
        session_id="composer-error",
    )

    assert report.confidence == "low"
    assert report.source_type == "dataset"
    assert "composition_error" in report.decision_summary


def test_persistence_failure_keeps_the_cited_web_answer(
    tmp_path, solution_dir, embedding_function
):
    class FailingPersistenceStore:
        def __init__(self, delegate):
            self.delegate = delegate

        @property
        def web_memory_count(self):
            return self.delegate.web_memory_count

        def query_internal(self, query, n_results=4):
            return self.delegate.query_internal(query, n_results)

        def upsert_web_knowledge(self, records):
            raise RuntimeError("persistence unavailable")

    delegate = VectorStoreManager(tmp_path / "chroma", embedding_function)
    delegate.upsert_games(load_game_records(solution_dir / "games"))
    agent = UdaPlayAgent(
        store=FailingPersistenceStore(delegate),
        evaluator=RoutingEvaluator(),
        answer_composer=FakeComposer(),
        search_client=FakeSearchClient(
            [
                {
                    "title": "FIFA 21",
                    "url": "https://example.test/fifa-21",
                    "content": "FIFA 21 was developed by EA Vancouver.",
                    "score": 0.95,
                }
            ]
        ),
        confidence_threshold=0.75,
    )

    report = agent.ask("Who developed FIFA 21?", session_id="persistence-error")

    assert report.source_type == "web"
    assert report.citations
    assert "persistence_error" in report.decision_summary
