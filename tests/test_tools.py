from datetime import datetime, timezone

from conftest import FakeEvaluator, FakeSearchClient
from lib.game_loader import load_game_records
from lib.models import RetrievalEvaluation, RetrievedDocument
from lib.tools import (
    evaluate_retrieval,
    game_web_search,
    persist_web_results,
    retrieve_game,
    validate_web_results,
)
from lib.vector_store import VectorStoreManager


def _document(source: str = "games/006.json") -> RetrievedDocument:
    return RetrievedDocument(
        document_id="006",
        content="Title: Pokémon Gold and Silver\nRelease year: 1999",
        metadata={"source": source},
        distance=0.1,
        similarity=0.9,
        collection_name="games",
        source_type="dataset",
        source=source,
    )


def test_evaluation_normalizes_one_missing_fact_to_a_list():
    evaluation = RetrievalEvaluation.model_validate(
        {
            "useful": False,
            "confidence": 0.2,
            "reason": "The requested fact is absent.",
            "missing_information": "developer",
            "relevant_sources": "games/006.json",
        }
    )

    assert evaluation.missing_information == ["developer"]
    assert evaluation.relevant_sources == ["games/006.json"]


def test_retrieve_game_searches_internal_store(
    tmp_path, solution_dir, embedding_function
):
    store = VectorStoreManager(tmp_path / "chroma", embedding_function)
    store.upsert_games(load_game_records(solution_dir / "games"))

    results = retrieve_game("When was Pokémon Gold released?", store, n_results=5)

    assert len(results) == 5
    assert all(result.source for result in results)


def test_evaluate_retrieval_requires_threshold_and_nonempty_sources():
    accepted = evaluate_retrieval(
        "release year", [_document()], FakeEvaluator(True, 0.80), threshold=0.75
    )
    rejected = evaluate_retrieval(
        "release year", [_document()], FakeEvaluator(True, 0.70), threshold=0.75
    )
    empty = evaluate_retrieval(
        "release year", [], FakeEvaluator(True, 1.0), threshold=0.75
    )

    assert accepted.useful is True
    assert rejected.useful is False
    assert empty.useful is False


def test_game_web_search_normalizes_tavily_results():
    client = FakeSearchClient(
        [
            {
                "title": "FIFA 21",
                "url": "https://example.test/fifa",
                "content": "FIFA 21 was developed by EA Vancouver and EA Romania.",
                "score": 0.92,
            }
        ]
    )

    results = game_web_search("Who developed FIFA 21?", client, max_results=3)

    assert len(results) == 1
    assert str(results[0].url) == "https://example.test/fifa"
    assert client.calls == [("Who developed FIFA 21?", 3)]


def test_only_validated_web_results_are_persisted(tmp_path, embedding_function):
    store = VectorStoreManager(tmp_path / "chroma", embedding_function)
    client = FakeSearchClient(
        [
            {
                "title": "FIFA 21",
                "url": "https://example.test/fifa",
                "content": "FIFA 21 was developed by EA Vancouver and EA Romania.",
                "score": 0.92,
            }
        ]
    )
    results = game_web_search("Who developed FIFA 21?", client)
    accepted, evaluation = validate_web_results(
        "Who developed FIFA 21?", results, FakeEvaluator(True, 0.91), 0.75
    )

    count = persist_web_results(
        "Who developed FIFA 21?",
        accepted,
        store,
        accessed_at=datetime.now(timezone.utc),
    )

    assert evaluation.useful is True
    assert count == 1
    assert store.web_memory_count == 1


def test_rejected_web_results_are_not_persisted(tmp_path, embedding_function):
    store = VectorStoreManager(tmp_path / "chroma", embedding_function)
    results = game_web_search(
        "Who developed FIFA 21?",
        FakeSearchClient(
            [
                {
                    "title": "Unrelated",
                    "url": "https://example.test/unrelated",
                    "content": "A different game.",
                    "score": 0.4,
                }
            ]
        ),
    )
    accepted, evaluation = validate_web_results(
        "Who developed FIFA 21?", results, FakeEvaluator(False, 0.2), 0.75
    )

    count = persist_web_results(
        "Who developed FIFA 21?",
        accepted,
        store,
        accessed_at=datetime.now(timezone.utc),
    )

    assert evaluation.useful is False
    assert count == 0
    assert store.web_memory_count == 0


def test_web_results_are_evaluated_and_accepted_individually():
    class KeywordEvaluator:
        def evaluate(self, query, documents):
            useful = "EA Vancouver" in documents[0].content
            return RetrievalEvaluation(
                useful=useful,
                confidence=0.95 if useful else 0.1,
                reason="Relevant developer fact." if useful else "Unrelated page.",
                relevant_sources=[documents[0].source] if useful else [],
            )

    results = game_web_search(
        "Who developed FIFA 21?",
        FakeSearchClient(
            [
                {
                    "title": "FIFA 21",
                    "url": "https://example.test/fifa",
                    "content": "FIFA 21 was developed by EA Vancouver.",
                    "score": 0.95,
                },
                {
                    "title": "Unrelated",
                    "url": "https://example.test/unrelated",
                    "content": "This page is about a different game.",
                    "score": 0.80,
                },
            ]
        ),
    )

    accepted, evaluation = validate_web_results(
        "Who developed FIFA 21?", results, KeywordEvaluator(), 0.75
    )

    assert evaluation.useful is True
    assert [document.source for document in accepted] == [
        "https://example.test/fifa"
    ]
