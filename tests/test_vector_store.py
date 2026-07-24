from datetime import datetime, timezone
import warnings

from lib.game_loader import load_game_records
from lib.models import WebKnowledgeRecord
from lib.vector_store import VectorStoreManager


def test_embedding_fixture_uses_current_chroma_protocol(tmp_path, embedding_function):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        VectorStoreManager(tmp_path / "chroma", embedding_function)

    assert not [
        warning
        for warning in caught
        if issubclass(warning.category, DeprecationWarning)
        and "legacy embedding function" in str(warning.message)
    ]


def test_game_ingestion_is_idempotent(tmp_path, solution_dir, embedding_function):
    records = load_game_records(solution_dir / "games")
    store = VectorStoreManager(tmp_path / "chroma", embedding_function)

    assert store.upsert_games(records) == 15
    assert store.upsert_games(records) == 15
    assert store.game_count == 15


def test_collections_survive_reopen(tmp_path, solution_dir, embedding_function):
    path = tmp_path / "chroma"
    first = VectorStoreManager(path, embedding_function)
    first.upsert_games(load_game_records(solution_dir / "games"))
    first.upsert_web_knowledge(
        [
            WebKnowledgeRecord(
                fact_text="FIFA 21 was developed by EA Vancouver and EA Romania.",
                original_question="Who developed FIFA 21?",
                source_title="FIFA 21",
                source_url="https://example.test/fifa-21",
                accessed_at=datetime.now(timezone.utc),
            )
        ]
    )

    reopened = VectorStoreManager(path, embedding_function)

    assert reopened.game_count == 15
    assert reopened.web_memory_count == 1
    results = reopened.query_internal("Who developed FIFA 21?", n_results=3)
    learned = next(result for result in results if result.source_type == "web_memory")
    assert learned.source == "https://example.test/fifa-21"


def test_local_results_preserve_dataset_citations(
    tmp_path, solution_dir, embedding_function
):
    store = VectorStoreManager(tmp_path / "chroma", embedding_function)
    store.upsert_games(load_game_records(solution_dir / "games"))

    results = store.query_internal("Pokémon Gold and Silver", n_results=15)

    pokemon = next(result for result in results if "Pokémon Gold and Silver" in result.content)
    assert pokemon.collection_name == "games"
    assert pokemon.source_type == "dataset"
    assert pokemon.source == "games/006.json"
    assert 0.0 <= pokemon.similarity <= 1.0
