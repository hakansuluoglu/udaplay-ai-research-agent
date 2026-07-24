from pathlib import Path
from textwrap import dedent

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]


def markdown(text: str):
    return nbf.v4.new_markdown_cell(dedent(text).strip())


def code(text: str):
    return nbf.v4.new_code_cell(dedent(text).strip())


def notebook(cells):
    return nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.12"},
        },
    )


notebook_1_cells = [
    markdown(
        """
        # UdaPlay Part 1 — Persistent RAG Pipeline

        This notebook validates the supplied game dataset, creates a persistent
        Chroma collection with OpenAI embeddings, performs idempotent ingestion,
        and demonstrates semantic search with local citations.
        """
    ),
    markdown(
        """
        ## 1. Configuration

        Create `config.env` from `config.env.example` and add the two API keys.
        Values are read at runtime and credentials are never printed.
        """
    ),
    code(
        """
        import importlib.util
        import sys
        from pathlib import Path

        # Compatibility shim used only when the Udacity workspace supplies pysqlite3.
        if importlib.util.find_spec("pysqlite3") is not None:
            import pysqlite3
            sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")

        from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

        from lib.config import load_settings
        from lib.game_loader import game_record_to_document, load_game_records
        from lib.vector_store import VectorStoreManager

        PROJECT_DIR = Path.cwd()
        settings = load_settings(PROJECT_DIR / "config.env")
        print("Configuration loaded; secret values are intentionally hidden.")
        """
    ),
    markdown("## 2. Load and validate all source records"),
    code(
        """
        records = load_game_records(PROJECT_DIR / "games")
        assert len(records) == 15
        print(f"Validated {len(records)} game records.")
        print(game_record_to_document(records[0]))
        """
    ),
    markdown("## 3. Create persistent Chroma storage and ingest idempotently"),
    code(
        """
        embedding_function = OpenAIEmbeddingFunction(
            api_key_env_var="OPENAI_API_KEY",
            api_base=settings.openai_base_url,
            model_name=settings.embedding_model,
        )
        store = VectorStoreManager(
            PROJECT_DIR / "data" / "chroma",
            embedding_function,
        )
        ingested = store.upsert_games(records)
        print(
            f"Upserted {ingested} records; "
            f"persistent collection count: {store.game_count}"
        )
        assert store.game_count == 15
        """
    ),
    markdown("## 4. Demonstrate semantic search"),
    code(
        """
        def show_search(query: str, n_results: int = 3) -> None:
            print(f"\\nQUERY: {query}")
            for rank, result in enumerate(store.query_internal(query, n_results), 1):
                print(f"\\nResult {rank}")
                print(result.content)
                print("metadata:", result.metadata)
                print("distance:", round(result.distance, 4))
                print("similarity:", round(result.similarity, 4))
                print("citation:", result.source)


        show_search("second-generation monster-catching role-playing game")
        show_search("first three-dimensional Mario platform adventure")
        """
    ),
    markdown(
        """
        ## Result

        The `games` collection is persisted under `data/chroma/`. Re-running this
        notebook updates the same 15 stable IDs instead of creating duplicates.
        """
    ),
]


notebook_2_cells = [
    markdown(
        """
        # UdaPlay Part 2 — Stateful Game Research Agent

        UdaPlay always retrieves internal evidence, evaluates it, and calls
        Tavily only when the evidence is insufficient. Validated web facts are
        stored in persistent long-term memory.
        """
    ),
    markdown("## 1. Load configuration and persistent services"),
    code(
        """
        import importlib.util
        import sys
        from pathlib import Path

        # Compatibility shim used only when the Udacity workspace supplies pysqlite3.
        if importlib.util.find_spec("pysqlite3") is not None:
            import pysqlite3
            sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")

        from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
        from openai import OpenAI

        from lib.config import load_settings
        from lib.game_loader import load_game_records
        from lib.llm import (
            OpenAIAnswerComposer,
            OpenAIRetrievalEvaluator,
            TavilySearchClient,
        )
        from lib.reporting import render_report
        from lib.tools import evaluate_retrieval, game_web_search, retrieve_game
        from lib.vector_store import VectorStoreManager
        from lib.workflow import UdaPlayAgent

        PROJECT_DIR = Path.cwd()
        settings = load_settings(PROJECT_DIR / "config.env")
        openai_client = OpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
        )
        embedding_function = OpenAIEmbeddingFunction(
            api_key_env_var="OPENAI_API_KEY",
            api_base=settings.openai_base_url,
            model_name=settings.embedding_model,
        )
        store = VectorStoreManager(
            PROJECT_DIR / "data" / "chroma",
            embedding_function,
        )
        store.upsert_games(load_game_records(PROJECT_DIR / "games"))
        print(f"Persistent games: {store.game_count}")
        print(f"Persistent learned web facts: {store.web_memory_count}")
        """
    ),
    markdown(
        """
        ## 2. Required tools and explicit workflow

        - `retrieve_game`: searches both `games` and `web_memory`.
        - `evaluate_retrieval`: accepts only useful, confident evidence.
        - `game_web_search`: runs only on the rejected route.

        The explicit state machine records public operations in `tool_trace`.
        """
    ),
    code(
        """
        def make_agent() -> UdaPlayAgent:
            return UdaPlayAgent(
                store=VectorStoreManager(
                    PROJECT_DIR / "data" / "chroma",
                    embedding_function,
                ),
                evaluator=OpenAIRetrievalEvaluator(
                    openai_client,
                    settings.chat_model,
                ),
                answer_composer=OpenAIAnswerComposer(
                    openai_client,
                    settings.chat_model,
                ),
                search_client=TavilySearchClient(settings.tavily_api_key),
                confidence_threshold=settings.confidence_threshold,
            )


        def run_example(
            agent: UdaPlayAgent,
            question: str,
            session_id: str,
        ):
            report = agent.ask(question, session_id=session_id)
            print(render_report(report))
            print("\\nStructured JSON:")
            print(report.model_dump_json(indent=2))
            return report


        agent = make_agent()
        """
    ),
    markdown("## 3. Direct dataset answer"),
    code(
        """
        pokemon_report = run_example(
            agent,
            "When were Pokémon Gold and Silver released?",
            session_id="pokemon",
        )
        """
    ),
    markdown("## 4. Semantic dataset answer"),
    code(
        """
        mario_report = run_example(
            agent,
            "Which game in the dataset was the first 3D Mario platformer?",
            session_id="mario",
        )
        """
    ),
    markdown("## 5. Tavily fallback and long-term memory write"),
    code(
        """
        fifa_report = run_example(
            agent,
            "Who developed FIFA 21?",
            session_id="fifa",
        )
        print("Persistent web-memory records:", agent.store.web_memory_count)
        """
    ),
    markdown("## 6. Fresh-agent long-term memory reuse"),
    code(
        """
        fresh_agent = make_agent()
        fifa_memory_report = run_example(
            fresh_agent,
            "Who developed FIFA 21?",
            session_id="fifa-memory",
        )
        assert "game_web_search" not in fifa_memory_report.tool_trace
        """
    ),
    markdown("## 7. Session follow-up"),
    code(
        """
        follow_up_report = run_example(
            agent,
            "What platforms was it released on?",
            session_id="fifa",
        )
        """
    ),
    markdown(
        """
        ## Result

        The examples demonstrate internal-first retrieval, explicit evaluation,
        conditional web fallback, persistent learned memory, session context,
        citations, confidence labels, operational traces, and structured output.
        """
    ),
]


def build() -> None:
    nbf.write(
        notebook(notebook_1_cells),
        ROOT / "Udaplay_01_solution_project.ipynb",
    )
    nbf.write(
        notebook(notebook_2_cells),
        ROOT / "Udaplay_02_solution_project.ipynb",
    )


if __name__ == "__main__":
    build()

