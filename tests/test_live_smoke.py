import os
from pathlib import Path

import pytest
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from openai import OpenAI

from lib.config import load_settings
from lib.game_loader import load_game_records
from lib.llm import OpenAIAnswerComposer, OpenAIRetrievalEvaluator, TavilySearchClient
from lib.vector_store import VectorStoreManager
from lib.workflow import UdaPlayAgent


pytestmark = pytest.mark.skipif(
    os.getenv("UDAPLAY_RUN_LIVE") != "1",
    reason="Set UDAPLAY_RUN_LIVE=1 to spend API requests.",
)


def test_live_internal_and_web_routes(tmp_path):
    project_dir = Path(__file__).resolve().parents[1]
    settings = load_settings(project_dir / "config.env")
    client = OpenAI(
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
    )
    embeddings = OpenAIEmbeddingFunction(
        api_key_env_var="OPENAI_API_KEY",
        api_base=settings.openai_base_url,
        model_name=settings.embedding_model,
    )
    store = VectorStoreManager(tmp_path / "chroma", embeddings)
    store.upsert_games(load_game_records(project_dir / "games"))
    agent = UdaPlayAgent(
        store=store,
        evaluator=OpenAIRetrievalEvaluator(client, settings.chat_model),
        answer_composer=OpenAIAnswerComposer(client, settings.chat_model),
        search_client=TavilySearchClient(settings.tavily_api_key),
        confidence_threshold=settings.confidence_threshold,
    )

    internal = agent.ask("When were Pokémon Gold and Silver released?", "internal")
    web = agent.ask("Who developed FIFA 21?", "web")

    assert internal.citations
    assert "game_web_search" not in internal.tool_trace
    assert web.citations
    assert "game_web_search" in web.tool_trace

