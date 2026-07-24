import json

import pytest

from lib.config import ConfigurationError, load_settings
from lib.game_loader import GameDataError, game_record_to_document, load_game_records


def test_load_settings_reports_missing_names_without_values(tmp_path, monkeypatch):
    for name in ("OPENAI_API_KEY", "TAVILY_API_KEY", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    env_file = tmp_path / "config.env"
    env_file.write_text('OPENAI_BASE_URL="https://example.test/v1"\n')

    with pytest.raises(ConfigurationError) as error:
        load_settings(env_file)

    message = str(error.value)
    assert "OPENAI_API_KEY" in message
    assert "TAVILY_API_KEY" in message
    assert "https://example.test/v1" not in message


def test_load_settings_supports_offline_tests(tmp_path, monkeypatch):
    for name in (
        "OPENAI_API_KEY",
        "TAVILY_API_KEY",
        "OPENAI_BASE_URL",
        "UDAPLAY_CHAT_MODEL",
        "UDAPLAY_EMBEDDING_MODEL",
        "UDAPLAY_CONFIDENCE_THRESHOLD",
    ):
        monkeypatch.delenv(name, raising=False)

    settings = load_settings(tmp_path / "missing.env", require_api_keys=False)

    assert settings.confidence_threshold == 0.75
    assert settings.chat_model == "gpt-4o-mini"


def test_all_supplied_games_load(solution_dir):
    records = load_game_records(solution_dir / "games")

    assert len(records) == 15
    assert {record.source_path for record in records} == {
        f"games/{index:03}.json" for index in range(1, 16)
    }
    pokemon = next(record for record in records if record.name == "Pokémon Gold and Silver")
    assert pokemon.year_of_release == 1999
    assert "Publisher: Nintendo" in game_record_to_document(pokemon)


def test_invalid_game_file_names_the_source(tmp_path):
    games_dir = tmp_path / "games"
    games_dir.mkdir()
    (games_dir / "broken.json").write_text(json.dumps({"Name": "Incomplete"}))

    with pytest.raises(GameDataError, match=r"broken\.json"):
        load_game_records(games_dir)

