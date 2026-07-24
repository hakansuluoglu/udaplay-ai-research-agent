import json
from pathlib import Path

from pydantic import ValidationError

from .models import GameRecord


class GameDataError(ValueError):
    """Raised when a game JSON file cannot be validated."""


def load_game_records(games_dir: Path) -> list[GameRecord]:
    records: list[GameRecord] = []
    for path in sorted(games_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            records.append(
                GameRecord.model_validate(
                    {**payload, "source_path": f"games/{path.name}"}
                )
            )
        except (json.JSONDecodeError, ValidationError, TypeError) as error:
            raise GameDataError(f"Invalid game data in {path.name}: {error}") from error
    if not records:
        raise GameDataError(f"No JSON game records found in {games_dir}")
    return records


def game_record_to_document(record: GameRecord) -> str:
    return "\n".join(
        (
            f"Title: {record.name}",
            f"Platform: {record.platform}",
            f"Genre: {record.genre}",
            f"Publisher: {record.publisher}",
            f"Release year: {record.year_of_release}",
            f"Description: {record.description}",
        )
    )

