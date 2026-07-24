import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field


class ConfigurationError(RuntimeError):
    """Raised when required runtime settings are missing."""


class Settings(BaseModel):
    openai_api_key: str = ""
    tavily_api_key: str = ""
    openai_base_url: str = "https://openai.vocareum.com/v1"
    chat_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    confidence_threshold: float = Field(default=0.75, ge=0.0, le=1.0)


def load_settings(env_file: Path, require_api_keys: bool = True) -> Settings:
    load_dotenv(env_file, override=False)
    values = {
        "openai_api_key": os.getenv("OPENAI_API_KEY", ""),
        "tavily_api_key": os.getenv("TAVILY_API_KEY", ""),
        "openai_base_url": os.getenv(
            "OPENAI_BASE_URL", "https://openai.vocareum.com/v1"
        ),
        "chat_model": os.getenv("UDAPLAY_CHAT_MODEL", "gpt-4o-mini"),
        "embedding_model": os.getenv(
            "UDAPLAY_EMBEDDING_MODEL", "text-embedding-3-small"
        ),
        "confidence_threshold": os.getenv(
            "UDAPLAY_CONFIDENCE_THRESHOLD", "0.75"
        ),
    }
    if require_api_keys:
        missing = [
            name
            for name, value in (
                ("OPENAI_API_KEY", values["openai_api_key"]),
                ("TAVILY_API_KEY", values["tavily_api_key"]),
            )
            if not value
        ]
        if missing:
            raise ConfigurationError(
                "Missing required environment variables: " + ", ".join(missing)
            )
    return Settings.model_validate(values)

