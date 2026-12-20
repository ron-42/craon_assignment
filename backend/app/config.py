from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    openai_api_key: str = ""
    agent_model: str = "gpt-6-luna"
    agent_effort: str = "low"
    vision_model: str = "gpt-6-luna"
    transcribe_model: str = "gpt-transcribe"
    embed_model: str = "text-embedding-3-small"
    embed_dims: int = 1536

    mongo_url: str = "mongodb://localhost:27017/?directConnection=true"
    mongo_db: str = "media_assistant"
    redis_url: str = "redis://localhost:6379/0"
    data_dir: Path = Path("../data")
    allowed_origins: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]

    max_file_bytes: int = 2 * 1024**3
    # A look at a longer stretch of video than this needs the user's approval.
    approval_scan_seconds: int = 180
    max_agent_steps: int = 7
    turn_timeout_seconds: int = 240

    @property
    def media_dir(self) -> Path:
        return self.data_dir / "media"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"


@lru_cache
def settings() -> Settings:
    return Settings()
