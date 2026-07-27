from pydantic_settings import BaseSettings
from functools import lru_cache
from typing import Optional


class Settings(BaseSettings):
    # API Keys
    openrouter_api_key: str
    tavily_api_key: str
    gemini_api_key: Optional[str] = None  # not needed, Gemini routes via OpenRouter

    # OpenRouter base
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    # Models
    kimi_model: str = "moonshotai/kimi-k2.6"
    gemini_model: str = "google/gemini-flash-latest"

    # Agent settings
    max_revision_attempts: int = 2
    max_search_results: int = 5

    # File upload
    upload_dir: str = "uploads"
    max_file_size_mb: int = 10

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    return Settings()
