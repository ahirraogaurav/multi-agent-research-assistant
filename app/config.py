"""All settings in one place, loaded from environment variables or .env."""
from functools import lru_cache

from dotenv import load_dotenv

from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    groq_api_key: str = ""
    tavily_api_key: str = ""

    # Groq limits are per model, so splitting work across two models spreads the load.
    fast_model: str = "openai/gpt-oss-20b"     # agents (tool calling) and critic
    smart_model: str = "openai/gpt-oss-120b"   # writer

    max_search_results: int = 5
    max_urls_to_read: int = 3
    max_page_chars: int = 15_000     # per scraped page, before retrieval
    max_context_chars: int = 9_000   # evidence sent to the writer (about 2.3k tokens)
    quality_threshold: int = 7       # critic score (1-10) needed to skip revision
    max_revisions: int = 1
    use_embeddings: bool = True
    embedding_model: str = "BAAI/bge-small-en-v1.5"


@lru_cache
def get_settings() -> Settings:
    return Settings()
