"""LLM factory. Swap the provider here and nothing else in the project changes."""
from langchain_groq import ChatGroq

from .config import get_settings


def get_llm(model: str, max_tokens: int = 1024) -> ChatGroq:
    return ChatGroq(
        model=model,
        api_key=get_settings().groq_api_key,
        temperature=0.2,
        max_tokens=max_tokens,
        reasoning_effort="low",  # gpt-oss reasoning tokens count against the free limit
        max_retries=5,           # backs off and retries on HTTP 429 (rate limit)
        timeout=60,
    )
