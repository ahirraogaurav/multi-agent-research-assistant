"""Pydantic models: the data contracts between agents, API and UI."""
from pydantic import BaseModel, Field, field_validator


class Source(BaseModel):
    id: int = 0
    title: str
    url: str
    snippet: str = ""
    content: str = ""  # full page text, filled by the reader


class Critique(BaseModel):
    """Structured output of the critic."""
    score: int = Field(description="Overall quality from 1 to 10")
    strengths: list[str] = Field(description="What the report does well")
    weaknesses: list[str] = Field(description="Concrete problems, including unsupported claims")
    suggestions: list[str] = Field(description="Specific edits that would raise the score")

    @field_validator("score")
    @classmethod
    def clamp_score(cls, value: int) -> int:
        return max(1, min(10, value))


class ResearchRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=300)

    @field_validator("topic")
    @classmethod
    def strip_topic(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 3:
            raise ValueError("Topic must be at least 3 characters")
        return value


class ResearchResponse(BaseModel):
    topic: str
    report: str
    critique: Critique
    sources: list[Source]
    revisions: int
    trace: list[str]
    tokens_used: int
    seconds: float
