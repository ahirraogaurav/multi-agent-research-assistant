"""Offline tests: LLMs and the web are faked, so no API keys or quota are needed."""
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app import agents, pipeline, tools
from app.config import get_settings
from app.main import app
from app.schemas import Critique, Source


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "use_embeddings", False)
    monkeypatch.setattr(s, "groq_api_key", "test")
    monkeypatch.setattr(s, "tavily_api_key", "test")
    return s


def fake_sources():
    return [Source(id=1, title="One", url="https://example.com/1", snippet="agents evaluation"),
            Source(id=2, title="Two", url="https://example.com/2", snippet="agents testing")]


def fake_pipeline(monkeypatch, scores):
    remaining = iter(scores)
    monkeypatch.setattr(pipeline, "run_search_agent", lambda t: (fake_sources(), False))
    monkeypatch.setattr(pipeline, "run_reader_agent", lambda t, s: (s, False))
    drafts = iter(["first draft [1] [9]", "second draft [2]"])
    monkeypatch.setattr(pipeline, "writer_chain", lambda: RunnableLambda(lambda _: next(drafts)))
    monkeypatch.setattr(pipeline, "critic_chain", lambda: RunnableLambda(lambda _: Critique(
        score=next(remaining), strengths=[], weaknesses=["thin"], suggestions=[])))


def test_good_draft_is_not_revised(monkeypatch):
    fake_pipeline(monkeypatch, [8])
    result = pipeline.run_research("agent evaluation")
    assert result.revisions == 0
    assert "[9]" not in result.report and "https://example.com/1" in result.report


def test_low_score_triggers_one_revision(monkeypatch):
    fake_pipeline(monkeypatch, [4, 5])
    result = pipeline.run_research("agent evaluation")
    assert result.revisions == 1 and result.report.startswith("second draft")


def test_worse_revision_is_discarded(monkeypatch):
    fake_pipeline(monkeypatch, [6, 3])
    result = pipeline.run_research("agent evaluation")
    assert result.critique.score == 6 and result.report.startswith("first draft")


class FakeToolModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def test_search_agent_calls_its_tool_once(monkeypatch):
    call = AIMessage(content="", tool_calls=[
        {"name": "web_search_tool", "args": {"query": "q"}, "id": "1"}])
    monkeypatch.setattr(agents, "get_llm", lambda *a: FakeToolModel(messages=iter([call])))
    monkeypatch.setattr(tools, "search_web", lambda q: fake_sources())
    sources, fallback = agents.run_search_agent("topic")
    assert len(sources) == 2 and not fallback


def test_search_agent_falls_back_without_tool_call(monkeypatch):
    reply = AIMessage(content="no tool")
    monkeypatch.setattr(agents, "get_llm", lambda *a: FakeToolModel(messages=iter([reply])))
    monkeypatch.setattr(agents, "search_web", lambda q: fake_sources())
    sources, fallback = agents.run_search_agent("topic")
    assert len(sources) == 2 and fallback


@pytest.mark.parametrize("url", ["http://127.0.0.1/x", "http://169.254.169.254/", "file:///etc/passwd"])
def test_scraper_blocks_internal_addresses(url):
    assert not tools.is_safe_url(url)


def test_html_is_cleaned():
    html = "<body><nav>menu</nav><script>x()</script><article><p>Real text</p></article></body>"
    assert tools.extract_text(html) == "Real text"


def test_api_validates_topic():
    assert TestClient(app).post("/research", json={"topic": "  "}).status_code == 422


def test_api_reports_missing_keys(monkeypatch, settings):
    monkeypatch.setattr(settings, "groq_api_key", "")
    assert TestClient(app).post("/research", json={"topic": "agents"}).status_code == 503


def test_stream_endpoint(monkeypatch):
    fake_pipeline(monkeypatch, [9])
    lines = TestClient(app).post("/research/stream", json={"topic": "agents"}).text.splitlines()
    assert '"type": "result"' in lines[-1] and len(lines) > 5


def test_vector_search_path(monkeypatch, settings):
    from langchain_core.embeddings import DeterministicFakeEmbedding
    from app import rag
    monkeypatch.setattr(settings, "use_embeddings", True)
    monkeypatch.setattr(rag, "get_embeddings", lambda: DeterministicFakeEmbedding(size=32))
    context, method = rag.build_context("agents", fake_sources())
    assert method == "embeddings" and "[1]" in context and "[2]" in context
