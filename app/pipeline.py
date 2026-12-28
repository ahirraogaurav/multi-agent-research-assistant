"""Orchestration with LangGraph.

search -> read -> retrieve -> write -> critique -> (revise once if score is low) -> finalize
The shared ResearchState is the "memory" every node reads from and writes to.
"""
import operator
import re
import time
from collections.abc import Iterator
from functools import lru_cache
from typing import Annotated, TypedDict

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langgraph.graph import END, START, StateGraph

from .agents import run_reader_agent, run_search_agent
from .chains import critic_chain, writer_chain
from .config import get_settings
from .rag import build_context
from .schemas import Critique, ResearchResponse, Source


class ResearchState(TypedDict, total=False):
    topic: str
    sources: list[Source]
    context: str
    draft: str
    critique: Critique
    best_draft: str
    best_critique: Critique
    revisions: int
    report: str
    trace: Annotated[list[str], operator.add]  # each node appends to it


def search_node(state: ResearchState):
    sources, fallback = run_search_agent(state["topic"])
    if not sources:
        raise RuntimeError("No search results found. Try a different topic.")
    note = " (fallback)" if fallback else ""
    return {"sources": sources, "trace": [f"Search agent found {len(sources)} sources{note}"]}


def read_node(state: ResearchState):
    sources, fallback = run_reader_agent(state["topic"], state["sources"])
    read = sum(bool(s.content) for s in sources)
    note = " (fallback)" if fallback else ""
    return {"sources": sources, "trace": [f"Reader agent scraped {read} pages{note}"]}


def retrieve_node(state: ResearchState):
    context, method = build_context(state["topic"], state["sources"])
    return {"context": context,
            "trace": [f"Retrieved {len(context):,} characters of evidence using {method}"]}


def write_node(state: ResearchState):
    notes, revisions = "", state.get("revisions", 0)
    if critique := state.get("critique"):
        revisions += 1
        problems = "\n".join(f"- {p}" for p in critique.weaknesses + critique.suggestions)
        notes = f"Previous draft:\n{state['draft']}\n\nRewrite it and fix:\n{problems}"
    draft = writer_chain().invoke(
        {"topic": state["topic"], "context": state["context"], "revision_notes": notes})
    if not draft.strip():
        raise RuntimeError("The writer returned an empty report. Please try again.")
    label = "revised the report" if revisions else "wrote a draft"
    return {"draft": draft, "revisions": revisions, "trace": [f"Writer {label}"]}


def critique_node(state: ResearchState):
    critique = critic_chain().invoke(
        {"topic": state["topic"], "context": state["context"], "report": state["draft"]})
    update = {"critique": critique, "trace": [f"Critic scored it {critique.score}/10"]}
    best = state.get("best_critique")
    if best is None or critique.score >= best.score:  # a revision can be worse; keep the best
        update |= {"best_draft": state["draft"], "best_critique": critique}
    return update


def should_revise(state: ResearchState) -> str:
    settings = get_settings()
    low = state["critique"].score < settings.quality_threshold
    return "write" if low and state["revisions"] < settings.max_revisions else "finalize"


def check_citations(report: str, sources: list[Source]) -> tuple[str, int]:
    """Guardrail in plain code: drop citations that point to no real source, then
    append the source list ourselves so the LLM can never invent a URL."""
    valid = {s.id for s in sources}
    removed = 0

    def fix(match: re.Match) -> str:
        nonlocal removed
        numbers = [int(n) for n in match.group(1).split(",")]
        good = [n for n in numbers if n in valid]
        removed += len(numbers) - len(good)
        return "".join(f"[{n}]" for n in good)

    report = re.sub(r"[\[【](\d+(?:\s*,\s*\d+)*)(?:†[^\]】]*)?[\]】]", fix, report)
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", report)}
    lines = [f"- [{s.id}] [{s.title.replace('[', '(').replace(']', ')')}](<{s.url}>)"
             for s in sources if s.id in cited]
    if lines:
        report = f"{report.rstrip()}\n\n## Sources\n" + "\n".join(lines)
    return report, removed


def finalize_node(state: ResearchState):
    report, removed = check_citations(state["best_draft"], state["sources"])
    return {"report": report, "trace": [f"Citation check removed {removed} invalid citations"]}


@lru_cache
def build_graph():
    graph = StateGraph(ResearchState)
    for name, node in [("search", search_node), ("read", read_node), ("retrieve", retrieve_node),
                       ("write", write_node), ("critique", critique_node),
                       ("finalize", finalize_node)]:
        graph.add_node(name, node)
    graph.add_edge(START, "search")
    graph.add_edge("search", "read")
    graph.add_edge("read", "retrieve")
    graph.add_edge("retrieve", "write")
    graph.add_edge("write", "critique")
    graph.add_conditional_edges("critique", should_revise, ["write", "finalize"])
    graph.add_edge("finalize", END)
    return graph.compile()


def stream_research(topic: str) -> Iterator[dict]:
    """Yield a progress event after each step, then the final result."""
    usage, start, state = UsageMetadataCallbackHandler(), time.perf_counter(), {"trace": []}
    for chunk in build_graph().stream({"topic": topic, "trace": []},
                                      config={"callbacks": [usage]}, stream_mode="updates"):
        for node, update in chunk.items():
            trace = state["trace"] + update.get("trace", [])
            state.update(update, trace=trace)
            for message in update.get("trace", []):
                yield {"type": "progress", "node": node, "message": message}

    result = ResearchResponse(
        topic=topic,
        report=state["report"],
        critique=state["best_critique"],
        sources=[s.model_copy(update={"content": ""}) for s in state["sources"]],
        revisions=state["revisions"],
        trace=state["trace"],
        tokens_used=sum(u.get("total_tokens", 0) for u in usage.usage_metadata.values()),
        seconds=round(time.perf_counter() - start, 1),
    )
    yield {"type": "result", "data": result.model_dump()}


def run_research(topic: str) -> ResearchResponse:
    for event in stream_research(topic):
        if event["type"] == "result":
            return ResearchResponse(**event["data"])
    raise RuntimeError("Pipeline finished without a result")
