"""Small evaluation harness. Run: python -m eval.evaluate   (uses real API quota)

Change a prompt or model, run again, and compare the numbers instead of guessing.
"""
import re
import sys
import time

from app.pipeline import run_research

TOPICS = [
    "Retrieval augmented generation evaluation methods",
    "Small language models for on-device AI",
    "Prompt injection defenses for AI agents",
]


def measure(topic: str) -> dict:
    result = run_research(topic)
    body = result.report.split("## Sources")[0]
    cited = set(re.findall(r"\[(\d+)\]", body))
    return {
        "topic": topic[:40],
        "score": result.critique.score,
        "source_coverage": round(len(cited) / max(1, len(result.sources)), 2),
        "words": len(body.split()),
        "tokens": result.tokens_used,
        "seconds": result.seconds,
    }


if __name__ == "__main__":
    topics = sys.argv[1:] or TOPICS
    for index, topic in enumerate(topics):
        if index:
            time.sleep(60)  # stay under the free tier's per-minute limits
        print(measure(topic), flush=True)
