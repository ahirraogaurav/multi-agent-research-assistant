# Interview guide

## 30-second pitch
"I built a multi-agent research assistant. A search agent finds live sources with Tavily, a
reader agent picks and scrapes the best ones, retrieval keeps only the relevant chunks, a
writer produces a cited report and a critic scores it, triggering one revision if needed.
LangGraph orchestrates it, FastAPI serves it and Streamlit is the UI."

## Read the code in this order
schemas.py, tools.py, agents.py, rag.py, chains.py, pipeline.py, main.py

## Likely questions

**Agent vs chain?** An agent lets the LLM decide a tool call (search query, which URLs).
A chain is a fixed prompt, model, parser. Only the first two steps need decisions.

**Why LangGraph?** The workflow has a conditional loop (critic back to writer) and shared
state. A graph makes both explicit and testable.

**Why not AgentExecutor?** It is LangChain's legacy API. `create_agent` replaces it.

**What is the shared memory?** `ResearchState`, a typed dictionary for one run. It is not
long-term memory.

**Where is RAG?** `rag.py`: split into 900-character chunks with overlap, embed with
bge-small, rank by similarity, take the best chunk per source first, stop at a size budget.

**Why an in-memory store, not Pinecone or Chroma?** Each run has a few dozen chunks and
throws them away. I would add a persistent store to reuse documents across runs.

**How do you reduce hallucination?** Evidence-only prompt, a critic that checks claims, code
that removes citations to non-existent sources, and URLs added by code. Limit: the citation
check proves a source exists, not that it supports the sentence.

**How did you handle rate limits and cost?** Two models with separate quotas,
`return_direct` tools (no extra LLM call), retrieval to shrink context, low reasoning
effort, automatic retries, one revision at most, token count per run.

**What if something fails?** Agents fall back to plain code, a failed scrape uses the search
snippet, embeddings fall back to keywords, the API returns a readable error.

**Security?** Keys in `.env`. Scraper only visits URLs from search and blocks private IPs
(SSRF). Web text is marked untrusted (prompt injection). Limits: a prompt cannot fully stop
injection, and the IP check does not cover DNS rebinding.

**How do you evaluate it?** Unit tests with fake LLMs, plus `eval/evaluate.py` for critic
score, source coverage, length, tokens and latency. The critic is an LLM judging an LLM, so
I would add a human-labelled test set.

**What would you improve?** Claim-level faithfulness check (for example RAGAS), parallel
sub-questions, caching, a job queue and authentication before public deployment.

## Say it honestly
Call it "production-style", not "production-level": it has no auth, persistence, monitoring
alerts or load testing. Run `eval/evaluate.py` and quote only numbers you measured.

## Suggested resume bullet
Built a multi-agent research assistant (LangGraph, LangChain, Groq, Tavily, RAG, FastAPI,
Streamlit) with a critic-driven revision loop, citation guardrails and offline tests.
