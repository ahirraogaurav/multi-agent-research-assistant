# Multi-Agent AI Research Assistant

A research system that turns a topic into a cited report. It searches the live web, reads the
most relevant pages, retrieves the useful passages, writes a report, reviews it and revises it
once if the quality score is low.

Built with LangGraph, LangChain, Groq, Tavily, FastAPI and Streamlit. Runs on free API tiers.

## Contents
[Problem](#problem) · [Features](#features) · [How it works](#how-it-works) ·
[Tech stack](#tech-stack) · [Getting started](#getting-started) · [API](#api) ·
[Configuration](#configuration) · [Testing](#testing-and-evaluation) ·
[Limitations](#limitations) · [Roadmap](#roadmap)

## Problem
A chatbot answering from memory can be out of date and hard to verify. This project grounds
each report in web sources collected at request time and links the sources it cites, so a
reader can check them.

## Features
- **Four specialised roles:** search agent, reader agent, writer and critic
- **Retrieval (RAG):** chunking, local embeddings and similarity ranking
- **Self-review:** structured critic feedback drives at most one revision
- **Citation guardrail:** removes citation numbers that match no source
- **Live progress:** the API streams each step to the UI
- **Fallbacks:** for failed tool calls, unreadable pages and unavailable embeddings
- **Run metrics:** critic score, revisions, tokens and time
- **Offline tests:** no API keys needed

## How it works
```mermaid
flowchart TD
    T([Research topic]) --> S[Search agent<br/>Tavily]
    S --> R[Reader agent<br/>BeautifulSoup]
    R --> G[Retrieval<br/>chunk, embed, rank]
    G --> W[Writer<br/>gpt-oss-120b]
    W --> C[Critic<br/>gpt-oss-20b]
    C -- score below 7, once --> W
    C --> F[Citation check]
    F --> O([Cited report])
```

1. **Search:** the agent writes a search query and collects up to 5 sources.
2. **Read:** the agent chooses up to 3 URLs, which are scraped in parallel.
3. **Retrieve:** pages are split into chunks and ranked against the topic.
4. **Write:** the writer uses only the retrieved evidence and cites it as `[1]`, `[2]`.
5. **Critique:** the critic scores the draft from 1 to 10 and lists fixes.
6. **Finalize:** the best draft is checked and the source list is appended by code.

Design details are in [ARCHITECTURE.md](ARCHITECTURE.md).

## Tech stack
| Layer | Technology |
|---|---|
| LLM inference | Groq: `openai/gpt-oss-20b`, `openai/gpt-oss-120b` |
| Agents and chains | LangChain (`create_agent`, LCEL) |
| Orchestration | LangGraph |
| Web search | Tavily |
| Scraping | Requests, BeautifulSoup |
| Retrieval | FastEmbed (`bge-small-en-v1.5`), in-memory vector store |
| Backend | FastAPI, Pydantic |
| Frontend | Streamlit |
| Quality and packaging | pytest, Docker Compose, LangSmith (optional) |

## Getting started
### Requirements
- Python 3.11 to 3.13
- A free [Groq API key](https://console.groq.com) and [Tavily API key](https://app.tavily.com)

### Install
```bash
git clone https://github.com/YOUR-USERNAME/research-assistant.git
cd research-assistant
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env
```
Add `GROQ_API_KEY` and `TAVILY_API_KEY` to `.env`.

### Run
Use two terminals, with the virtual environment active in both.
```bash
uvicorn app.main:app --reload            # API: http://localhost:8000/docs
streamlit run ui/streamlit_app.py        # UI:  http://localhost:8501
```

### Run with Docker
```bash
docker compose up --build
```

## API
| Method | Path | Description |
|---|---|---|
| GET | `/health` | Service status and model names |
| POST | `/research` | Returns the finished result |
| POST | `/research/stream` | Streams progress, then the result |

```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"topic": "How are AI agents evaluated?"}'
```
The response contains `topic`, `report`, `critique`, `sources`, `revisions`, `trace`,
`tokens_used` and `seconds`.

## Configuration
Set any of these in `.env` to override the defaults.

| Variable | Default | Meaning |
|---|---|---|
| `FAST_MODEL` | `openai/gpt-oss-20b` | Agents and critic |
| `SMART_MODEL` | `openai/gpt-oss-120b` | Writer |
| `MAX_SEARCH_RESULTS` | 5 | Sources per search |
| `MAX_URLS_TO_READ` | 3 | Pages scraped |
| `MAX_CONTEXT_CHARS` | 9000 | Evidence sent to the writer |
| `QUALITY_THRESHOLD` | 7 | Score that skips revision |
| `MAX_REVISIONS` | 1 | Revision limit |
| `USE_EMBEDDINGS` | true | `false` uses keyword ranking |

## Testing and evaluation
```bash
python -m pytest -q          # offline tests with fake LLMs
python -m eval.evaluate      # real API calls, uses free quota
```
The tests cover the revision logic, agent tool calls and fallback, vector retrieval, URL
safety, HTML cleaning and the API. The evaluation script reports critic score, source
coverage, word count, tokens and latency.

## Project structure
```
research-assistant/
├── app/
│   ├── config.py       # settings
│   ├── schemas.py      # data models
│   ├── llm.py          # LLM factory
│   ├── tools.py        # search and scraper tools
│   ├── agents.py       # search and reader agents
│   ├── rag.py          # retrieval
│   ├── chains.py       # writer and critic
│   ├── pipeline.py     # LangGraph workflow
│   └── main.py         # FastAPI app
├── ui/streamlit_app.py
├── eval/evaluate.py
├── tests/test_pipeline.py
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Limitations
- The critic is an LLM, so its score is a guide and not proof of accuracy.
- The citation check confirms a source exists, not that it supports the sentence.
- Pages that need JavaScript or are not HTML fall back to the search snippet.
- Free tiers limit throughput. See the current
  [Groq limits](https://console.groq.com/docs/rate-limits).
- No authentication or persistence. Do not expose it publicly as it is.
- The first run downloads the embedding model. If that fails, keyword ranking is used.

## Roadmap
- [ ] Claim-level faithfulness evaluation
- [ ] Parallel sub-question research
- [ ] Caching of searches and pages
- [ ] PDF source support
- [ ] CI with GitHub Actions