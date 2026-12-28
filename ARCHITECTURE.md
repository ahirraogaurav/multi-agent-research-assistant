# Architecture

## 1. Goals
- Produce reports grounded in sources fetched at request time.
- Stay within free API limits.
- Keep each part small enough to read, test and replace.

## 2. System view
```mermaid
flowchart LR
    U([User]) --> UI[Streamlit UI]
    UI -- HTTP and NDJSON --> API[FastAPI]
    API --> G[LangGraph pipeline]
    G --> LLM[(Groq)]
    G --> TV[(Tavily)]
    G --> WEB[(Web pages)]
    G --> EMB[Local embeddings]
```

| Layer | Files | Responsibility |
|---|---|---|
| Presentation | `ui/streamlit_app.py` | Input, live progress, results |
| API | `app/main.py` | Validation, streaming, error messages |
| Orchestration | `app/pipeline.py` | Order of steps, state, revision loop |
| Intelligence | `agents.py`, `chains.py`, `rag.py` | Decisions, writing, review, retrieval |
| Integration | `tools.py`, `llm.py` | External services |
| Contracts | `schemas.py`, `config.py` | Data models and settings |

## 3. Request lifecycle
```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit
    participant API as FastAPI
    participant G as LangGraph
    participant X as Groq, Tavily, Web
    User->>UI: Enter topic
    UI->>API: POST /research/stream
    API->>API: Validate topic and keys
    API->>G: Start run
    loop Each node
        G->>X: Calls needed by the node
        X-->>G: Response
        G-->>API: State update
        API-->>UI: progress event
    end
    API-->>UI: result event
    UI-->>User: Report, critique, sources, trace
```

## 4. Pipeline
```mermaid
stateDiagram-v2
    [*] --> search
    search --> read
    read --> retrieve
    retrieve --> write
    write --> critique
    critique --> write: low score and revision left
    critique --> finalize: otherwise
    finalize --> [*]
```

| Node | Type | Model | Reads | Writes |
|---|---|---|---|---|
| search | Agent with one tool | gpt-oss-20b | topic | sources |
| read | Agent with one tool | gpt-oss-20b | topic, sources | page text |
| retrieve | Code | bge-small embeddings | topic, sources | context |
| write | LCEL chain | gpt-oss-120b | context, critique, draft | draft, revision count |
| critique | Chain with structured output | gpt-oss-20b | context, draft | critique, best draft |
| finalize | Code | none | best draft, sources | report |

## 5. State
`ResearchState` is a typed dictionary that lives for one run.

| Key | Meaning |
|---|---|
| `topic` | User input |
| `sources` | Numbered sources with snippet and page text |
| `context` | Retrieved evidence |
| `draft`, `critique` | Latest attempt and its review |
| `best_draft`, `best_critique` | Highest-scored attempt |
| `revisions` | Number of rewrites |
| `report` | Final output |
| `trace` | Step messages, appended by each node |

## 6. Agents and chains
An **agent** is used where the model must choose an action: the search query, or which URLs
to read. A **chain** (prompt, model, parser) is used where the task is fixed.

The tools use `return_direct=True`, so an agent stops after its tool runs. This avoids sending
raw web text through the model again. The trade-off is that the agent cannot react to poor
results and try again.

## 7. Retrieval
1. Split each page into chunks of 900 characters with 120 overlap.
2. Embed the chunks and the topic with `bge-small-en-v1.5`.
3. Rank by similarity.
4. Take the best chunk of each source first, then the next best overall.
5. Stop adding when the 9,000 character budget is full.

An in-memory store is enough because each run has little data and discards it.

## 8. Failure handling
| Problem | Behaviour |
|---|---|
| Agent makes no valid tool call | Plain-code fallback |
| Page cannot be scraped | Search snippet is used |
| Embedding model unavailable | Keyword ranking |
| Groq rate limit (429) | Client retries, then a readable error |
| No search results or empty report | Run stops with a message |
| Missing API keys | HTTP 503 |
| Invalid topic | HTTP 422 |

## 9. Security
| Risk | Control | Remaining gap |
|---|---|---|
| Leaked keys | `.env` is ignored by Git and Docker builds | Rotate any key that is exposed |
| SSRF | Only search-result URLs, public IPs, each redirect checked | DNS rebinding |
| Prompt injection | Web text marked untrusted in prompts | Prompts cannot fully prevent it |
| Invented links | Source list built by code | URLs written in the report body are not filtered |
| Abuse | Topic length limit | No authentication or request limiting |

## 10. Scaling path
| Need | Change |
|---|---|
| Many users | Job queue and background workers |
| Repeated topics | Cache for search and page results |
| Reusing documents | Persistent vector database |
| Operations | Structured logs, tracing and alerts |
| Public access | Authentication and rate limiting |