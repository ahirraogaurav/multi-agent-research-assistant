"""FastAPI backend. Run: uvicorn app.main:app --reload   Docs: http://localhost:8000/docs"""
import json
import logging

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from .config import get_settings
from .pipeline import run_research, stream_research
from .schemas import ResearchRequest, ResearchResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)
app = FastAPI(title="Multi-Agent Research Assistant", version="1.0.0")


def require_keys() -> None:
    settings = get_settings()
    if not (settings.groq_api_key and settings.tavily_api_key):
        raise HTTPException(503, "Set GROQ_API_KEY and TAVILY_API_KEY in the .env file")


def friendly_error(exc: Exception) -> str:
    """Never leak stack traces or keys to the client."""
    status = getattr(exc, "status_code", None)
    if status == 429:
        return "Groq free-tier rate limit reached. Wait a minute and retry (daily limits also apply)."
    if status == 401:
        return "Groq rejected the API key. Check GROQ_API_KEY."
    if isinstance(exc, RuntimeError):
        return str(exc)
    return f"Research failed ({type(exc).__name__}). Check the server logs."


@app.get("/health")
def health():
    settings = get_settings()
    return {"status": "ok", "keys_configured": bool(settings.groq_api_key and settings.tavily_api_key),
            "fast_model": settings.fast_model, "smart_model": settings.smart_model}


@app.post("/research", response_model=ResearchResponse)
def research(request: ResearchRequest):
    require_keys()
    try:
        return run_research(request.topic)
    except Exception as exc:
        log.exception("Research failed")
        raise HTTPException(502, friendly_error(exc)) from exc


@app.post("/research/stream")
def research_stream(request: ResearchRequest):
    """One JSON object per line, so the UI can show each agent as it finishes."""
    require_keys()

    def events():
        try:
            for event in stream_research(request.topic):
                yield json.dumps(event) + "\n"
        except Exception as exc:
            log.exception("Research failed")
            yield json.dumps({"type": "error", "message": friendly_error(exc)}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")
