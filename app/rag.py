"""Lightweight RAG: chunk the pages, embed them, keep only the most relevant chunks.

Why: whole pages would blow past the free token limit and bury the useful facts.
"""
import logging
import re
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import get_settings
from .schemas import Source

log = logging.getLogger(__name__)


class LocalEmbeddings(Embeddings):
    """Free embeddings that run on your CPU (FastEmbed, no PyTorch needed)."""

    def __init__(self, model_name: str):
        from fastembed import TextEmbedding
        self.model = TextEmbedding(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self.model.query_embed(text))).tolist()


@lru_cache
def get_embeddings() -> Embeddings:
    return LocalEmbeddings(get_settings().embedding_model)


def chunk_sources(sources: list[Source]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)
    docs = []
    for s in sources:
        for text in splitter.split_text(s.content or s.snippet):
            docs.append(Document(page_content=text, metadata={"source_id": s.id}))
    return docs


def _keyword_rank(query: str, docs: list[Document]) -> list[Document]:
    words = set(re.findall(r"\w{3,}", query.lower()))
    return sorted(docs, reverse=True,
                  key=lambda d: len(words & set(re.findall(r"\w{3,}", d.page_content.lower()))))


def rank_chunks(query: str, docs: list[Document]) -> tuple[list[Document], str]:
    """Semantic ranking, with keyword ranking as a fallback. Returns (docs, method)."""
    if get_settings().use_embeddings and docs:
        try:
            store = InMemoryVectorStore(get_embeddings())
            store.add_documents(docs)
            return store.similarity_search(query, k=len(docs)), "embeddings"
        except Exception as exc:
            log.warning("Embeddings unavailable, using keyword ranking: %s", exc)
    return _keyword_rank(query, docs), "keywords"


def build_context(topic: str, sources: list[Source]) -> tuple[str, str]:
    """Best chunk of every source first (diversity), then the best of the rest."""
    ranked, method = rank_chunks(topic, chunk_sources(sources))
    seen, first, rest = set(), [], []
    for doc in ranked:
        sid = doc.metadata["source_id"]
        (rest if sid in seen else first).append(doc)
        seen.add(sid)

    budget = get_settings().max_context_chars
    titles = {s.id: s.title for s in sources}
    blocks, used = [], 0
    for doc in first + rest:
        sid = doc.metadata["source_id"]
        block = f"[{sid}] {titles[sid][:100]}\n{doc.page_content}"
        if used + len(block) <= budget:
            blocks.append(block)
            used += len(block)
    return "\n\n".join(blocks), method
