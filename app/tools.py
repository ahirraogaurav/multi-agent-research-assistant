"""The two tools from the workflow: Tavily web search and a BeautifulSoup scraper."""
import ipaddress
import logging
import socket
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from langchain_core.tools import tool
from tavily import TavilyClient

from .config import get_settings
from .schemas import Source

log = logging.getLogger(__name__)
MAX_BYTES = 2_000_000


def search_web(query: str) -> list[Source]:
    settings = get_settings()
    client = TavilyClient(api_key=settings.tavily_api_key)
    data = client.search(query[:400], max_results=settings.max_search_results, search_depth="basic")
    return [
        Source(title=r.get("title") or r["url"], url=r["url"], snippet=r.get("content", "")[:600])
        for r in data.get("results", [])
    ]


def is_safe_url(url: str) -> bool:
    """SSRF guard: only http(s) URLs that resolve to public IP addresses."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    try:
        infos = socket.getaddrinfo(parsed.hostname, None)
        return all(ipaddress.ip_address(info[4][0]).is_global for info in infos)
    except (OSError, ValueError):
        return False


def extract_text(html: str | bytes) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript"]):
        tag.decompose()
    body = soup.find("article") or soup.find("main") or soup.body or soup
    return " ".join(body.get_text(" ").split())


def scrape_page(url: str) -> str:
    """Return the readable text of a page, or "" if it cannot be read."""
    try:
        for _ in range(4):  # follow redirects by hand so every hop is checked
            if not is_safe_url(url):
                return ""
            with requests.get(url, timeout=10, stream=True, allow_redirects=False,
                              headers={"User-Agent": "Mozilla/5.0 (research-assistant)"}) as resp:
                if resp.is_redirect:
                    url = urljoin(url, resp.headers["Location"])
                    continue
                resp.raise_for_status()
                if "html" not in resp.headers.get("Content-Type", ""):
                    return ""
                raw = b""
                for chunk in resp.iter_content(65_536):
                    raw += chunk
                    if len(raw) > MAX_BYTES:
                        break
            return extract_text(raw)[: get_settings().max_page_chars]
    except requests.RequestException as exc:
        log.warning("Could not scrape %s: %s", url, exc)
    return ""


def scrape_many(urls: list[str]) -> dict[str, str]:
    """Scrape in parallel: network waiting is the slow part, so threads help."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(zip(urls, pool.map(scrape_page, urls)))


# --- LangChain tool wrappers ---------------------------------------------------
# return_direct=True: the agent stops after the tool runs, so raw web content is not
# sent back through the LLM. That saves one LLM call and thousands of tokens per agent.

@tool(response_format="content_and_artifact", return_direct=True)
def web_search_tool(query: str):
    """Search the live web. Pass one focused search-engine query."""
    sources = search_web(query)
    return f"Found {len(sources)} results for: {query}", sources


def make_scrape_tool(allowed_urls: set[str]):
    """Build a scraper limited to URLs that came from the search step."""

    @tool(response_format="content_and_artifact", return_direct=True)
    def scrape_url_tool(urls: list[str]):
        """Download and extract the text of the chosen web pages."""
        chosen = [u for u in urls if u in allowed_urls][: get_settings().max_urls_to_read]
        pages = scrape_many(chosen)
        return f"Read {sum(bool(t) for t in pages.values())} pages", pages

    return scrape_url_tool
