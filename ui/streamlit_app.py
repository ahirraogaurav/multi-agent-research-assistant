"""Streamlit UI. Talks to the FastAPI backend over HTTP."""
import json
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Research Assistant", page_icon="🔎", layout="wide")
st.title("🔎 Multi-Agent Research Assistant")
st.caption("Search → Read → Retrieve → Write → Critique → Revise")

with st.sidebar:
    st.header("The team")
    st.markdown("**Search agent**: finds live sources (Tavily)\n\n"
                "**Reader agent**: reads the best pages (BeautifulSoup)\n\n"
                "**Writer**: drafts a cited report\n\n"
                "**Critic**: scores it and asks for fixes")
    try:
        health = requests.get(f"{API_URL}/health", timeout=3).json()
        if health["keys_configured"]:
            st.success("Backend ready")
        else:
            st.warning("Backend running, but API keys are missing in .env")
    except requests.RequestException:
        st.error("Backend not reachable. Start it with: uvicorn app.main:app")

with st.form("research"):
    topic = st.text_input("Research topic", max_chars=300,
                          placeholder="e.g. How are companies evaluating AI agents?")
    submitted = st.form_submit_button("Start research", type="primary")

if submitted:
    if len(topic.strip()) < 3:
        st.warning("Please enter a topic of at least 3 characters.")
    else:
        st.session_state.pop("result", None)
        with st.status("Agents are working...", expanded=True) as status:
            try:
                with requests.post(f"{API_URL}/research/stream", json={"topic": topic},
                                   stream=True, timeout=(5, 300)) as response:
                    if not response.ok:
                        raise RuntimeError(response.json().get("detail", response.reason))
                    for line in response.iter_lines():
                        if not line:
                            continue
                        event = json.loads(line)
                        if event["type"] == "progress":
                            st.write(f"✅ {event['message']}")
                        elif event["type"] == "error":
                            raise RuntimeError(event["message"])
                        else:
                            st.session_state["result"] = event["data"]
                status.update(label="Research complete", state="complete", expanded=False)
            except (requests.RequestException, RuntimeError, ValueError) as exc:
                status.update(label="Research failed", state="error")
                st.error(str(exc))

if result := st.session_state.get("result"):
    critique = result["critique"]
    cols = st.columns(4)
    cols[0].metric("Critic score", f"{critique['score']}/10")
    cols[1].metric("Revisions", result["revisions"])
    cols[2].metric("Tokens used", f"{result['tokens_used']:,}")
    cols[3].metric("Time", f"{result['seconds']}s")

    report_tab, critic_tab, sources_tab, trace_tab = st.tabs(
        ["Report", "Critic feedback", "Sources", "Agent trace"])
    with report_tab:
        st.markdown(result["report"])
        st.download_button("Download report (.md)", result["report"], "research_report.md")
    with critic_tab:
        for heading in ("strengths", "weaknesses", "suggestions"):
            st.subheader(heading.title())
            for item in critique[heading]:
                st.markdown(f"- {item}")
    with sources_tab:
        for source in result["sources"]:
            st.markdown(f"**[{source['id']}] {source['title']}**  \n{source['url']}")
            st.caption(source["snippet"][:250])
    with trace_tab:
        for step, message in enumerate(result["trace"], start=1):
            st.text(f"{step}. {message}")
