"""The research agent, exposed to the writer as a *tool*.

This is the deliberate contrast with the coordinator's delegation. The
coordinator *transfers* control and it does not come back. Here the writer
*calls* the research agent through an ``AgentTool``: the research agent runs, a
value (its summary) is returned, and control stays with the writer.

The search itself is a plain Python function -- it never touches the LLM
provider -- so wrapping it keeps the whole pipeline model-agnostic. Default is
keyless DuckDuckGo; set ``SEARCH_PROVIDER=tavily`` + ``TAVILY_API_KEY`` to swap
backends. Any failure degrades to an empty result list rather than crashing the
run; the research agent is told to admit when it found nothing.
"""

from google.adk.agents import LlmAgent
from google.adk.tools.agent_tool import AgentTool

from . import prompts
from .config import MODEL, SEARCH_MAX_RESULTS, SEARCH_PROVIDER, TAVILY_API_KEY


def _search_duckduckgo(query: str, max_results: int) -> list[dict]:
    """Keyless web search via DuckDuckGo. Returns [] if the package or network
    is unavailable."""
    try:
        from ddgs import DDGS  # maintained successor to duckduckgo_search
    except ImportError:
        try:
            from duckduckgo_search import DDGS  # older package name
        except ImportError:
            return []
    with DDGS() as ddgs:
        hits = ddgs.text(query, max_results=max_results)
    return [
        {
            "title": h.get("title", ""),
            "snippet": h.get("body", ""),
            "url": h.get("href", ""),
        }
        for h in (hits or [])
    ]


def _search_tavily(query: str, max_results: int) -> list[dict]:
    """Web search via Tavily. Requires TAVILY_API_KEY."""
    if not TAVILY_API_KEY:
        return []
    from tavily import TavilyClient

    client = TavilyClient(api_key=TAVILY_API_KEY)
    resp = client.search(query, max_results=max_results)
    return [
        {
            "title": r.get("title", ""),
            "snippet": r.get("content", ""),
            "url": r.get("url", ""),
        }
        for r in resp.get("results", [])
    ]


def web_search(query: str) -> dict:
    """Search the web for a focused query and return ranked results.

    Args:
      query: A specific, focused search query about the claim to ground.

    Returns:
      A dict with a ``results`` list of ``{title, snippet, url}`` items. The list
      is empty when the search backend is unavailable or finds nothing.
    """
    try:
        if SEARCH_PROVIDER == "tavily":
            results = _search_tavily(query, SEARCH_MAX_RESULTS)
        else:
            results = _search_duckduckgo(query, SEARCH_MAX_RESULTS)
    except Exception as exc:  # network/library hiccup -- never crash the run
        return {"results": [], "error": f"{type(exc).__name__}: {exc}"}
    return {"results": results}


research_agent = LlmAgent(
    name="research_agent",
    model=MODEL,
    description=(
        "Grounds a single factual claim by running a web search and returning a "
        "short factual summary. Use when a claim needs a real source, not when "
        "the problem is style or structure."
    ),
    instruction=prompts.RESEARCH_INSTRUCTION,
    tools=[web_search],
    output_key="research_result",
)

# Wrapped as a tool so the WRITER can call it and get the summary back. Control
# returns to the writer (contrast with transfer_to_agent in agent.py).
research_tool = AgentTool(agent=research_agent)
