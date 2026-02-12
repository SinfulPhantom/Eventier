from langchain_tavily import TavilySearch

from src.config import TAVILY_API_KEY


def get_search_tool(max_results: int = 5) -> TavilySearch:
    """Return a Tavily web-search tool."""

    return TavilySearch(
        max_results=max_results,
        tavily_api_key=TAVILY_API_KEY,
    )
