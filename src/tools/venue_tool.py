from typing import List
from langchain_core.tools import tool

from src.rag.retriever import get_retriever


_retriever = None  # Lazy loading


def _get_retriever():
    global _retriever
    
    if _retriever is None:
        _retriever = get_retriever(k=5)
    
    return _retriever


@tool
def search_venues(query: str) -> str:
    """Search the venue database for venues matching the given criteria.

    Args:
        query: Natural-language description of desired venue characteristics
               (e.g. 'large outdoor venue in Austin TX for 500 people').
    """

    retriever = _get_retriever()
    docs = retriever.invoke(query)
    
    if not docs:
        return "No matching venues found in the database."

    results: List[str] = []

    for i, doc in enumerate(docs, 1):
        results.append(f"--- Venue {i} ---\n{doc.page_content}")

    return "\n\n".join(results)
