from typing import Dict
from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph, MessagesState
from langgraph.prebuilt import ToolNode

from src.config import LLM_MODEL, OPENAI_API_KEY
from src.tools.search_tool import get_search_tool
from src.tools.scraper_tool import scrape_webpage
from src.tools.venue_tool import search_venues

SYSTEM_PROMPT = SystemMessage(content="""\
You are the **Venue Finder** agent for Eventier.

Given an event concept, find the best venue. You have access to:
1. A venue database (search_venues) - always check this first
2. Web search - for finding additional venues or details
3. Web scraper - for getting details from venue websites

Your output MUST include:
- chosen_venue: The top recommended venue with name, address, capacity, price, amenities, a suitability score (0-10), and reasoning
- alternatives: 1-2 alternative venue options with the same fields

Selection criteria (weigh these based on the event):
- Location match (correct city/area)
- Capacity fit (should comfortably accommodate estimated attendance)
- Amenities alignment (does it have what the event needs?)
- Budget fit (within the estimated budget range)
- Venue type match (appropriate for the event type)

Always start by searching the venue database, then supplement with web search if needed.
""")


def create_venue_agent():
    """Build and return the venue finder agent using bind_tools + ToolNode."""

    tools = [search_venues, get_search_tool(), scrape_webpage]
    llm = ChatOpenAI(model=LLM_MODEL, api_key=OPENAI_API_KEY, temperature=0.3).bind_tools(tools)

    def call_model(state: MessagesState) -> Dict:
        return {"messages": [llm.invoke([SYSTEM_PROMPT] + state["messages"])]}

    def should_continue(state: MessagesState) -> str:
        last = state["messages"][-1]
        return "tools" if last.tool_calls else END

    graph = StateGraph(MessagesState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", ToolNode(tools))
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()
