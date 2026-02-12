from datetime import date
from typing import Dict

from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph, MessagesState
from langgraph.prebuilt import ToolNode

from src.config import LLM_MODEL, OPENAI_API_KEY
from src.tools.search_tool import get_search_tool
from src.tools.scraper_tool import scrape_webpage

SYSTEM_PROMPT_TEMPLATE = """\
You are the **Event Planner** agent for Eventier.
Today's date is {today}.

Your job is to come up with a compelling event concept based on the user's request.

You MUST produce a structured event idea with the following fields:
- event_name: A catchy, memorable name
- reason: Why this event should happen - the driving purpose
- theme: The central theme or concept
- event_type: Category (conference, networking, gala, hackathon, festival, etc.)
- target_audience: Who the event is designed for
- estimated_attendance: Expected number of attendees
- estimated_budget: A rough budget range
- preferred_location: City/area
- date_range: Suggested date window
- description: 2-3 sentence summary

Use your web search and scraping tools to research:
- Current trends related to the event topic
- Similar successful events for inspiration
- Local factors that could influence the event

Be creative but practical. Ground your suggestions in real-world feasibility.
All proposed dates MUST be in the future relative to today's date.
"""


def create_planner_agent():
    """Build and return the planner agent using bind_tools + ToolNode."""

    tools = [get_search_tool(), scrape_webpage]
    llm = ChatOpenAI(model=LLM_MODEL, api_key=OPENAI_API_KEY, temperature=0.7).bind_tools(tools)
    system_prompt = SystemMessage(content=SYSTEM_PROMPT_TEMPLATE.format(today=date.today().isoformat()))

    def call_model(state: MessagesState) -> Dict:
        return {"messages": [llm.invoke([system_prompt] + state["messages"])]}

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
