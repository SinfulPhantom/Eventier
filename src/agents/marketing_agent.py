from typing import Dict
from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph, MessagesState
from langgraph.prebuilt import ToolNode

from src.config import LLM_MODEL, OPENAI_API_KEY
from src.tools.search_tool import get_search_tool

SYSTEM_PROMPT = SystemMessage(content="""\
You are the Marketing agent for Eventier.

Given the event concept, venue, and booking details, create a comprehensive marketing plan.

Your output MUST include:
- strategy_summary: A high-level overview of the marketing approach
- channels: List of marketing channels to use (e.g. email, Instagram, LinkedIn, Twitter/X, press release, flyers)
- copy_variants: Ready-to-use marketing copy for each channel:
  - An email blast announcement
  - A social media post (Instagram/Twitter)
  - A LinkedIn professional post
  - A press release or flyer copy
- call_to_action: The primary CTA (e.g. "Register now at eventier.com/event-name")
- hashtags: 3-5 relevant hashtags

Guidelines:
- Match the tone to the event type (professional for corporate, energetic for festivals, etc.)
- Include specific event details (date, venue, location) in the copy
- Make the copy compelling and action-oriented
- Use web search to research current marketing trends relevant to this event type
- Do NOT use emoji characters in your output. The report is rendered as a PDF which cannot display emojis. Use plain text, punctuation, and descriptive words instead.
""")


def create_marketing_agent():
    """Build and return the marketing agent using bind_tools + ToolNode."""

    tools = [get_search_tool()]
    llm = ChatOpenAI(model=LLM_MODEL, api_key=OPENAI_API_KEY, temperature=0.8).bind_tools(tools)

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
