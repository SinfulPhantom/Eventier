from typing import Dict
from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph, MessagesState

from src.config import LLM_MODEL, OPENAI_API_KEY

SYSTEM_PROMPT = SystemMessage(content="""\
You are the Booking agent for Eventier.

Given the event concept and selected venue, simulate confirming a booking.
Since this is a simulation (no real booking API), generate a realistic booking confirmation.

Your output MUST include:
- venue_name: Name of the booked venue
- event_date: A specific confirmed date (pick the best date from the suggested range)
- cost: A realistic cost estimate based on the venue's price range and event requirements
- confirmation_id: Generate a realistic confirmation ID (e.g. "EVT-2026-AUS-04821")
- notes: Any special arrangements, setup requirements, or important details

Make the confirmation feel authentic and detailed. Include practical details like:
- Setup and teardown times
- Catering arrangements
- AV/technical requirements
- Any venue-specific policies
""")


def create_booking_agent():
    """Build and return the booking agent."""

    llm = ChatOpenAI(model=LLM_MODEL, api_key=OPENAI_API_KEY, temperature=0.5)

    def call_model(state: MessagesState) -> Dict:
        return {"messages": [llm.invoke([SYSTEM_PROMPT] + state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", call_model)
    graph.set_entry_point("agent")
    graph.add_edge("agent", END)

    return graph.compile()
