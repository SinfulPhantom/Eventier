import re
from typing import Dict, List

from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from src.agents.booking_agent import create_booking_agent
from src.agents.marketing_agent import create_marketing_agent
from src.agents.planner_agent import create_planner_agent
from src.agents.venue_agent import create_venue_agent
from src.config import LLM_MODEL, OPENAI_API_KEY
from src.graph.state import EventPlannerState
from src.models.schemas import (
    BookingConfirmation,
    EventIdea,
    EventReport,
    MarketingPlan,
    VenueSelection,
)
from src.tools.pdf_tool import generate_event_pdf


######################################################
# Get Structured Output from Agent Messages
######################################################
def _extract_structured_output(messages: List, model_class):
    """Use an LLM call to parse the agent's output into a Pydantic model."""

    llm = ChatOpenAI(model=LLM_MODEL, api_key=OPENAI_API_KEY, temperature=0)
    structured_llm = llm.with_structured_output(model_class)
    ai_texts = []

    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content:
            ai_texts.append(msg.content)
        if len(ai_texts) >= 3:
            break
    
    context = "\n\n".join(reversed(ai_texts))

    return structured_llm.invoke(
        f"Extract the structured data from the following agent output:\n\n{context}"
    )


######################################################
# Graph Nodes
######################################################
def planner_node(state: EventPlannerState) -> Dict:
    """Run the Planner agent to create the event concept."""

    agent = create_planner_agent()
    result = agent.invoke(
        {"messages": [HumanMessage(content=state["user_request"])]}
    )
    messages = result["messages"]
    event_idea = _extract_structured_output(messages, EventIdea)

    return {
        "event_idea": event_idea.model_dump(),
        "messages": [AIMessage(content=f"[Planner] Event concept created: {event_idea.event_name}")],
    }

def venue_node(state: EventPlannerState) -> Dict:
    """Run the Venue Finder agent to select a venue."""

    idea = state["event_idea"]
    retries = state.get("budget_retries", 0)
    prompt = (
        f"Find the best venue for this event:\n"
        f"Event: {idea['event_name']}\n"
        f"Type: {idea['event_type']}\n"
        f"Location: {idea['preferred_location']}\n"
        f"Expected Attendance: {idea['estimated_attendance']}\n"
        f"Budget: {idea['estimated_budget']}\n"
        f"Description: {idea['description']}"
    )

    if retries > 0:
        prev_venue = state["venue_selection"]["chosen_venue"]["name"]
        prev_cost = state["booking"]["cost"]
        prompt += (
            f"\n\nBUDGET ALERT: The previous venue '{prev_venue}' resulted in a cost "
            f"of {prev_cost}, which EXCEEDS the budget of {idea['estimated_budget']}. "
            f"You MUST find a cheaper alternative that fits within the budget. "
            f"Do NOT select '{prev_venue}' again."
        )

    agent = create_venue_agent()
    result = agent.invoke({"messages": [HumanMessage(content=prompt)]})
    messages = result["messages"]

    venue_selection = _extract_structured_output(messages, VenueSelection)

    return {
        "venue_selection": venue_selection.model_dump(),
        "messages": [AIMessage(content=f"[Venue Finder] Selected venue: {venue_selection.chosen_venue.name}")],
    }

def booking_node(state: EventPlannerState) -> Dict:
    """Run the Booking agent to book (simulate) a reservation."""

    idea = state["event_idea"]
    venue = state["venue_selection"]["chosen_venue"]
    prompt = (
        f"Book this venue for the event:\n"
        f"Event: {idea['event_name']} ({idea['event_type']})\n"
        f"Date Range: {idea['date_range']}\n"
        f"Attendance: {idea['estimated_attendance']}\n"
        f"Budget: {idea['estimated_budget']}\n"
        f"Venue: {venue['name']}\n"
        f"Address: {venue['address']}\n"
        f"Price: {venue['price']}\n"
        f"Amenities: {', '.join(venue['amenities'])}\n\n"
        f"IMPORTANT: The total cost MUST stay within the budget of {idea['estimated_budget']}."
    )

    agent = create_booking_agent()
    result = agent.invoke({"messages": [HumanMessage(content=prompt)]})
    messages = result["messages"]
    booking = _extract_structured_output(messages, BookingConfirmation)

    return {
        "booking": booking.model_dump(),
        "messages": [AIMessage(content=f"[Booker] Booking confirmed: {booking.confirmation_id}")],
    }

######################################################
# Budget Validation
######################################################
MAX_BUDGET_RETRIES = 2

def _parse_dollar_amount(text: str) -> float | None:
    """Extract the largest dollar amount from a string like '$10,000' or '$5,000 - $10,000'."""

    amounts = re.findall(r"\$([\d,]+(?:\.\d{2})?)", str(text))

    if not amounts:
        return None

    return max(float(a.replace(",", "")) for a in amounts)

def budget_validation_node(state: EventPlannerState) -> Dict:
    """Check whether the booking cost exceeds the event budget."""

    budget_str: str = state["event_idea"].get("estimated_budget", "")
    cost_str: str = state["booking"].get("cost", "")
    budget: float = _parse_dollar_amount(budget_str)
    cost: float = _parse_dollar_amount(cost_str)
    retries: int = state.get("budget_retries", 0)
    over_budget: bool = budget is not None and cost is not None and cost > budget

    if over_budget:
        if retries < MAX_BUDGET_RETRIES:
            msg = (
                f"[Budget Check] FAILED - Cost ${cost:,.0f} exceeds budget ${budget:,.0f}. "
                f"Retrying with a cheaper venue (attempt {retries + 1}/{MAX_BUDGET_RETRIES})."
            )
            return {"budget_retries": retries + 1, "messages": [AIMessage(content=msg)]}

        msg = (
            f"[Budget Check] WARNING - Cost ${cost:,.0f} exceeds budget ${budget:,.0f}, "
            f"but max retries ({MAX_BUDGET_RETRIES}) reached. Proceeding with best available option."
        )
        return {"messages": [AIMessage(content=msg)]}

    cost_label: str = f"${cost:,.0f}" if cost else cost_str
    budget_label: str = f"${budget:,.0f}" if budget else budget_str

    return {
        "messages": [
            AIMessage(content=f"[Budget Check] PASSED - Cost {cost_label} is within budget {budget_label}.")
        ],
    }

def budget_route(state: EventPlannerState) -> str:
    """Route based on budget validation result."""

    budget: float = _parse_dollar_amount(state["event_idea"].get("estimated_budget", ""))
    cost: float = _parse_dollar_amount(state["booking"].get("cost", ""))
    retries: int = state.get("budget_retries", 0)
    can_retry: bool = retries <= MAX_BUDGET_RETRIES
    over_budget: bool = budget is not None and cost is not None and cost > budget and can_retry
    
    return "over_budget" if over_budget else "within_budget"

def marketing_node(state: EventPlannerState) -> Dict:
    """Run the Marketing agent to create a marketing plan."""

    idea: Dict = state["event_idea"]
    venue: Dict = state["venue_selection"]["chosen_venue"]
    booking: Dict = state["booking"]
    prompt = (
        f"Create a marketing plan for this event:\n"
        f"Event: {idea['event_name']}\n"
        f"Type: {idea['event_type']}\n"
        f"Theme: {idea['theme']}\n"
        f"Audience: {idea['target_audience']}\n"
        f"Description: {idea['description']}\n"
        f"Date: {booking['event_date']}\n"
        f"Venue: {venue['name']}, {venue['address']}\n"
        f"Budget: {idea['estimated_budget']}"
    )

    agent = create_marketing_agent()
    result = agent.invoke({"messages": [HumanMessage(content=prompt)]})
    messages = result["messages"]

    marketing_plan = _extract_structured_output(messages, MarketingPlan)

    return {
        "marketing_plan": marketing_plan.model_dump(),
        "messages": [AIMessage(content="[Marketer] Marketing plan created.")],
    }

def pdf_node(state: EventPlannerState) -> Dict:
    """Generate the final PDF report."""

    report: EventReport = EventReport(
        event_idea=EventIdea(**state["event_idea"]),
        venue_selection=VenueSelection(**state["venue_selection"]),
        booking=BookingConfirmation(**state["booking"]),
        marketing_plan=MarketingPlan(**state["marketing_plan"]),
    )

    result = generate_event_pdf.invoke({"report_json": report.model_dump_json()})

    return {
        "pdf_path": result,
        "messages": [AIMessage(content=f"[PDF] {result}")],
    }

######################################################
# Build the State Graph for the Workflow
######################################################
def build_graph() -> StateGraph[EventPlannerState]:
    """Construct and compile the workflow graph."""

    graph: StateGraph[EventPlannerState] = StateGraph(EventPlannerState)

    graph.add_node("planner", planner_node)
    graph.add_node("venue_finder", venue_node)
    graph.add_node("booker", booking_node)
    graph.add_node("marketer", marketing_node)
    graph.add_node("pdf_generator", pdf_node)

    graph.add_node("budget_check", budget_validation_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "venue_finder")
    graph.add_edge("venue_finder", "booker")
    graph.add_edge("booker", "budget_check")
    graph.add_conditional_edges(
        "budget_check",
        budget_route,
        {"over_budget": "venue_finder", "within_budget": "marketer"},
    )
    graph.add_edge("marketer", "pdf_generator")
    graph.add_edge("pdf_generator", END)

    return graph.compile()
