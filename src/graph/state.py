from typing import Annotated, Any, Optional, List, Dict

from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class EventPlannerState(TypedDict):
    """State that flows through the event planning graph."""
    
    user_request: str

    # Agent Outputs
    event_idea: Optional[Dict[str, Any]]
    venue_selection: Optional[Dict[str, Any]]
    booking: Optional[Dict[str, Any]]
    marketing_plan: Optional[Dict[str, Any]]

    # Budget Validation
    budget_retries: int

    # Final Output
    pdf_path: Optional[str]

    # Message History for Agent Communication
    messages: Annotated[List, add_messages]
