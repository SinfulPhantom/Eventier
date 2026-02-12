from typing import Optional, List
from pydantic import BaseModel, Field


class EventIdea(BaseModel):
    """Output of the Planner agent — the initial event concept."""

    event_name: str = Field(description="Catchy name for the event")
    reason: str = Field(description="Why this event should happen — the driving purpose")
    theme: str = Field(description="Central theme or concept")
    event_type: str = Field(description="Type of event (conference, networking, gala, etc.)")
    target_audience: str = Field(description="Who the event is for")
    estimated_attendance: int = Field(description="Expected number of attendees")
    estimated_budget: str = Field(description="Rough budget range (e.g. '$5,000 - $10,000')")
    preferred_location: str = Field(description="City / area where the event should be held")
    date_range: str = Field(description="Suggested date window (e.g. 'March 15-17, 2026')")
    description: str = Field(description="2-3 sentence summary of the event")


class VenueOption(BaseModel):
    """A single candidate venue returned by the Venue Finder agent."""

    name: str = Field(description="Venue name")
    address: str = Field(description="Full street address")
    capacity: int = Field(description="Maximum capacity")
    price: str = Field(description="Price or price range")
    amenities: List[str] = Field(description="List of amenities offered")
    score: float = Field(
        description="Suitability score from 0-10 based on event requirements"
    )
    reasoning: str = Field(description="Why this venue is a good fit")


class VenueSelection(BaseModel):
    """Output of the Venue Finder agent — chosen venue plus alternatives."""

    chosen_venue: VenueOption = Field(description="The top recommended venue")
    alternatives: List[VenueOption] = Field(
        default_factory=list,
        description="Other viable venue options ranked by suitability",
    )


class BookingConfirmation(BaseModel):
    """Output of the Booking agent (simulated)."""

    venue_name: str = Field(description="Name of the booked venue")
    event_date: str = Field(description="Confirmed date for the event")
    cost: str = Field(description="Agreed cost / quote")
    confirmation_id: str = Field(description="Simulated booking confirmation ID")
    notes: Optional[str] = Field(
        default=None, description="Any special arrangements or notes"
    )


class CopyVariant(BaseModel):
    """A single piece of marketing copy."""

    channel: str = Field(description="Distribution channel (email, social, press, flyer)")
    content: str = Field(description="The marketing copy text")


class MarketingPlan(BaseModel):
    """Output of the Marketing agent."""

    strategy_summary: str = Field(description="High-level marketing strategy overview")
    channels: List[str] = Field(description="Marketing channels to use")
    copy_variants: List[CopyVariant] = Field(
        description="Ready-to-use marketing copy for each channel"
    )
    call_to_action: str = Field(description="Primary call-to-action text")
    hashtags: List[str] = Field(
        default_factory=list, description="Suggested social media hashtags"
    )


class EventReport(BaseModel):
    """Composite model aggregating all agent outputs for the final PDF."""

    event_idea: EventIdea
    venue_selection: VenueSelection
    booking: BookingConfirmation
    marketing_plan: MarketingPlan
