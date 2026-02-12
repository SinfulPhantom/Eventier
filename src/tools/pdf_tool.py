import json
import re
from datetime import datetime
from typing import Dict, List

from fpdf import FPDF
from langchain_core.tools import tool

from src.config import OUTPUT_DIR


def _sanitize(text: str) -> str:
    """Replace characters that fpdf2's latin-1 encoding can't handle."""

    replacements = {
        "\u2018": "'", "\u2019": "'",  # smart single quotes
        "\u201c": '"', "\u201d": '"',  # smart double quotes
        "\u2013": "-", "\u2014": "--", # en-dash, em-dash
        "\u2026": "...",               # ellipsis
        "\u2022": "*",                 # bullet
        "\u00a0": " ",                 # non-breaking space
    }

    for orig, repl in replacements.items():
        text = text.replace(orig, repl)
    
    text = text.encode("latin-1", errors="replace").decode("latin-1")
    return text


class EventReportPDF(FPDF):
    """Custom PDF layout for event reports."""

    def header(self):
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(120, 120, 120)
        self.cell(0, 8, "Eventier - AI Event Planner Report", align="C", new_x="LMARGIN", new_y="NEXT")
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(4)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(160, 160, 160)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}}", align="C")

    def section_title(self, title: str):
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(30, 60, 120)
        self.cell(0, 10, _sanitize(title), new_x="LMARGIN", new_y="NEXT")
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(3)

    def field(self, label: str, value: str):
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(0, 0, 0)
        self.cell(45, 7, _sanitize(label + ":"))
        self.set_font("Helvetica", "", 10)
        self.multi_cell(0, 7, _sanitize(value), new_x="LMARGIN", new_y="NEXT")

    def body_text(self, text: str):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(0, 0, 0)
        self.multi_cell(0, 6, _sanitize(text))
        self.ln(2)


@tool
def generate_event_pdf(report_json: str) -> str:
    """Generate a formatted PDF report from event planning data.

    Args:
        report_json: JSON string containing the full event report with keys:
                     event_idea, venue_selection, booking, marketing_plan.
    """

    try:
        data: Dict = json.loads(report_json)
    except json.JSONDecodeError as e:
        return f"Invalid JSON: {e}"

    pdf = EventReportPDF()
    pdf.alias_nb_pages()
    pdf.add_page()

    # Title
    event_name: str = data.get("event_idea", {}).get("event_name", "Event Report")
    pdf.set_font("Helvetica", "B", 22)
    pdf.set_text_color(20, 40, 100)
    pdf.cell(0, 15, _sanitize(event_name), align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(6)

    # Event Concept
    idea: Dict = data.get("event_idea", {})
    if idea:
        pdf.section_title("Event Concept")
        pdf.field("Reason", idea.get("reason", "N/A"))
        pdf.field("Theme", idea.get("theme", "N/A"))
        pdf.field("Type", idea.get("event_type", "N/A"))
        pdf.field("Target Audience", idea.get("target_audience", "N/A"))
        pdf.field("Est. Attendance", str(idea.get("estimated_attendance", "N/A")))
        pdf.field("Budget", idea.get("estimated_budget", "N/A"))
        pdf.field("Location", idea.get("preferred_location", "N/A"))
        pdf.field("Date Range", idea.get("date_range", "N/A"))
        pdf.ln(2)
        pdf.body_text(idea.get("description", ""))
        pdf.ln(4)

    # Venue
    venue_sel: Dict = data.get("venue_selection", {})
    chosen: Dict = venue_sel.get("chosen_venue", {})

    if chosen:
        pdf.section_title("Selected Venue")
        pdf.field("Venue", chosen.get("name", "N/A"))
        pdf.field("Address", chosen.get("address", "N/A"))
        pdf.field("Capacity", str(chosen.get("capacity", "N/A")))
        pdf.field("Price", chosen.get("price", "N/A"))
        pdf.field("Amenities", ", ".join(chosen.get("amenities", [])))
        pdf.field("Suitability Score", f"{chosen.get('score', 'N/A')}/10")
        pdf.body_text(chosen.get("reasoning", ""))
        pdf.ln(4)

    alts: List[Dict] = venue_sel.get("alternatives", [])

    if alts:
        pdf.section_title("Alternative Venues")
        
        for alt in alts:
            pdf.field("Venue", alt.get("name", "N/A"))
            pdf.field("Address", alt.get("address", "N/A"))
            pdf.field("Score", f"{alt.get('score', 'N/A')}/10")
            pdf.ln(2)

    # Booking
    booking: Dict = data.get("booking", {})

    if booking:
        pdf.section_title("Booking Confirmation")
        pdf.field("Venue", booking.get("venue_name", "N/A"))
        pdf.field("Date", booking.get("event_date", "N/A"))
        pdf.field("Cost", booking.get("cost", "N/A"))
        pdf.field("Confirmation ID", booking.get("confirmation_id", "N/A"))
        
        if booking.get("notes"):
            pdf.field("Notes", booking["notes"])
        
        pdf.ln(4)

    # Marketing
    marketing: Dict = data.get("marketing_plan", {})
    
    if marketing:
        pdf.section_title("Marketing Plan")
        pdf.field("Strategy", marketing.get("strategy_summary", "N/A"))
        pdf.field("Channels", ", ".join(marketing.get("channels", [])))
        pdf.field("Call to Action", marketing.get("call_to_action", "N/A"))
        
        if marketing.get("hashtags"):
            pdf.field("Hashtags", " ".join(marketing["hashtags"]))
        
        pdf.ln(3)

        for variant in marketing.get("copy_variants", []):
            pdf.set_font("Helvetica", "B", 10)
            pdf.cell(0, 7, _sanitize(f"[{variant.get('channel', 'copy')}]"), new_x="LMARGIN", new_y="NEXT")
            pdf.body_text(variant.get("content", ""))

    # Save
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = re.sub(r"[^\w\s-]", "", event_name).strip().replace(" ", "_")[:40]
    filename = f"{safe_name}_{timestamp}.pdf"
    filepath = OUTPUT_DIR / filename
    pdf.output(str(filepath))

    return f"PDF saved to: {filepath}"
