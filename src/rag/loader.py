import json
from typing import List, Dict

from langchain_core.documents import Document

from src.config import DATA_DIR


def _load_json(filename: str) -> List[Dict]:
    path = DATA_DIR / filename

    with open(path, encoding="utf-8") as f:
        return json.load(f)

def load_venues() -> List[Document]:
    """Load venue records as Documents."""
    
    docs: List[Document] = []
    
    for v in _load_json("venues.json"):
        text = (
            f"Venue: {v['name']}\n"
            f"Location: {v['address']}\n"
            f"City: {v['city']}, {v['state']}\n"
            f"Capacity: {v['capacity']}\n"
            f"Type: {v['type']}\n"
            f"Amenities: {', '.join(v['amenities'])}\n"
            f"Price Range: {v['price_range']}\n"
            f"Description: {v['description']}\n"
            f"Contact: {v['contact']}"
        )
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": "venues.json",
                    "name": v["name"],
                    "city": v["city"],
                    "state": v["state"],
                    "capacity": v["capacity"],
                    "type": v["type"],
                },
            )
        )
    
    return docs

def load_past_events() -> List[Document]:
    """Load past-event records as Documents."""
    
    docs: List[Document] = []
    
    for e in _load_json("past_events.json"):
        text = (
            f"Event: {e['title']}\n"
            f"Type: {e['type']}\n"
            f"Audience: {e['audience']}\n"
            f"Location: {e['location']}\n"
            f"Venue: {e['venue']}\n"
            f"Attendance: {e['attendance']}\n"
            f"Budget: {e['budget']}\n"
            f"Highlights: {'; '.join(e['highlights'])}\n"
            f"Outcome: {e['outcome']}"
        )
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": "past_events.json",
                    "title": e["title"],
                    "type": e["type"],
                    "location": e["location"],
                },
            )
        )
    
    return docs

def load_marketing_templates() -> List[Document]:
    """Load marketing template records as Documents."""
    
    docs: List[Document] = []
    
    for t in _load_json("marketing_templates.json"):
        text = (
            f"Template: {t['name']}\n"
            f"Type: {t['type']}\n"
            f"Content:\n{t['template']}"
        )
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": "marketing_templates.json",
                    "name": t["name"],
                    "type": t["type"],
                },
            )
        )
    
    return docs

def load_all_documents() -> List[Document]:
    """Load every sample-data file and return a flat list of Documents."""
    
    return load_venues() + load_past_events() + load_marketing_templates()
