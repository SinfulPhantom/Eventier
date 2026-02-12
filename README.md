# Eventier - AI Event Planner

A multi-agent AI system that plans, finds venues, books, and markets events utilizing LangChain + LangGraph, with RAG for sample data, web search/scraping, and PDF report generation.

## Project Requirements

- **Come up with an event** - generate a full event concept with name, theme, type, audience, and dates
  - **Identify the reason for the event** - articulate the driving purpose behind the event
  - **Find a venue** near the desired location - search a venue database and the web, rank by fit
  - **Book the event** - simulate a realistic booking with cost, date, and confirmation details
  - **Market the event** - produce a strategy, channel plan, and ready-to-use copy for email, social, LinkedIn, and press
- **Search the web** - agents can query the web for trends, venues, and marketing insights
- **Scrape web results** - agents can fetch and extract content from web pages
- **Standardized output** - all agent outputs are parsed into Pydantic models for consistency
- **PDF report** - generate a formatted multi-page PDF with all event details

## Architecture

![Workflow](workflow_diagram.png)

## Setup

1. **Install dependencies** (requires [uv](https://docs.astral.sh/uv/)):
   ```bash
   uv sync
   ```

2. **Configure API keys** - create a `.env` file in the project root:
   ```
   OPENAI_API_KEY=sk-...
   TAVILY_API_KEY=tvly-...
   ```

## Project Structure

```
Eventier/
├── data/                  # Sample data for RAG (venues, events, templates)
├── src/
│   ├── config.py          # Environment config
│   ├── models/schemas.py  # Pydantic output schemas
│   ├── rag/               # Document loader + ChromaDB retriever
│   ├── tools/             # LangChain tools (search, scrape, venue, PDF)
│   ├── agents/            # Agent definitions (planner, venue, booking, marketing)
│   └── graph/             # LangGraph state + workflow orchestration
├── output/                # Generated PDF reports
├── eventier.ipynb         # Main interactive notebook
└── pyproject.toml         # Project configuration
```

## Tech Stack

- **Python 3.12** + **uv** for dependency management
- **LangChain** + **LangGraph** for agent orchestration
- **OpenAI GPT-4o** for LLM reasoning
- **ChromaDB** for vector storage (RAG)
- **Tavily** for web search
- **httpx + BeautifulSoup** for web scraping
- **fpdf2** for PDF generation
- **Pydantic** for structured output schemas