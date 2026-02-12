import httpx
from bs4 import BeautifulSoup
from langchain_core.tools import tool
from typing import Dict, List

@tool
def scrape_webpage(url: str) -> str:
    """Fetch a webpage and return its main text content (cleaned of HTML tags).

    Args:
        url: The full URL to scrape.
    """
    try:
        headers: Dict[str, str] = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        }
        response: httpx.Response = httpx.get(url, headers=headers, timeout=15, follow_redirects=True)
        response.raise_for_status()

        soup: BeautifulSoup = BeautifulSoup(response.text, "html.parser")

        # Remove script, style, nav, and footer elements
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()

        text: str = soup.get_text(separator="\n", strip=True)

        # Collapse excessive blank lines
        lines: List[str] = [line for line in text.splitlines() if line.strip()]
        cleaned: str = "\n".join(lines)

        # Truncate to avoid overwhelming the LLM context
        max_chars: int = 8000
        if len(cleaned) > max_chars:
            cleaned = cleaned[:max_chars] + "\n\n[... truncated]"

        return cleaned

    except httpx.HTTPStatusError as e:
        return f"HTTP error {e.response.status_code} when fetching {url}"
    except Exception as e:
        return f"Error scraping {url}: {e}"
