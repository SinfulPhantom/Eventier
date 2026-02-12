import os
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables from .env at the project root
load_dotenv()

# API Keys
OPENAI_API_KEY: str = os.environ.get("OPENAI_API_KEY", "")
TAVILY_API_KEY: str = os.environ.get("TAVILY_API_KEY", "")

# Paths
DATA_DIR: Path = Path("data")
OUTPUT_DIR: Path = Path("output")
CHROMA_DIR: Path = Path("chroma_db")

# Model settings
LLM_MODEL: str = os.environ.get("LLM_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL: str = os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small")

# Ensure output directory exists
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
