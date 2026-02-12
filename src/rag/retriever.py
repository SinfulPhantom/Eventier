from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from src.config import CHROMA_DIR, EMBEDDING_MODEL, OPENAI_API_KEY
from src.rag.loader import load_all_documents


_COLLECTION_NAME: str = "eventier_data"


def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=EMBEDDING_MODEL, openai_api_key=OPENAI_API_KEY)

def build_vector_store(force_rebuild: bool = False) -> Chroma:
    """Build (or load) the ChromaDB vector store from sample data.

    Args:
        force_rebuild: If True, re-ingest documents even if the store already exists.
    """
    
    embeddings: OpenAIEmbeddings = get_embeddings()
    store: Chroma = Chroma(
        collection_name=_COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )

    # Only ingest if the collection is empty or a rebuild is requested
    if force_rebuild or store._collection.count() == 0:
        docs = load_all_documents()
        store.add_documents(docs)

    return store

def get_retriever(k: int = 5, force_rebuild: bool = False):
    """Return a LangChain retriever backed by the ChromaDB store."""

    store: Chroma = build_vector_store(force_rebuild=force_rebuild)
    return store.as_retriever(search_kwargs={"k": k})
