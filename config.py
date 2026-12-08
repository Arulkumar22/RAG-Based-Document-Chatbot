from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent

class Settings(BaseSettings):
    # All vector storage and embedding computation run locally.
    chroma_persist_directory: str = str(BASE_DIR / "chroma_db")
    chroma_collection_name: str = "document-knowledge-base"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    ollama_model: str = "llama3.2"
    ollama_base_url: str = "http://localhost:11434"
    max_upload_mb: int = 20
    top_k: int = 15
    rerank_top_n: int = 5

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

@lru_cache
def get_settings() -> Settings:
    return Settings()
