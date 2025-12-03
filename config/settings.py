"""Configuration settings for the AI Support Agent."""
import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Base paths
    BASE_DIR: Path = Path(__file__).parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    DOCUMENTS_DIR: Path = DATA_DIR / "documents"
    LOGS_DIR: Path = BASE_DIR / "logs"
    
    # LLM Configuration (Groq only - free API)
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "llama-3.3-70b-versatile"
    LLM_TEMPERATURE: float = 0.7
    LLM_MAX_TOKENS: int = 2048
    
    # Embedding Configuration
    EMBEDDING_PROVIDER: str = "huggingface"
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    # Vector Store Configuration
    VECTOR_STORE_TYPE: str = "chroma"
    CHROMA_PERSIST_DIRECTORY: Path = DATA_DIR / "chroma_db"
    COLLECTION_NAME: str = "documents"
    
    # RAG Configuration
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    TOP_K_RETRIEVAL: int = 4
    SIMILARITY_THRESHOLD: float = 0.7
    
    # API Configuration
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_TITLE: str = "AI Support Agent API"
    API_VERSION: str = "1.0.0"
    
    # Streamlit Configuration
    STREAMLIT_PORT: int = 8501
    
    # Logging Configuration
    LOG_LEVEL: str = "INFO"
    LOG_FILE: Optional[str] = None
    
    # Agent Configuration
    MAX_CONVERSATION_HISTORY: int = 10
    AGENT_MAX_ITERATIONS: int = 5
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore"
    )
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Create necessary directories
        self.DATA_DIR.mkdir(exist_ok=True)
        self.DOCUMENTS_DIR.mkdir(exist_ok=True)
        self.LOGS_DIR.mkdir(exist_ok=True)
        self.CHROMA_PERSIST_DIRECTORY.mkdir(parents=True, exist_ok=True)
        
        # Set log file path if not specified
        if self.LOG_FILE is None:
            self.LOG_FILE = str(self.LOGS_DIR / "app.log")


# Global settings instance
settings = Settings()
