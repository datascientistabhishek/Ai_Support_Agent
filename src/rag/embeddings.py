"""Embedding models for vector representation."""
from typing import List, Optional
from langchain.embeddings.base import Embeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
from config.settings import settings
from loguru import logger


class EmbeddingModel:
    """Wrapper for embedding models."""
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        device: str = "cpu"
    ):
        """
        Initialize embedding model.
        
        Args:
            model_name: HuggingFace model name
            device: Device to run on ('cpu' or 'cuda')
        """
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self.device = device
        
        logger.info(f"Initializing embedding model: {self.model_name}")
        
        self._embeddings = None
    
    @property
    def embeddings(self) -> Embeddings:
        """Get or create embeddings instance."""
        if self._embeddings is None:
            self._embeddings = HuggingFaceEmbeddings(
                model_name=self.model_name,
                model_kwargs={"device": self.device},
                encode_kwargs={"normalize_embeddings": True}
            )
            logger.info("Embedding model loaded successfully")
        return self._embeddings
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Embed a list of documents.
        
        Args:
            texts: List of text documents
            
        Returns:
            List of embedding vectors
        """
        try:
            logger.debug(f"Embedding {len(texts)} documents")
            return self.embeddings.embed_documents(texts)
        except Exception as e:
            logger.error(f"Error embedding documents: {e}")
            raise
    
    def embed_query(self, text: str) -> List[float]:
        """
        Embed a query string.
        
        Args:
            text: Query text
            
        Returns:
            Embedding vector
        """
        try:
            logger.debug(f"Embedding query: {text[:100]}...")
            return self.embeddings.embed_query(text)
        except Exception as e:
            logger.error(f"Error embedding query: {e}")
            raise


# Global embedding model instance
embedding_model = EmbeddingModel()


def get_embeddings() -> Embeddings:
    """Get default embeddings instance."""
    return embedding_model.embeddings
