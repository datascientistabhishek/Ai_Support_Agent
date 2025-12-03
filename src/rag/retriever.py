"""Retriever for RAG system."""
from typing import List, Optional
from langchain.schema import Document
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
from src.rag.vector_store import vector_store
from src.llm.factory import get_llm
from config.settings import settings
from loguru import logger


class Retriever:
    """Retriever for fetching relevant documents."""
    
    def __init__(
        self,
        vector_store_instance=None,
        top_k: Optional[int] = None,
        use_compression: bool = False
    ):
        """
        Initialize retriever.
        
        Args:
            vector_store_instance: Vector store to use
            top_k: Number of documents to retrieve
            use_compression: Whether to use contextual compression
        """
        self.vector_store = vector_store_instance or vector_store
        self.top_k = top_k or settings.TOP_K_RETRIEVAL
        self.use_compression = use_compression
        
        logger.info(f"Initializing retriever with top_k={self.top_k}")
        
        self._retriever = None
    
    @property
    def retriever(self):
        """Get or create retriever instance."""
        if self._retriever is None:
            base_retriever = self.vector_store.vectorstore.as_retriever(
                search_kwargs={"k": self.top_k}
            )
            
            if self.use_compression:
                # Use LLM to compress/filter retrieved documents
                llm = get_llm()
                compressor = LLMChainExtractor.from_llm(llm)
                self._retriever = ContextualCompressionRetriever(
                    base_compressor=compressor,
                    base_retriever=base_retriever
                )
                logger.info("Using contextual compression retriever")
            else:
                self._retriever = base_retriever
                logger.info("Using standard retriever")
        
        return self._retriever
    
    def get_relevant_documents(self, query: str) -> List[Document]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: Search query
            
        Returns:
            List of relevant Document objects
        """
        logger.debug(f"Retrieving documents for query: {query[:100]}...")
        
        try:
            documents = self.retriever.get_relevant_documents(query)
            logger.debug(f"Retrieved {len(documents)} documents")
            return documents
        except Exception as e:
            logger.error(f"Error retrieving documents: {e}")
            return []
    
    async def aget_relevant_documents(self, query: str) -> List[Document]:
        """
        Asynchronously retrieve relevant documents.
        
        Args:
            query: Search query
            
        Returns:
            List of relevant Document objects
        """
        logger.debug(f"Async retrieving documents for query: {query[:100]}...")
        
        try:
            documents = await self.retriever.aget_relevant_documents(query)
            logger.debug(f"Retrieved {len(documents)} documents")
            return documents
        except Exception as e:
            logger.error(f"Error retrieving documents: {e}")
            return []
    
    def get_relevant_documents_with_scores(
        self,
        query: str
    ) -> List[tuple[Document, float]]:
        """
        Retrieve documents with relevance scores.
        
        Args:
            query: Search query
            
        Returns:
            List of (Document, score) tuples
        """
        logger.debug(f"Retrieving documents with scores for: {query[:100]}...")
        
        try:
            results = self.vector_store.similarity_search_with_score(
                query=query,
                k=self.top_k
            )
            logger.debug(f"Retrieved {len(results)} documents with scores")
            return results
        except Exception as e:
            logger.error(f"Error retrieving documents: {e}")
            return []


# Global retriever instance
retriever = Retriever()
