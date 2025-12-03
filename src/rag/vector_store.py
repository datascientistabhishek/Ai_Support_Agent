"""Vector store implementation using ChromaDB."""
from typing import List, Optional, Dict, Any
from pathlib import Path
from langchain.schema import Document
from langchain.vectorstores import Chroma
from langchain.embeddings.base import Embeddings
from src.rag.embeddings import get_embeddings
from config.settings import settings
from loguru import logger


class VectorStore:
    """ChromaDB vector store wrapper."""
    
    def __init__(
        self,
        collection_name: Optional[str] = None,
        persist_directory: Optional[Path] = None,
        embeddings: Optional[Embeddings] = None
    ):
        """
        Initialize vector store.
        
        Args:
            collection_name: Name of the collection
            persist_directory: Directory to persist data
            embeddings: Embeddings model
        """
        self.collection_name = collection_name or settings.COLLECTION_NAME
        self.persist_directory = str(
            persist_directory or settings.CHROMA_PERSIST_DIRECTORY
        )
        self.embeddings = embeddings or get_embeddings()
        
        logger.info(
            f"Initializing vector store: {self.collection_name} "
            f"at {self.persist_directory}"
        )
        
        self._vectorstore = None
    
    @property
    def vectorstore(self) -> Chroma:
        """Get or create vector store instance."""
        if self._vectorstore is None:
            try:
                self._vectorstore = Chroma(
                    collection_name=self.collection_name,
                    embedding_function=self.embeddings,
                    persist_directory=self.persist_directory
                )
                logger.info("Vector store loaded successfully")
            except Exception as e:
                logger.error(f"Error loading vector store: {e}")
                raise
        return self._vectorstore
    
    def add_documents(
        self,
        documents: List[Document],
        batch_size: int = 100
    ) -> List[str]:
        """
        Add documents to vector store.
        
        Args:
            documents: List of Document objects
            batch_size: Number of documents to process at once
            
        Returns:
            List of document IDs
        """
        if not documents:
            logger.warning("No documents to add")
            return []
        
        logger.info(f"Adding {len(documents)} documents to vector store")
        
        try:
            # Process in batches to avoid memory issues
            all_ids = []
            for i in range(0, len(documents), batch_size):
                batch = documents[i:i + batch_size]
                ids = self.vectorstore.add_documents(batch)
                all_ids.extend(ids)
                logger.debug(f"Added batch {i//batch_size + 1}: {len(batch)} documents")
            
            # Persist changes
            self.vectorstore.persist()
            logger.info(f"Successfully added {len(all_ids)} documents")
            
            return all_ids
        
        except Exception as e:
            logger.error(f"Error adding documents: {e}")
            raise
    
    def similarity_search(
        self,
        query: str,
        k: int = 4,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """
        Search for similar documents.
        
        Args:
            query: Search query
            k: Number of results to return
            filter: Metadata filter
            
        Returns:
            List of similar Document objects
        """
        logger.debug(f"Searching for: {query[:100]}... (k={k})")
        
        try:
            results = self.vectorstore.similarity_search(
                query=query,
                k=k,
                filter=filter
            )
            logger.debug(f"Found {len(results)} results")
            return results
        
        except Exception as e:
            logger.error(f"Error during similarity search: {e}")
            raise
    
    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[tuple[Document, float]]:
        """
        Search for similar documents with relevance scores.
        
        Args:
            query: Search query
            k: Number of results to return
            filter: Metadata filter
            
        Returns:
            List of (Document, score) tuples
        """
        logger.debug(f"Searching with scores for: {query[:100]}... (k={k})")
        
        try:
            results = self.vectorstore.similarity_search_with_score(
                query=query,
                k=k,
                filter=filter
            )
            logger.debug(f"Found {len(results)} results")
            return results
        
        except Exception as e:
            logger.error(f"Error during similarity search: {e}")
            raise
    
    def delete_collection(self):
        """Delete the entire collection."""
        logger.warning(f"Deleting collection: {self.collection_name}")
        try:
            self.vectorstore.delete_collection()
            self._vectorstore = None
            logger.info("Collection deleted successfully")
        except Exception as e:
            logger.error(f"Error deleting collection: {e}")
            raise
    
    def get_collection_count(self) -> int:
        """
        Get number of documents in collection.
        
        Returns:
            Document count
        """
        try:
            count = self.vectorstore._collection.count()
            logger.debug(f"Collection count: {count}")
            return count
        except Exception as e:
            logger.error(f"Error getting collection count: {e}")
            return 0


# Global vector store instance
vector_store = VectorStore()
