"""Document loader for various file formats."""
from pathlib import Path
from typing import List, Optional
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    DirectoryLoader
)
from config.settings import settings
from loguru import logger


class DocumentLoader:
    """Load and process documents from various sources."""
    
    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None
    ):
        """
        Initialize document loader.
        
        Args:
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
        """
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        logger.info(
            f"Document loader initialized with chunk_size={self.chunk_size}, "
            f"chunk_overlap={self.chunk_overlap}"
        )
    
    def load_file(self, file_path: Path) -> List[Document]:
        """
        Load a single file.
        
        Args:
            file_path: Path to file
            
        Returns:
            List of Document objects
        """
        logger.info(f"Loading file: {file_path}")
        
        try:
            suffix = file_path.suffix.lower()
            
            if suffix == ".pdf":
                loader = PyPDFLoader(str(file_path))
            elif suffix in [".docx", ".doc"]:
                loader = Docx2txtLoader(str(file_path))
            elif suffix == ".txt":
                loader = TextLoader(str(file_path), encoding="utf-8")
            else:
                logger.warning(f"Unsupported file format: {suffix}")
                return []
            
            documents = loader.load()
            logger.info(f"Loaded {len(documents)} pages/sections from {file_path.name}")
            
            return documents
        
        except Exception as e:
            logger.error(f"Error loading file {file_path}: {e}")
            return []
    
    def load_directory(
        self,
        directory_path: Optional[Path] = None,
        glob_pattern: str = "**/*"
    ) -> List[Document]:
        """
        Load all documents from a directory.
        
        Args:
            directory_path: Path to directory
            glob_pattern: File pattern to match
            
        Returns:
            List of Document objects
        """
        directory_path = directory_path or settings.DOCUMENTS_DIR
        logger.info(f"Loading documents from directory: {directory_path}")
        
        all_documents = []
        
        # Supported file extensions
        extensions = ["*.pdf", "*.docx", "*.doc", "*.txt"]
        
        for ext in extensions:
            pattern = str(directory_path / ext)
            files = list(directory_path.glob(ext))
            
            for file_path in files:
                documents = self.load_file(file_path)
                all_documents.extend(documents)
        
        logger.info(f"Total documents loaded: {len(all_documents)}")
        return all_documents
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into chunks.
        
        Args:
            documents: List of Document objects
            
        Returns:
            List of chunked Document objects
        """
        logger.info(f"Splitting {len(documents)} documents into chunks")
        
        try:
            chunks = self.text_splitter.split_documents(documents)
            logger.info(f"Created {len(chunks)} chunks")
            return chunks
        except Exception as e:
            logger.error(f"Error splitting documents: {e}")
            raise
    
    def load_and_split(
        self,
        file_path: Optional[Path] = None,
        directory_path: Optional[Path] = None
    ) -> List[Document]:
        """
        Load and split documents in one step.
        
        Args:
            file_path: Single file to load
            directory_path: Directory to load from
            
        Returns:
            List of chunked Document objects
        """
        if file_path:
            documents = self.load_file(file_path)
        elif directory_path:
            documents = self.load_directory(directory_path)
        else:
            documents = self.load_directory()
        
        if not documents:
            logger.warning("No documents loaded")
            return []
        
        return self.split_documents(documents)


# Global document loader instance
document_loader = DocumentLoader()
