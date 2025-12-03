"""Pydantic schemas for API."""
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Request model for chat endpoint."""
    message: str = Field(..., description="User message")
    session_id: Optional[str] = Field(None, description="Session ID for conversation tracking")


class ChatResponse(BaseModel):
    """Response model for chat endpoint."""
    response: str = Field(..., description="Agent response")
    sources: Optional[List[Dict[str, Any]]] = Field(None, description="Source documents (for RAG)")
    session_id: Optional[str] = Field(None, description="Session ID")
    error: Optional[str] = Field(None, description="Error message if any")


class RAGQueryRequest(BaseModel):
    """Request model for RAG query endpoint."""
    query: str = Field(..., description="Query text")
    return_sources: bool = Field(True, description="Whether to return source documents")


class RAGQueryResponse(BaseModel):
    """Response model for RAG query endpoint."""
    answer: str = Field(..., description="Answer to query")
    question: str = Field(..., description="Original question")
    sources: Optional[List[Dict[str, Any]]] = Field(None, description="Source documents")


class DocumentUploadResponse(BaseModel):
    """Response model for document upload."""
    message: str = Field(..., description="Status message")
    filename: str = Field(..., description="Uploaded filename")
    chunks_added: int = Field(..., description="Number of chunks added to vector store")


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str = Field(..., description="Service status")
    groq_connected: bool = Field(..., description="Groq API connection status")
    vector_store_count: int = Field(..., description="Number of documents in vector store")


class StatsResponse(BaseModel):
    """Response model for statistics."""
    total_documents: int = Field(..., description="Total documents in vector store")
    embedding_model: str = Field(..., description="Embedding model name")
    llm_model: str = Field(..., description="LLM model name")
