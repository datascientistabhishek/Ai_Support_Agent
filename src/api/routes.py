"""API routes."""
from fastapi import APIRouter, UploadFile, File, HTTPException
from pathlib import Path
import shutil
import uuid
from src.api.schemas import (
    ChatRequest,
    ChatResponse,
    RAGQueryRequest,
    RAGQueryResponse,
    DocumentUploadResponse,
    HealthResponse,
    StatsResponse
)
from src.agent.graph import ai_agent
from src.rag.chatbot import rag_chatbot
from src.rag.document_loader import document_loader
from src.rag.vector_store import vector_store
from config.settings import settings
from loguru import logger


router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """
    Main chat endpoint - routes through LangGraph agent.
    
    Args:
        request: Chat request with message
        
    Returns:
        Agent response
    """
    try:
        logger.info(f"Chat request: {request.message[:100]}...")
        
        # Generate session ID if not provided
        session_id = request.session_id or str(uuid.uuid4())
        
        # Run agent
        result = await ai_agent.arun(
            user_input=request.message,
            session_id=session_id
        )
        
        return ChatResponse(
            response=result["output"],
            sources=result.get("sources"),
            session_id=session_id,
            error=result.get("error")
        )
    
    except Exception as e:
        logger.error(f"Error in chat endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/rag/query", response_model=RAGQueryResponse)
async def rag_query(request: RAGQueryRequest) -> RAGQueryResponse:
    """
    Direct RAG query endpoint (bypasses agent routing).
    
    Args:
        request: RAG query request
        
    Returns:
        RAG response with sources
    """
    try:
        logger.info(f"RAG query: {request.query[:100]}...")
        
        result = rag_chatbot.query(
            question=request.query,
            return_sources=request.return_sources
        )
        
        return RAGQueryResponse(**result)
    
    except Exception as e:
        logger.error(f"Error in RAG query endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)) -> DocumentUploadResponse:
    """
    Upload a document and add to vector store.
    
    Args:
        file: Uploaded file
        
    Returns:
        Upload status
    """
    try:
        logger.info(f"Uploading document: {file.filename}")
        
        # Validate file extension
        allowed_extensions = [".pdf", ".docx", ".doc", ".txt"]
        file_ext = Path(file.filename).suffix.lower()
        
        if file_ext not in allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type. Allowed: {', '.join(allowed_extensions)}"
            )
        
        # Save file
        file_path = settings.DOCUMENTS_DIR / file.filename
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        logger.info(f"File saved: {file_path}")
        
        # Load and process document
        documents = document_loader.load_and_split(file_path=file_path)
        
        if not documents:
            raise HTTPException(
                status_code=500,
                detail="Failed to process document"
            )
        
        # Add to vector store
        ids = vector_store.add_documents(documents)
        
        logger.info(f"Document processed: {len(ids)} chunks added")
        
        return DocumentUploadResponse(
            message="Document uploaded and processed successfully",
            filename=file.filename,
            chunks_added=len(ids)
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error uploading document: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/documents")
async def list_documents():
    """List all uploaded documents."""
    try:
        documents_dir = settings.DOCUMENTS_DIR
        files = []
        
        for file_path in documents_dir.iterdir():
            if file_path.is_file():
                files.append({
                    "filename": file_path.name,
                    "size": file_path.stat().st_size,
                    "extension": file_path.suffix
                })
        
        return {"documents": files, "count": len(files)}
    
    except Exception as e:
        logger.error(f"Error listing documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/documents/{filename}")
async def delete_document(filename: str):
    """Delete a document (file only, not from vector store)."""
    try:
        file_path = settings.DOCUMENTS_DIR / filename
        
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="Document not found")
        
        file_path.unlink()
        logger.info(f"Deleted document: {filename}")
        
        return {"message": f"Document {filename} deleted successfully"}
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting document: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint."""
    try:
        # Check vector store
        doc_count = vector_store.get_collection_count()
        
        return HealthResponse(
            status="healthy",
            groq_connected=True,  # Using Groq API
            vector_store_count=doc_count
        )
    
    except Exception as e:
        logger.error(f"Error in health check: {e}")
        return HealthResponse(
            status="unhealthy",
            groq_connected=False,
            vector_store_count=0
        )


@router.get("/stats", response_model=StatsResponse)
async def get_stats() -> StatsResponse:
    """Get system statistics."""
    try:
        doc_count = vector_store.get_collection_count()
        
        return StatsResponse(
            total_documents=doc_count,
            embedding_model=settings.EMBEDDING_MODEL,
            llm_model=settings.GROQ_MODEL
        )
    
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat/clear")
async def clear_chat_history():
    """Clear conversation history."""
    try:
        rag_chatbot.clear_memory()
        return {"message": "Chat history cleared successfully"}
    
    except Exception as e:
        logger.error(f"Error clearing chat history: {e}")
        raise HTTPException(status_code=500, detail=str(e))
