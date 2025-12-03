"""Simple keyword-based router for intent detection."""
from typing import Dict, Any
from src.agent.state import AgentState
from loguru import logger


class IntentRouter:
    """Routes user queries using simple keyword matching."""
    
    def __init__(self):
        """Initialize intent router."""
        logger.info("Keyword-based router initialized")
    
    def route(self, state: AgentState) -> str:
        """
        Route based on keywords in user input.
        
        Args:
            state: Current agent state
            
        Returns:
            Tool name: RAG_TOOL, GENERAL_CHAT, or DOCUMENT_TOOL
        """
        user_input = state["input"].lower()
        
        logger.info(f"Routing query: {user_input[:100]}...")
        
        # Route to DOCUMENT_TOOL only for explicit upload/delete ACTIONS
        # Use word boundaries to avoid matching "uploaded" as "upload"
        import re
        if re.search(r'\b(upload|add file|delete file|remove file)\b', user_input):
            # Additional check: not asking about already uploaded documents
            if not any(word in user_input for word in ["uploaded", "my pdf", "my document", "the document", "the pdf"]):
                logger.info("Routed to: DOCUMENT_TOOL")
                return "DOCUMENT_TOOL"
        
        # Route to GENERAL_CHAT for greetings/casual conversation only
        greeting_keywords = ["hello", "hi ", "hey ", "how are you", "good morning", 
                            "good afternoon", "thanks", "thank you"]
        if any(keyword in user_input for keyword in greeting_keywords):
            logger.info("Routed to: GENERAL_CHAT")
            return "GENERAL_CHAT"
        
        # Default: Route everything else to RAG_TOOL
        # This includes questions about documents, PDFs, concepts, etc.
        logger.info("Routed to: RAG_TOOL (default for all questions)")
        return "RAG_TOOL"


# Global router instance
intent_router = IntentRouter()
