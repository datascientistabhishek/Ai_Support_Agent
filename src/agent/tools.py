"""Tools for the AI Support Agent."""
from typing import Dict, Any, List
from langchain.schema import AIMessage
from src.agent.state import AgentState
from src.rag.chatbot import rag_chatbot
from src.rag.document_loader import document_loader
from src.rag.vector_store import vector_store
from src.llm.factory import get_llm
from config.prompts import GENERAL_CHAT_PROMPT
from loguru import logger


class RAGTool:
    """Tool for RAG-based question answering."""
    
    def __init__(self):
        """Initialize RAG tool."""
        self.chatbot = rag_chatbot
        self.chat_tool = None  # Will be set after initialization
        logger.info("RAG Tool initialized")
    
    def run(self, state: AgentState) -> AgentState:
        """
        Run RAG query. If no relevant documents found, fall back to chat.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated agent state
        """
        logger.info("Executing RAG Tool")
        
        try:
            # First, try to get relevant documents
            from src.rag.retriever import retriever
            docs = retriever.retriever.get_relevant_documents(state["input"])
            
            # Check if we have relevant documents
            # If no docs or relevance is too low, use chat tool instead
            if not docs:
                logger.info("No relevant documents found - falling back to Chat Tool")
                return self._fallback_to_chat(state)
            
            # Query the RAG chatbot with session_id for conversation memory
            result = self.chatbot.query(
                question=state["input"],
                return_sources=True,
                session_id=state.get("session_id")  # Pass session_id for memory
            )
            
            # Check if RAG gave a non-answer (like "I don't have enough information")
            answer = result["answer"].lower()
            no_answer_indicators = [
                "don't have enough information",
                "couldn't find any relevant information",
                "no relevant information",
                "can't find",
                "not found in",
                "no information about"
            ]
            
            if any(indicator in answer for indicator in no_answer_indicators):
                logger.info("RAG returned no answer - falling back to Chat Tool")
                return self._fallback_to_chat(state)
            
            # Update state with RAG response
            state["output"] = result["answer"]
            state["context_documents"] = result.get("sources", [])
            state["messages"].append(AIMessage(content=result["answer"]))
            state["next_step"] = "END"
            
            logger.info("RAG Tool executed successfully")
            
        except Exception as e:
            logger.error(f"Error in RAG Tool: {e}")
            state["error"] = str(e)
            state["output"] = "I'm sorry, I encountered an error retrieving information."
            state["next_step"] = "END"
        
        return state
    
    def _fallback_to_chat(self, state: AgentState) -> AgentState:
        """
        Fallback to chat tool when no relevant documents found.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated agent state with chat response
        """
        logger.info("Using Chat Tool as fallback")
        
        try:
            llm = get_llm()
            
            # Format chat history
            chat_history = ""
            for msg in state["messages"][:-1]:  # Exclude current message
                role = "User" if msg.type == "human" else "Assistant"
                chat_history += f"{role}: {msg.content}\n"
            
            # Create prompt
            from config.prompts import GENERAL_CHAT_PROMPT
            prompt = GENERAL_CHAT_PROMPT.format(
                chat_history=chat_history,
                question=state["input"]
            )
            
            # Generate response
            response = llm.invoke(prompt)
            
            # Extract content from response
            response_text = response.content if hasattr(response, 'content') else str(response)
            
            # Update state
            state["output"] = response_text
            state["messages"].append(AIMessage(content=response_text))
            state["next_step"] = "END"
            
            logger.info("Chat Tool fallback executed successfully")
            
        except Exception as e:
            logger.error(f"Error in Chat Tool fallback: {e}")
            state["error"] = str(e)
            state["output"] = "I'm sorry, I encountered an error."
            state["next_step"] = "END"
        
        return state


class GeneralChatTool:
    """Tool for general conversation."""
    
    def __init__(self):
        """Initialize general chat tool."""
        self.llm = get_llm()
        logger.info("General Chat Tool initialized")
    
    def run(self, state: AgentState) -> AgentState:
        """
        Run general chat.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated agent state
        """
        logger.info("Executing General Chat Tool")
        
        try:
            # Format chat history
            chat_history = ""
            for msg in state["messages"][:-1]:  # Exclude current message
                role = "User" if msg.type == "human" else "Assistant"
                chat_history += f"{role}: {msg.content}\n"
            
            # Create prompt
            prompt = GENERAL_CHAT_PROMPT.format(
                chat_history=chat_history,
                question=state["input"]
            )
            
            # Generate response
            response = self.llm.invoke(prompt)
            
            # Extract content from response
            response_text = response.content if hasattr(response, 'content') else str(response)
            
            # Update state
            state["output"] = response_text
            state["messages"].append(AIMessage(content=response_text))
            state["next_step"] = "END"
            
            logger.info("General Chat Tool executed successfully")
            
        except Exception as e:
            logger.error(f"Error in General Chat Tool: {e}")
            state["error"] = str(e)
            state["output"] = "I'm sorry, I encountered an error."
            state["next_step"] = "END"
        
        return state


class DocumentTool:
    """Tool for document management operations."""
    
    def __init__(self):
        """Initialize document tool."""
        self.document_loader = document_loader
        self.vector_store = vector_store
        logger.info("Document Tool initialized")
    
    def run(self, state: AgentState) -> AgentState:
        """
        Handle document operations.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated agent state
        """
        logger.info("Executing Document Tool")
        
        try:
            user_input = state["input"].lower()
            
            # Check what operation is requested
            if "status" in user_input or "how many" in user_input or "count" in user_input:
                count = self.vector_store.get_collection_count()
                response = f"The knowledge base currently contains {count} document chunks."
            
            elif "list" in user_input:
                count = self.vector_store.get_collection_count()
                response = f"I have {count} document chunks in the knowledge base. You can upload more documents through the web interface."
            
            else:
                response = "To upload documents, please use the document upload feature in the web interface. Supported formats: PDF, DOCX, TXT."
            
            # Update state
            state["output"] = response
            state["messages"].append(AIMessage(content=response))
            state["next_step"] = "END"
            
            logger.info("Document Tool executed successfully")
            
        except Exception as e:
            logger.error(f"Error in Document Tool: {e}")
            state["error"] = str(e)
            state["output"] = "I'm sorry, I encountered an error with document operations."
            state["next_step"] = "END"
        
        return state


# Tool registry
TOOLS = {
    "RAG_TOOL": RAGTool(),
    "GENERAL_CHAT": GeneralChatTool(),
    "DOCUMENT_TOOL": DocumentTool()
}


def get_tool(tool_name: str):
    """
    Get tool by name.
    
    Args:
        tool_name: Name of the tool
        
    Returns:
        Tool instance
    """
    return TOOLS.get(tool_name)
