"""Conversation memory management."""
from typing import List, Dict, Any, Optional
from datetime import datetime
from loguru import logger


class ConversationMemory:
    """Stores and manages conversation history."""
    
    def __init__(self, max_messages: int = 20):
        """
        Initialize conversation memory.
        
        Args:
            max_messages: Maximum number of messages to keep
        """
        self.conversations: Dict[str, List[Dict[str, Any]]] = {}
        self.max_messages = max_messages
        logger.info(f"ConversationMemory initialized (max {max_messages} messages)")
    
    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        sources: Optional[List[Dict]] = None
    ) -> None:
        """
        Add a message to conversation history.
        
        Args:
            session_id: Session identifier
            role: "user" or "assistant"
            content: Message content
            sources: Optional source documents
        """
        if session_id not in self.conversations:
            self.conversations[session_id] = []
        
        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
            "sources": sources or []
        }
        
        self.conversations[session_id].append(message)
        
        # Keep only recent messages
        if len(self.conversations[session_id]) > self.max_messages:
            self.conversations[session_id] = self.conversations[session_id][-self.max_messages:]
        
        logger.debug(f"Message added to session {session_id}")
    
    def get_history(self, session_id: str) -> List[Dict[str, Any]]:
        """
        Get conversation history for a session.
        
        Args:
            session_id: Session identifier
            
        Returns:
            List of messages
        """
        return self.conversations.get(session_id, [])
    
    def get_context_string(self, session_id: str, max_turns: int = 5) -> str:
        """
        Get conversation context as a string for LLM.
        
        Args:
            session_id: Session identifier
            max_turns: Maximum number of conversation turns to include
            
        Returns:
            Formatted conversation context
        """
        history = self.get_history(session_id)
        
        if not history:
            return ""
        
        # Get recent turns (limit to last N turns)
        recent_history = history[-(max_turns * 2):]  # Each turn = 2 messages (Q&A)
        
        context_lines = ["Recent conversation history:"]
        for msg in recent_history:
            role = "User" if msg["role"] == "user" else "Assistant"
            context_lines.append(f"{role}: {msg['content'][:200]}")
        
        return "\n".join(context_lines)
    
    def clear_history(self, session_id: str) -> None:
        """
        Clear history for a session.
        
        Args:
            session_id: Session identifier
        """
        if session_id in self.conversations:
            del self.conversations[session_id]
            logger.info(f"History cleared for session {session_id}")
    
    def clear_all(self) -> None:
        """Clear all conversation histories."""
        self.conversations.clear()
        logger.info("All conversation histories cleared")


# Global memory instance
conversation_memory = ConversationMemory()
