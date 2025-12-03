"""Agent state management."""
from typing import TypedDict, List, Dict, Any, Optional, Annotated
from langchain.schema import HumanMessage, AIMessage, BaseMessage
import operator


class AgentState(TypedDict):
    """
    State for the AI Support Agent.
    
    This defines the structure of the state that will be passed
    between nodes in the LangGraph.
    """
    # Messages in the conversation
    messages: Annotated[List[BaseMessage], operator.add]
    
    # Current user input
    input: str
    
    # Agent's response
    output: Optional[str]
    
    # Routing decision (which tool/node to use)
    next_step: Optional[str]
    
    # Retrieved documents (for RAG)
    context_documents: Optional[List[Dict[str, Any]]]
    
    # Conversation metadata
    session_id: Optional[str]
    
    # Error information
    error: Optional[str]
    
    # Iteration counter (to prevent infinite loops)
    iteration_count: int


def create_initial_state(
    user_input: str,
    session_id: Optional[str] = None
) -> AgentState:
    """
    Create initial agent state.
    
    Args:
        user_input: User's input message
        session_id: Optional session identifier
        
    Returns:
        Initial AgentState
    """
    return AgentState(
        messages=[HumanMessage(content=user_input)],
        input=user_input,
        output=None,
        next_step=None,
        context_documents=None,
        session_id=session_id,
        error=None,
        iteration_count=0
    )
