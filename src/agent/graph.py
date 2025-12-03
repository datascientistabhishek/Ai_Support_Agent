"""LangGraph implementation for AI Support Agent."""
from typing import Literal, Dict, Any
from langgraph.graph import StateGraph, END
from src.agent.state import AgentState, create_initial_state
from src.agent.router import intent_router
from src.agent.tools import get_tool
from config.settings import settings
from loguru import logger


class AIAgent:
    """AI Support Agent orchestrated by LangGraph."""
    
    def __init__(self):
        """Initialize AI Agent."""
        self.graph = self._build_graph()
        logger.info("AI Agent initialized with LangGraph")
    
    def _router_node(self, state: AgentState) -> AgentState:
        """
        Router node - determines which tool to use.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with routing decision
        """
        logger.info("Executing router node")
        
        # Determine routing
        next_step = intent_router.route(state)
        state["next_step"] = next_step
        
        return state
    
    def _tool_node(self, state: AgentState) -> AgentState:
        """
        Tool execution node.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state after tool execution
        """
        tool_name = state["next_step"]
        logger.info(f"Executing tool node: {tool_name}")
        
        # Get and execute tool
        tool = get_tool(tool_name)
        if tool:
            state = tool.run(state)
        else:
            logger.error(f"Tool not found: {tool_name}")
            state["error"] = f"Tool {tool_name} not found"
            state["output"] = "I'm sorry, I encountered an error processing your request."
            state["next_step"] = "END"
        
        # Increment iteration counter
        state["iteration_count"] = state.get("iteration_count", 0) + 1
        
        return state
    
    def _should_continue(self, state: AgentState) -> Literal["tools", "end"]:
        """
        Conditional edge - determines if we should continue or end.
        
        Args:
            state: Current agent state
            
        Returns:
            Next node name
        """
        # Check iteration limit
        if state.get("iteration_count", 0) >= settings.AGENT_MAX_ITERATIONS:
            logger.warning("Max iterations reached")
            return "end"
        
        # Check if we have an output (means we're done)
        if state.get("output") is not None:
            return "end"
        
        # Check for errors
        if state.get("error") is not None:
            return "end"
        
        # Continue to tool execution
        return "tools"
    
    def _build_graph(self) -> StateGraph:
        """
        Build the LangGraph workflow.
        
        Returns:
            Compiled StateGraph
        """
        logger.info("Building LangGraph workflow")
        
        # Create graph
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("router", self._router_node)
        workflow.add_node("tools", self._tool_node)
        
        # Set entry point
        workflow.set_entry_point("router")
        
        # Add conditional edge from router
        workflow.add_conditional_edges(
            "router",
            self._should_continue,
            {
                "tools": "tools",
                "end": END
            }
        )
        
        # Add edge from tools to end
        workflow.add_edge("tools", END)
        
        # Compile graph
        compiled_graph = workflow.compile()
        logger.info("LangGraph workflow built successfully")
        
        return compiled_graph
    
    def run(self, user_input: str, session_id: str = None) -> Dict[str, Any]:
        """
        Run the agent with user input.
        
        Args:
            user_input: User's message
            session_id: Optional session identifier
            
        Returns:
            Agent response
        """
        logger.info(f"Running agent with input: {user_input[:100]}...")
        
        try:
            # Create initial state
            initial_state = create_initial_state(user_input, session_id)
            
            # Run graph
            result = self.graph.invoke(initial_state)
            
            # Extract response
            response = {
                "output": result.get("output", "I'm sorry, I couldn't process that."),
                "sources": result.get("context_documents"),
                "error": result.get("error")
            }
            
            logger.info("Agent execution completed")
            return response
        
        except Exception as e:
            logger.error(f"Error running agent: {e}")
            return {
                "output": "I'm sorry, I encountered an error processing your request.",
                "error": str(e)
            }
    
    async def arun(self, user_input: str, session_id: str = None) -> Dict[str, Any]:
        """
        Asynchronously run the agent.
        
        Args:
            user_input: User's message
            session_id: Optional session identifier
            
        Returns:
            Agent response
        """
        logger.info(f"Async running agent with input: {user_input[:100]}...")
        
        try:
            # Create initial state
            initial_state = create_initial_state(user_input, session_id)
            
            # Run graph asynchronously
            result = await self.graph.ainvoke(initial_state)
            
            # Extract response
            response = {
                "output": result.get("output", "I'm sorry, I couldn't process that."),
                "sources": result.get("context_documents"),
                "error": result.get("error")
            }
            
            logger.info("Async agent execution completed")
            return response
        
        except Exception as e:
            logger.error(f"Error running agent: {e}")
            return {
                "output": "I'm sorry, I encountered an error processing your request.",
                "error": str(e)
            }


# Global agent instance
ai_agent = AIAgent()
