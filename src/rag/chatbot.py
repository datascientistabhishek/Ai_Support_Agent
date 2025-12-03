"""Simple RAG chatbot with direct retrieval and conversation memory."""
from typing import List, Dict, Any, Optional
from langchain.schema import Document
from langchain.prompts import PromptTemplate
from src.rag.retriever import retriever
from src.rag.memory import conversation_memory
from src.llm.factory import get_llm
from config.settings import settings
from loguru import logger


# RAG prompt template with conversation history
RAG_PROMPT = """You are a helpful AI assistant. Answer the user's question based on the context provided.

{conversation_context}

Context from documents:
{context}

User Question: {question}

Instructions:
- If the context contains relevant information, use it to answer the question accurately.
- If the context doesn't contain relevant information, say "I don't have enough information in the documents to answer this question."
- Be concise and direct in your response.
- Cite specific details from the context when applicable.
- Remember and refer to previous answers when relevant.

Answer:"""


class RAGChatbot:
    """Simple RAG chatbot using direct retrieval."""
    
    def __init__(self, retriever_instance=None, llm=None):
        """Initialize RAG chatbot."""
        self.retriever = retriever_instance or retriever.retriever
        self.llm = llm or get_llm()
        self.prompt_template = PromptTemplate(
            template=RAG_PROMPT,
            input_variables=["context", "question"]
        )
        logger.info("RAG Chatbot initialized (simple mode)")
    
    def query(
        self,
        question: str,
        return_sources: bool = True,
        session_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Query documents and generate answer with conversation memory.
        
        Args:
            question: User question
            return_sources: Whether to return source documents
            session_id: Optional session identifier for conversation memory
            
        Returns:
            Dictionary with answer and sources
        """
        logger.info(f"Processing query: {question[:100]}...")
        
        try:
            # Retrieve relevant documents
            docs = self.retriever.get_relevant_documents(question)
            
            if not docs:
                logger.warning("No documents retrieved")
                result = {
                    "answer": "I couldn't find any relevant information in the documents.",
                    "question": question,
                    "sources": []
                }
                # Store in memory even if no answer
                if session_id:
                    conversation_memory.add_message(session_id, "user", question)
                    conversation_memory.add_message(
                        session_id,
                        "assistant",
                        result["answer"]
                    )
                return result
            
            logger.info(f"Retrieved {len(docs)} documents")
            
            # Format context from documents
            context = "\n\n".join([
                f"Document {i+1}:\n{doc.page_content}" 
                for i, doc in enumerate(docs)
            ])
            
            # Get conversation context if session_id provided
            conversation_context = ""
            if session_id:
                conversation_context = conversation_memory.get_context_string(session_id)
            
            # Generate prompt with conversation history
            prompt = self.prompt_template.format(
                conversation_context=conversation_context,
                context=context,
                question=question
            )
            
            # Get LLM response
            response = self.llm.invoke(prompt)
            
            # Extract answer text
            answer = response.content if hasattr(response, 'content') else str(response)
            answer_text = answer.strip()
            
            # Store in memory
            if session_id:
                conversation_memory.add_message(session_id, "user", question)
            
            result = {
                "answer": answer_text,
                "question": question
            }
            
            # Add sources if requested
            sources = []
            if return_sources:
                for doc in docs:
                    source_info = {
                        "content": doc.page_content[:300],  # Preview
                        "metadata": doc.metadata
                    }
                    sources.append(source_info)
                result["sources"] = sources
            
            # Store assistant response in memory with sources
            if session_id:
                conversation_memory.add_message(
                    session_id,
                    "assistant",
                    answer_text,
                    sources=sources
                )
            
            logger.info("Query processed successfully")
            return result
        
        except Exception as e:
            logger.error(f"Error processing query: {e}", exc_info=True)
            return {
                "answer": f"Error processing question: {str(e)}",
                "question": question,
                "sources": []
            }
    
    def clear_memory(self, session_id: Optional[str] = None) -> None:
        """
        Clear conversation memory.
        
        Args:
            session_id: If provided, clear only that session. Otherwise clear all.
        """
        if session_id:
            conversation_memory.clear_history(session_id)
        else:
            conversation_memory.clear_all()
        logger.info("Memory cleared")


# Global chatbot instance
rag_chatbot = RAGChatbot()
