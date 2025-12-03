"""Streamlit web interface for AI Support Agent."""
import streamlit as st
import requests
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config.settings import settings


# API configuration
# Use localhost instead of 0.0.0.0 for client connections
API_HOST = "localhost" if settings.API_HOST == "0.0.0.0" else settings.API_HOST
API_URL = f"http://{API_HOST}:{settings.API_PORT}/api"


def init_session_state():
    """Initialize Streamlit session state."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "session_id" not in st.session_state:
        import uuid
        st.session_state.session_id = str(uuid.uuid4())


def check_api_health():
    """Check if API is available."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        return response.status_code == 200
    except:
        return False


def send_message(message: str):
    """Send message to API."""
    try:
        response = requests.post(
            f"{API_URL}/chat",
            json={
                "message": message,
                "session_id": st.session_state.session_id
            },
            timeout=30
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"Error communicating with API: {str(e)}")
        return None


def upload_document(file):
    """Upload document to API."""
    try:
        files = {"file": (file.name, file, file.type)}
        response = requests.post(
            f"{API_URL}/documents/upload",
            files=files,
            timeout=60
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"Error uploading document: {str(e)}")
        return None


def get_stats():
    """Get system statistics."""
    try:
        response = requests.get(f"{API_URL}/stats", timeout=5)
        response.raise_for_status()
        return response.json()
    except:
        return None


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="AI Support Agent",
        page_icon="🤖",
        layout="wide"
    )
    
    # Initialize session state
    init_session_state()
    
    # Sidebar
    with st.sidebar:
        st.title("🤖 AI Support Agent")
        st.markdown("---")
        
        # Health check
        if check_api_health():
            st.success("✅ API Connected")
        else:
            st.error("❌ API Not Available")
            st.info("Please start the API server:\n```python src/api/main.py```")
            return
        
        # Statistics
        stats = get_stats()
        if stats:
            st.subheader("📊 Statistics")
            st.metric("Documents in KB", stats["total_documents"])
            st.caption(f"**LLM:** {stats['llm_model']}")
            st.caption(f"**Embeddings:** {stats['embedding_model']}")
        
        st.markdown("---")
        
        # Document upload
        st.subheader("📄 Upload Document")
        uploaded_file = st.file_uploader(
            "Upload PDF, DOCX, or TXT",
            type=["pdf", "docx", "doc", "txt"],
            help="Upload documents to add to the knowledge base"
        )
        
        if uploaded_file:
            if st.button("Process Document"):
                with st.spinner("Processing document..."):
                    result = upload_document(uploaded_file)
                    if result:
                        st.success(f"✅ {result['message']}")
                        st.info(f"Added {result['chunks_added']} chunks to knowledge base")
                        st.rerun()
        
        st.markdown("---")
        
        # Clear chat
        if st.button("🗑️ Clear Chat History"):
            st.session_state.messages = []
            try:
                requests.post(f"{API_URL}/chat/clear")
            except:
                pass
            st.rerun()
        
        st.markdown("---")
        
        # Info
        with st.expander("ℹ️ About"):
            st.markdown("""
            **AI Support Agent**
            
            A RAG-based chatbot integrated with LangGraph agent orchestration.
            
            **Features:**
            - RAG (Retrieval Augmented Generation)
            - Multi-agent routing
            - Document upload & processing
            - Conversation memory
            
            **Tech Stack:**
            - LangChain & LangGraph
            - Groq API (Cloud LLM)
            - ChromaDB (Vector Store)
            - FastAPI & Streamlit
            """)
    
    # Main chat interface
    st.title("💬 Chat with AI Support Agent")
    st.markdown("Ask questions about your documents or have a general conversation!")
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Display sources if available
            if "sources" in message and message["sources"]:
                with st.expander("📚 Sources"):
                    for i, source in enumerate(message["sources"], 1):
                        st.markdown(f"**Source {i}:**")
                        st.caption(source.get("content", "")[:300] + "...")
                        if "metadata" in source:
                            st.json(source["metadata"])
    
    # Chat input
    if prompt := st.chat_input("Type your message here..."):
        # Add user message to chat
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get AI response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response_data = send_message(prompt)
                
                if response_data:
                    response_text = response_data.get("response", "Sorry, I couldn't process that.")
                    st.markdown(response_text)
                    
                    # Display sources if available
                    sources = response_data.get("sources")
                    if sources:
                        with st.expander("📚 Sources"):
                            for i, source in enumerate(sources, 1):
                                st.markdown(f"**Source {i}:**")
                                st.caption(source.get("content", "")[:300] + "...")
                                if "metadata" in source:
                                    st.json(source["metadata"])
                    
                    # Add to chat history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": response_text,
                        "sources": sources
                    })
                else:
                    st.error("Failed to get response from AI.")
    
    # Examples
    if not st.session_state.messages:
        st.markdown("### 💡 Example Questions:")
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("📖 Ask about uploaded documents"):
                st.session_state.example = "What information do you have in your knowledge base?"
                st.rerun()
        
        with col2:
            if st.button("👋 Start a general conversation"):
                st.session_state.example = "Hello! How can you help me today?"
                st.rerun()


if __name__ == "__main__":
    main()
