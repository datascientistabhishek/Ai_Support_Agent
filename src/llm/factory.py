"""LLM factory - Groq only."""
from langchain_groq import ChatGroq
from config.settings import settings
from loguru import logger


def get_llm():
    """Get Groq LLM instance."""
    logger.info(f"Creating Groq LLM: {settings.GROQ_MODEL}")
    return ChatGroq(
        model=settings.GROQ_MODEL,
        groq_api_key=settings.GROQ_API_KEY,
        temperature=settings.LLM_TEMPERATURE,
        max_tokens=settings.LLM_MAX_TOKENS
    )


def get_chat_model():
    """Get Groq Chat Model (same as get_llm)."""
    return get_llm()
