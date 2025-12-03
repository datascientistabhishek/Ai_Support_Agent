"""Configuration package."""
from config.settings import settings
from config.prompts import RAG_SYSTEM_PROMPT, GENERAL_CHAT_PROMPT

__all__ = ["settings", "RAG_SYSTEM_PROMPT", "GENERAL_CHAT_PROMPT"]
