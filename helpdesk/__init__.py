"""Local TF-IDF college helpdesk assistant (fictional OVIT knowledge base)."""

from .config import CATEGORIES, DEFAULT_CONFIG, DEFAULT_THRESHOLD
from .knowledge_base import KnowledgeBaseError, load_knowledge_base, validate_knowledge_base
from .preprocessing import TextPreprocessor
from .retriever import CONFIGS, HelpdeskRetriever

__all__ = [
    "CATEGORIES",
    "DEFAULT_CONFIG",
    "DEFAULT_THRESHOLD",
    "KnowledgeBaseError",
    "load_knowledge_base",
    "validate_knowledge_base",
    "TextPreprocessor",
    "CONFIGS",
    "HelpdeskRetriever",
]
