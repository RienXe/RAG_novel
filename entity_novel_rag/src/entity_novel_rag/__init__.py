"""entity_novel_rag: an entity-aware, multi-level RAG system for Chinese novels."""

from .chapter_detector import RobustChapterDetector
from .models import EntityInfo, NovelMetadata, ScoreThresholds
from .qa import EntityAwareMultiNovelRAGWithQA, OllamaGenerator, QwenLocalGenerator
from .rag import EntityAwareMultiNovelRAG

__version__ = "0.1.0"

__all__ = [
    "EntityAwareMultiNovelRAG",
    "EntityAwareMultiNovelRAGWithQA",
    "QwenLocalGenerator",
    "OllamaGenerator",
    "EntityInfo",
    "NovelMetadata",
    "ScoreThresholds",
    "RobustChapterDetector",
]
