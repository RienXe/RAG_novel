"""Data models used throughout the entity-aware RAG pipeline."""

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class EntityInfo:
    """Store information about an entity."""

    name: str
    entity_type: str  # PERSON, ORG, LOC, etc.
    first_appearance: Dict  # novel_id, chapter, chunk
    mentions: List[Dict] = field(default_factory=list)  # All mentions across novels
    aliases: List[str] = field(default_factory=list)  # Alternative names/references
    relationships: Dict[str, float] = field(default_factory=dict)  # Related entities and strength


@dataclass
class NovelMetadata:
    """Metadata for each novel."""

    novel_id: str
    title: str
    author: str = "Unknown"
    genre: str = "Unknown"
    publication_year: Optional[int] = None
    total_chapters: int = 0
    file_path: str = ""
    file_hash: str = ""  # Detect file changes
    file_size: int = 0
    last_modified: str = ""
    processed_date: str = ""
    word_count: int = 0
    main_characters: List[str] = field(default_factory=list)
    chapter_detection_method: str = "standard"

    def to_dict(self):
        return asdict(self)


@dataclass
class ScoreThresholds:
    """Score thresholds for different query types."""

    exact_match: float = 0.85  # Need precise answer (e.g., "女儿叫什么名字")
    general_query: float = 0.70  # General information (e.g., "主角的性格")
    broad_research: float = 0.55  # Exploring related content (e.g., "描写战争")
    entity_tracking: float = 0.60  # Tracking characters (e.g., "叶文洁出现")
    relationship_query: float = 0.65  # Finding relationships (e.g., "谁和谁有关系")
    plot_analysis: float = 0.50  # Broad plot analysis (e.g., "故事发展")

    def get_threshold(self, query_type: str) -> float:
        """Get threshold for query type."""
        return getattr(self, query_type, self.general_query)

    def interpret_score(self, score: float) -> Tuple[str, str]:
        """Interpret a score and return (category, description)."""
        if score >= self.exact_match:
            return ("exact_match", "🎯 Highly relevant - Directly answers the query")
        elif score >= self.general_query:
            return ("general_query", "📚 Relevant - Contains related information")
        elif score >= self.broad_research:
            return ("broad_research", "📖 Somewhat relevant - Tangentially related")
        elif score >= self.entity_tracking:
            return ("entity_tracking", "🔍 Weakly relevant - Distant connection")
        else:
            return ("irrelevant", "❌ Not relevant - Likely unrelated")
