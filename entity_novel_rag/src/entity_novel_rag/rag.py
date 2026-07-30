"""Multi-Novel RAG system with multi-level chunking and entity indexing."""

import hashlib
import json
import os
import re
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

from .chapter_detector import RobustChapterDetector
from .models import EntityInfo, NovelMetadata, ScoreThresholds


class EntityAwareMultiNovelRAG:
    """
    Multi-Novel RAG system with multi-level chunking and entity indexing.

    Includes file tracking to skip already processed novels.
    """

    def __init__(self,
                 model_name="qwen3-embedding:8b-q8_0",
                 base_url="http://localhost:11434",
                 persist_directory="./entity_aware_rag",
                 chunk_sizes=None,
                 chunk_overlaps=None,
                 score_thresholds=None,
                 force_reprocess=False):

        # Set environment variable to avoid OpenMP conflicts
        os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

        self.embeddings = OllamaEmbeddings(
            model=model_name,
            base_url=base_url
        )
        self.persist_directory = persist_directory
        self.force_reprocess = force_reprocess

        # Default chunk sizes for different levels
        if chunk_sizes is None:
            chunk_sizes = {
                "chapter": 2000,      # Chapter-level overview
                "scene": 800,          # Scene-level detail
                "paragraph": 300,      # Paragraph-level precision
                "entity_context": 500  # Entity-focused chunks
            }
        self.chunk_sizes = chunk_sizes

        # Default chunk overlaps for different levels
        if chunk_overlaps is None:
            chunk_overlaps = {
                "chapter": 300,    # 15% overlap for chapters
                "scene": 150,       # ~19% overlap for scenes
                "paragraph": 50,    # ~17% overlap for paragraphs
                "entity_context": 100  # 20% overlap for entity chunks
            }

        self.chunk_overlaps = chunk_overlaps
        # Score thresholds for different query types
        self.score_thresholds = score_thresholds or ScoreThresholds()

        # Create directories
        for dir_name in ["novels_metadata", "vector_stores", "entity_index", "chunk_registry", "file_tracking"]:
            os.makedirs(f"{persist_directory}/{dir_name}", exist_ok=True)

        # Initialize text splitters for different levels
        self.splitters = self._init_splitters()

        # Initialize NLP for entity extraction
        import spacy
        try:
            self.nlp = spacy.load("zh_core_web_sm")
        except OSError:
            print("Downloading Chinese spaCy model...")
            os.system("python -m spacy download zh_core_web_sm")
            self.nlp = spacy.load("zh_core_web_sm")

        # Initialize robust chapter detector
        self.chapter_detector = RobustChapterDetector()

        # Multi-level vector stores
        self.vector_stores = {
            "chapter": None,
            "scene": None,
            "paragraph": None,
            "entity": None
        }

        # Entity knowledge graph
        self.entity_graph = nx.Graph()
        self.entity_index = {}  # name -> EntityInfo

        # Chunk registry for cross-reference
        self.chunk_registry = defaultdict(list)  # entity -> list of chunk_ids

        # Novel registry
        self.novels_registry = self._load_registry()

        # File tracking database
        self.file_tracking = self._load_file_tracking()

        print("✅ Entity-Aware Multi-Novel RAG initialized")
        print(f"   Model: {model_name}")
        print(f"   Chunk levels: {list(chunk_sizes.keys())}")
        print(f"   Score thresholds: {self.score_thresholds}")
        print(f"   Registered novels: {len(self.novels_registry)}")
        print(f"   Tracked files: {len(self.file_tracking)}")
        print(f"   Force reprocess: {force_reprocess}")

    def _init_splitters(self):
        """Initialize text splitters for different chunk levels."""
        splitters = {}

        # Chapter-level splitter (larger chunks)
        splitters["chapter"] = RecursiveCharacterTextSplitter(
            separators=["\n\n第", "\n\n", "\n", "。", "！", "？", "；"],
            chunk_size=self.chunk_sizes["chapter"],
            chunk_overlap=self.chunk_overlaps["chapter"],
            length_function=len,
            is_separator_regex=True,
        )

        # Scene-level splitter (medium chunks)
        splitters["scene"] = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", "。", "！", "？", "；", "，"],
            chunk_size=self.chunk_sizes["scene"],
            chunk_overlap=self.chunk_overlaps["scene"],
            length_function=len,
            is_separator_regex=False,
        )

        # Paragraph-level splitter (small chunks)
        splitters["paragraph"] = RecursiveCharacterTextSplitter(
            separators=["。", "！", "？", "；", "\n", "，"],
            chunk_size=self.chunk_sizes["paragraph"],
            chunk_overlap=self.chunk_overlaps["paragraph"],
            length_function=len,
            is_separator_regex=False,
        )

        # Entity-context splitter (with special handling)
        splitters["entity_context"] = RecursiveCharacterTextSplitter(
            separators=["。", "！", "？", "；", "\n"],
            chunk_size=self.chunk_sizes["entity_context"],
            chunk_overlap=self.chunk_overlaps["entity_context"],
            length_function=len,
            is_separator_regex=False,
        )

        return splitters

    def _load_registry(self) -> Dict[str, NovelMetadata]:
        """Load the registry of processed novels."""
        registry_path = f"{self.persist_directory}/novels_registry.json"
        if os.path.exists(registry_path):
            with open(registry_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return {k: NovelMetadata(**v) for k, v in data.items()}
        return {}

    def _save_registry(self):
        """Save the novel registry."""
        registry_path = f"{self.persist_directory}/novels_registry.json"
        data = {k: v.to_dict() for k, v in self.novels_registry.items()}
        with open(registry_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _load_file_tracking(self) -> Dict:
        """Load file tracking database."""
        tracking_path = f"{self.persist_directory}/file_tracking/tracking.json"
        if os.path.exists(tracking_path):
            with open(tracking_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}

    def _save_file_tracking(self):
        """Save file tracking database."""
        tracking_path = f"{self.persist_directory}/file_tracking/tracking.json"
        with open(tracking_path, 'w', encoding='utf-8') as f:
            json.dump(self.file_tracking, f, ensure_ascii=False, indent=2)

    def _get_file_hash(self, file_path: str) -> str:
        """Calculate MD5 hash of file."""
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()

    def _get_file_info(self, file_path: str) -> Dict:
        """Get file information including hash, size, and modification time."""
        stats = os.stat(file_path)
        return {
            "file_hash": self._get_file_hash(file_path),
            "file_size": stats.st_size,
            "last_modified": datetime.fromtimestamp(stats.st_mtime).isoformat(),
            "file_path": os.path.abspath(file_path)
        }

    def _should_process_file(self, file_path: str, title: str, author: str) -> Tuple[bool, str]:
        """
        Check if file should be processed based on tracking data.

        Returns:
            Tuple of (should_process, reason)
        """
        if self.force_reprocess:
            return True, "Force reprocess enabled"

        if not os.path.exists(file_path):
            return True, "File does not exist (will create new)"

        # Get current file info
        current_info = self._get_file_info(file_path)

        # Check if file is already tracked
        file_key = f"{title}_{author}"
        if file_key in self.file_tracking:
            tracked = self.file_tracking[file_key]

            # Check if file has changed
            if (tracked.get("file_hash") == current_info["file_hash"] and
                    tracked.get("file_size") == current_info["file_size"]):
                return False, "File unchanged, skipping"
            else:
                return True, "File modified, reprocessing"

        return True, "New file, processing"

    def _update_file_tracking(self, file_path: str, title: str, author: str, novel_id: str):
        """Update file tracking after successful processing."""
        file_key = f"{title}_{author}"
        self.file_tracking[file_key] = {
            **self._get_file_info(file_path),
            "novel_id": novel_id,
            "title": title,
            "author": author,
            "processed_date": datetime.now().isoformat(),
            "last_processed": datetime.now().isoformat()
        }
        self._save_file_tracking()

    def _generate_novel_id(self, title: str, author: str) -> str:
        """Generate unique ID for a novel."""
        unique_str = f"{title}_{author}_{datetime.now().strftime('%Y%m')}"
        return hashlib.md5(unique_str.encode()).hexdigest()[:12]

    def _read_text_with_auto_encoding(self, file_path: str) -> str:
        """Read text file with automatic encoding fallback."""
        encodings_to_try = ["utf-8", "utf-8-sig", "gb18030", "gbk", "big5", "gb2312"]

        for enc in encodings_to_try:
            try:
                with open(file_path, 'r', encoding=enc) as f:
                    text = f.read()
                print(f"   📄 Loaded with encoding: {enc}")
                return text
            except UnicodeDecodeError:
                continue

        # Last resort: decode with replacement to avoid crash
        with open(file_path, 'r', encoding='gb18030', errors='replace') as f:
            text = f.read()
        print("   ⚠️ Used fallback decoding with replacement (gb18030)")
        return text

    def extract_entities(self, text: str) -> List[Dict]:
        """Extract named entities from text using spaCy."""
        doc = self.nlp(text)
        entities = []

        for ent in doc.ents:
            # Common entity types in Chinese
            if ent.label_ in ["PERSON", "ORG", "GPE", "LOC", "EVENT", "WORK_OF_ART"]:
                entities.append({
                    "name": ent.text,
                    "type": ent.label_,
                    "start": ent.start_char,
                    "end": ent.end_char
                })

        return entities

    def add_novel(self,
                  file_path: str,
                  title: str,
                  author: str = "Unknown",
                  genre: str = "Unknown",
                  publication_year: Optional[int] = None,
                  force: bool = False) -> Optional[str]:
        """
        Add a new novel with multi-level chunking and entity indexing.

        Skips processing if file hasn't changed.

        Args:
            file_path: Path to the novel file
            title: Novel title
            author: Author name
            genre: Novel genre
            publication_year: Year of publication
            force: Force reprocessing even if file unchanged

        Returns:
            novel_id if processed, None if skipped
        """
        print(f"\n📚 Adding novel: {title}")
        print("=" * 60)

        # Check if file exists
        if not os.path.exists(file_path):
            print(f"❌ File not found: {file_path}")
            return None

        # Check if we should process this file
        should_process, reason = self._should_process_file(file_path, title, author)
        if not should_process and not force:
            print(f"   ⏭️ {reason}")
            # Return existing novel_id if available
            file_key = f"{title}_{author}"
            if file_key in self.file_tracking:
                return self.file_tracking[file_key].get("novel_id")
            return None

        print(f"   🔄 {reason}")

        # Generate novel ID
        novel_id = self._generate_novel_id(title, author)

        # Read novel text with encoding detection
        text = self._read_text_with_auto_encoding(file_path)

        # Get file info for metadata
        file_info = self._get_file_info(file_path)

        # Calculate word count
        word_count = len(text)

        # Detect chapters with robust detector
        chapters, detection_method = self.chapter_detector.detect_chapters(text, title)

        print(f"   📖 Detected {len(chapters)} chapters using '{detection_method}'")

        # Extract main characters (frequent entities)
        all_entities = self.extract_entities(text)
        entity_freq = defaultdict(int)
        for e in all_entities:
            entity_freq[e["name"]] += 1

        # Get top characters (appearing > 5 times)
        main_characters = [name for name, freq in entity_freq.items()
                            if freq > 5][:20]  # Top 20

        # Create novel metadata
        metadata = NovelMetadata(
            novel_id=novel_id,
            title=title,
            author=author,
            genre=genre,
            publication_year=publication_year,
            total_chapters=len(chapters),
            file_path=os.path.abspath(file_path),
            file_hash=file_info["file_hash"],
            file_size=file_info["file_size"],
            last_modified=file_info["last_modified"],
            processed_date=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            word_count=word_count,
            main_characters=main_characters,
            chapter_detection_method=detection_method
        )

        print(f"   👥 Identified {len(main_characters)} main characters")
        print(f"   📝 Total words: {word_count:,}")

        # Process each level of chunks
        level_chunks = {
            "chapter": [],
            "scene": [],
            "paragraph": [],
            "entity": []
        }

        total_chunks = 0

        # Process each chapter
        for chap_idx, chapter in enumerate(chapters):
            print(f"   🔄 Processing Chapter {chapter['number']}...")

            # Extract entities for this chapter
            chapter_entities = self.extract_entities(chapter["content"])

            # Create chapter-level chunks
            chapter_chunks = self._create_chapter_chunks(
                chapter, novel_id, title, chap_idx + 1, chapter_entities
            )
            level_chunks["chapter"].extend(chapter_chunks)
            total_chunks += len(chapter_chunks)

            # Create scene-level chunks
            scene_chunks = self._create_scene_chunks(
                chapter, novel_id, title, chap_idx + 1, chapter_entities
            )
            level_chunks["scene"].extend(scene_chunks)
            total_chunks += len(scene_chunks)

            # Create paragraph-level chunks
            para_chunks = self._create_paragraph_chunks(
                chapter, novel_id, title, chap_idx + 1, chapter_entities
            )
            level_chunks["paragraph"].extend(para_chunks)
            total_chunks += len(para_chunks)

            # Create entity-context chunks
            entity_chunks = self._create_entity_chunks_safe(
                chapter, novel_id, title, chap_idx + 1, chapter_entities
            )
            level_chunks["entity"].extend(entity_chunks)
            total_chunks += len(entity_chunks)

        # Update entity knowledge graph
        self._update_entity_graph(level_chunks["paragraph"], novel_id)

        # Add to vector stores
        for level, chunks in level_chunks.items():
            self._add_to_vector_store(level, chunks, novel_id)

        # Register novel
        self.novels_registry[novel_id] = metadata
        self._save_registry()

        # Update file tracking
        self._update_file_tracking(file_path, title, author, novel_id)

        # Save entity index
        self._save_entity_index()

        # Print summary
        print("\n✅ Novel added successfully!")
        print(f"   Novel ID: {novel_id}")
        print(f"   Total chunks created: {total_chunks}")
        print(f"   Chapter detection method: {detection_method}")
        print("=" * 60)

        return novel_id

    def update_chunk_settings(self, level: str, chunk_size: Optional[int] = None, chunk_overlap: Optional[int] = None):
        """
        Update chunk settings for a specific level after initialization.

        Args:
            level: The chunk level to update ('chapter', 'scene', 'paragraph', 'entity_context')
            chunk_size: New chunk size (if None, keep current)
            chunk_overlap: New chunk overlap (if None, keep current)
        """
        if level not in self.splitters:
            print(f"❌ Invalid level: {level}")
            return

        if chunk_size is not None:
            self.chunk_sizes[level] = chunk_size
            self.splitters[level]._chunk_size = chunk_size
            print(f"   Updated {level} chunk size to {chunk_size}")

        if chunk_overlap is not None:
            self.chunk_overlaps[level] = chunk_overlap
            self.splitters[level]._chunk_overlap = chunk_overlap
            print(f"   Updated {level} chunk overlap to {chunk_overlap}")

    def _create_chapter_chunks(self, chapter: Dict, novel_id: str, title: str,
                                chap_num: int, entities: List[Dict]) -> List[Document]:
        """Create chapter-level chunks with summary."""
        content = chapter["content"]

        # Create summary metadata
        metadata = {
            "novel_id": novel_id,
            "novel_title": title,
            "chapter_num": chap_num,
            "chapter_title": chapter["title"],
            "chapter_number_orig": chapter["number"],
            "level": "chapter",
            "chunk_id": f"{novel_id}_ch{chap_num}_chapter",
            "entities_in_chunk": list(set([e["name"] for e in entities])),
            "entity_count": len(entities)
        }

        doc = Document(page_content=content, metadata=metadata)

        # Register chunk for entities
        for entity in metadata["entities_in_chunk"]:
            self.chunk_registry[entity].append(metadata["chunk_id"])

        return [doc]

    def _create_scene_chunks(self, chapter: Dict, novel_id: str, title: str,
                              chap_num: int, entities: List[Dict]) -> List[Document]:
        """Create scene-level chunks (medium granularity)."""
        content = chapter["content"]

        # Split into scenes/paragraph groups
        scenes = self.splitters["scene"].split_text(content)

        chunks = []
        for i, scene in enumerate(scenes):
            # Extract entities in this scene
            scene_entities = self.extract_entities(scene)

            metadata = {
                "novel_id": novel_id,
                "novel_title": title,
                "chapter_num": chap_num,
                "chapter_title": chapter["title"],
                "scene_num": i + 1,
                "level": "scene",
                "chunk_id": f"{novel_id}_ch{chap_num}_scene{i + 1}",
                "entities_in_chunk": list(set([e["name"] for e in scene_entities])),
                "entity_count": len(scene_entities)
            }

            doc = Document(page_content=scene, metadata=metadata)
            chunks.append(doc)

            # Register chunk for entities
            for entity in metadata["entities_in_chunk"]:
                self.chunk_registry[entity].append(metadata["chunk_id"])

        return chunks

    def _create_paragraph_chunks(self, chapter: Dict, novel_id: str, title: str,
                                  chap_num: int, entities: List[Dict]) -> List[Document]:
        """Create paragraph-level chunks (fine granularity)."""
        content = chapter["content"]

        # Split into paragraphs/sentences
        paragraphs = self.splitters["paragraph"].split_text(content)

        chunks = []
        for i, para in enumerate(paragraphs):
            # Extract entities in this paragraph
            para_entities = self.extract_entities(para)

            metadata = {
                "novel_id": novel_id,
                "novel_title": title,
                "chapter_num": chap_num,
                "chapter_title": chapter["title"],
                "paragraph_num": i + 1,
                "level": "paragraph",
                "chunk_id": f"{novel_id}_ch{chap_num}_para{i + 1}",
                "entities_in_chunk": list(set([e["name"] for e in para_entities])),
                "entity_count": len(para_entities)
            }

            doc = Document(page_content=para, metadata=metadata)
            chunks.append(doc)

            # Register chunk for entities
            for entity in metadata["entities_in_chunk"]:
                self.chunk_registry[entity].append(metadata["chunk_id"])

        return chunks

    def _create_entity_chunks_safe(self, chapter: Dict, novel_id: str, title: str,
                                    chap_num: int, entities: List[Dict]) -> List[Document]:
        """Create entity-focused chunks with proper length control."""
        content = chapter["content"]

        # Get important entities (appearing multiple times)
        entity_counts = defaultdict(int)
        for e in entities:
            entity_counts[e["name"]] += 1

        important_entities = [name for name, count in entity_counts.items()
                               if count >= 2]  # Entities appearing at least twice

        chunks = []
        MAX_MENTION_LENGTH = 800  # Conservative limit for entity chunks

        for entity_name in important_entities[:5]:  # Limit per chapter
            # Find all mentions of this entity
            mentions = []
            pattern = re.compile(re.escape(entity_name))
            for match in pattern.finditer(content):
                start = max(0, match.start() - 150)
                end = min(len(content), match.end() + 150)
                context = content[start:end]

                # Truncate each mention
                if len(context) > MAX_MENTION_LENGTH:
                    context = context[:MAX_MENTION_LENGTH] + "..."

                mentions.append(context)

            # Create separate chunks for each mention
            for i, mention in enumerate(mentions[:3]):  # Limit to 3 mentions
                metadata = {
                    "novel_id": novel_id,
                    "novel_title": title,
                    "chapter_num": chap_num,
                    "chapter_title": chapter["title"],
                    "level": "entity",
                    "chunk_id": f"{novel_id}_ch{chap_num}_entity_{entity_name}_{i + 1}",
                    "entity_focus": entity_name,
                    "mention_index": i + 1,
                    "total_mentions": len(mentions)
                }

                doc = Document(page_content=mention, metadata=metadata)
                chunks.append(doc)

                # Register chunk for this entity
                self.chunk_registry[entity_name].append(metadata["chunk_id"])

        return chunks

    def _update_entity_graph(self, para_chunks: List[Document], novel_id: str):
        """Update entity knowledge graph with co-occurrence relationships."""

        # Process each chunk to find entity relationships
        for chunk in para_chunks:
            entities = chunk.metadata.get("entities_in_chunk", [])

            # Add entity nodes
            for entity in entities:
                if entity not in self.entity_graph:
                    # Initialize entity info
                    self.entity_index[entity] = EntityInfo(
                        name=entity,
                        entity_type="unknown",  # Would need classification
                        first_appearance={
                            "novel_id": novel_id,
                            "chapter": chunk.metadata.get("chapter_num"),
                            "chunk_id": chunk.metadata.get("chunk_id")
                        },
                        mentions=[chunk.metadata]
                    )
                    self.entity_graph.add_node(entity, first_seen=novel_id)
                else:
                    # Update existing entity
                    self.entity_index[entity].mentions.append(chunk.metadata)

            # Add edges between co-occurring entities
            for i, e1 in enumerate(entities):
                for e2 in entities[i + 1:]:
                    if self.entity_graph.has_edge(e1, e2):
                        # Increment co-occurrence weight
                        self.entity_graph[e1][e2]["weight"] += 1
                        self.entity_graph[e1][e2]["chunks"].append(chunk.metadata.get("chunk_id"))
                    else:
                        # Create new edge
                        self.entity_graph.add_edge(
                            e1, e2,
                            weight=1,
                            chunks=[chunk.metadata.get("chunk_id")]
                        )

                    # Update relationship strength in entity info
                    if e1 in self.entity_index:
                        if e2 not in self.entity_index[e1].relationships:
                            self.entity_index[e1].relationships[e2] = 0
                        self.entity_index[e1].relationships[e2] += 1

    def _add_to_vector_store(self, level: str, chunks: List[Document], novel_id: str):
        """Add chunks to the specified vector store with robust error handling."""

        store_path = f"{self.persist_directory}/vector_stores/{level}"

        # Maximum safe length (adjust based on your model)
        MAX_SAFE_LENGTH = 4000  # characters

        # Truncate all chunks to safe length
        safe_chunks = []
        for chunk in chunks:
            if len(chunk.page_content) > MAX_SAFE_LENGTH:
                # Truncate and add indicator
                truncated_text = chunk.page_content[:MAX_SAFE_LENGTH] + "...[截断]"
                chunk.page_content = truncated_text
            safe_chunks.append(chunk)

        if self.vector_stores[level] is None:
            # Try to load existing store
            if os.path.exists(store_path) and os.path.exists(f"{store_path}/index.faiss"):
                try:
                    self.vector_stores[level] = FAISS.load_local(
                        store_path,
                        self.embeddings,
                        allow_dangerous_deserialization=True
                    )
                    print(f"   Loaded existing {level} store")
                except Exception as e:
                    print(f"   Could not load existing store: {e}")
                    self.vector_stores[level] = None

            # Create new store if needed
            if self.vector_stores[level] is None and safe_chunks:
                # Start with a single small chunk
                try:
                    # Use the smallest chunk for initialization
                    smallest_chunk = min(safe_chunks, key=lambda x: len(x.page_content))
                    self.vector_stores[level] = FAISS.from_documents([smallest_chunk], self.embeddings)
                    print(f"   ✓ Successfully initialized {level} store")

                    # Remove the chunk we just used
                    remaining_chunks = [c for c in safe_chunks if c != smallest_chunk]

                    # Add remaining chunks in small batches
                    if remaining_chunks:
                        self._add_chunks_in_batches(level, remaining_chunks, store_path)

                except Exception as e:
                    print(f"   ✗ Failed to initialize store: {e}")
                    # Create empty store as fallback
                    self._create_empty_store(level)

        else:
            # Add to existing store
            if safe_chunks:
                self._add_chunks_in_batches(level, safe_chunks, store_path)

    def _add_chunks_in_batches(self, level: str, chunks: List[Document], store_path: str):
        """Add chunks in small batches with error handling."""
        if not chunks or self.vector_stores[level] is None:
            return

        # Very small batch size to isolate problematic chunks
        BATCH_SIZE = 3
        successful_chunks = 0

        for i in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[i:i + BATCH_SIZE]
            batch_num = i // BATCH_SIZE + 1
            total_batches = (len(chunks) - 1) // BATCH_SIZE + 1

            try:
                self.vector_stores[level].add_documents(batch)
                successful_chunks += len(batch)
                print(f"      ✓ Added batch {batch_num}/{total_batches}")
            except Exception as e:
                print(f"      ✗ Batch {batch_num}/{total_batches} failed: {str(e)[:50]}...")

                # If batch fails, try adding documents one by one
                for j, doc in enumerate(batch):
                    try:
                        # Further truncate if needed
                        if len(doc.page_content) > 2000:
                            doc.page_content = doc.page_content[:2000] + "..."

                        self.vector_stores[level].add_documents([doc])
                        successful_chunks += 1
                        print(f"         Added document {j + 1} individually")
                    except Exception as e2:
                        print(f"         Failed to add document: {str(e2)[:50]}...")

        # Save after all additions
        if successful_chunks > 0:
            try:
                self.vector_stores[level].save_local(store_path)
                print(f"   ✓ Added {successful_chunks}/{len(chunks)} chunks to {level} store")
            except Exception as e:
                print(f"   ✗ Failed to save store: {e}")

    def _create_empty_store(self, level: str):
        """Create an empty vector store with a dummy document."""
        dummy_doc = Document(
            page_content="初始化文档",
            metadata={"level": level, "dummy": True}
        )

        try:
            self.vector_stores[level] = FAISS.from_documents([dummy_doc], self.embeddings)
            print(f"   Created empty {level} store with dummy document")
        except Exception as e:
            print(f"   Failed to create empty store: {e}")
            self.vector_stores[level] = None

    def _save_entity_index(self):
        """Save entity index and graph."""
        # Save entity info
        entity_path = f"{self.persist_directory}/entity_index/entities.json"
        entity_data = {}
        for name, info in self.entity_index.items():
            entity_data[name] = {
                "name": info.name,
                "entity_type": info.entity_type,
                "first_appearance": info.first_appearance,
                "mentions": info.mentions[-10:],  # Save last 10 mentions
                "aliases": info.aliases,
                "relationships": dict(sorted(info.relationships.items(),
                                              key=lambda x: x[1], reverse=True)[:20])
            }

        with open(entity_path, 'w', encoding='utf-8') as f:
            json.dump(entity_data, f, ensure_ascii=False, indent=2)

        # Save chunk registry
        registry_path = f"{self.persist_directory}/chunk_registry/registry.json"
        registry_data = {k: v[-100:] for k, v in self.chunk_registry.items()}  # Keep recent
        with open(registry_path, 'w', encoding='utf-8') as f:
            json.dump(registry_data, f, ensure_ascii=False, indent=2)

    def batch_add_novels(self, novel_list: List[Dict]) -> Dict[str, Optional[str]]:
        """
        Add multiple novels in batch, skipping already processed ones.

        Args:
            novel_list: List of dicts with keys: file_path, title, author, genre, publication_year

        Returns:
            Dict mapping titles to novel_ids (None if skipped/failed)
        """
        results = {}

        print(f"\n📚 Batch adding {len(novel_list)} novels")
        print("=" * 60)

        for i, novel_info in enumerate(novel_list, 1):
            print(f"\n[{i}/{len(novel_list)}] Processing...")
            novel_id = self.add_novel(**novel_info)
            results[novel_info['title']] = novel_id

        # Summary
        print("\n" + "=" * 60)
        print("📊 Batch Processing Summary:")
        processed = sum(1 for v in results.values() if v is not None)
        skipped = len(results) - processed
        print(f"   ✅ Processed: {processed}")
        print(f"   ⏭️  Skipped (unchanged): {skipped}")
        print("=" * 60)

        return results

    def get_file_status(self, file_path: str, title: str, author: str) -> Dict:
        """Get processing status of a file."""
        file_key = f"{title}_{author}"

        if file_key in self.file_tracking:
            tracked = self.file_tracking[file_key]

            # Check if current file matches tracked version
            if os.path.exists(file_path):
                current_info = self._get_file_info(file_path)
                is_unchanged = (tracked.get("file_hash") == current_info["file_hash"] and
                                 tracked.get("file_size") == current_info["file_size"])

                return {
                    "status": "processed" if is_unchanged else "modified",
                    "processed_date": tracked.get("processed_date"),
                    "novel_id": tracked.get("novel_id"),
                    "file_hash_match": is_unchanged
                }
            else:
                return {
                    "status": "file_missing",
                    "processed_date": tracked.get("processed_date"),
                    "novel_id": tracked.get("novel_id")
                }
        else:
            return {"status": "not_processed"}

    def search_with_entity_context(self,
                                    query: str,
                                    top_k: int = 10,
                                    entity_name: Optional[str] = None,
                                    level: str = "paragraph",
                                    query_type: str = "general_query",
                                    min_score: Optional[float] = None,
                                    auto_filter: bool = True) -> List[Dict]:
        """
        Search with entity awareness - retrieves chunks and enriches with entity context.

        Args:
            query: Search query
            top_k: Number of results to return
            entity_name: Optional entity to focus search on
            level: Chunk level to search (chapter, scene, paragraph, entity)
            query_type: Type of query (exact_match, general_query, broad_research, entity_tracking, relationship_query)
            min_score: Override minimum score threshold
            auto_filter: Automatically filter results based on query_type threshold

        Returns:
            List of enriched results with scores and interpretations
        """
        # Set environment variable at the start of the method
        os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

        if self.vector_stores[level] is None:
            store_path = f"{self.persist_directory}/vector_stores/{level}"
            if os.path.exists(store_path):
                try:
                    self.vector_stores[level] = FAISS.load_local(
                        store_path,
                        self.embeddings,
                        allow_dangerous_deserialization=True
                    )
                except Exception as e:
                    print(f"❌ Failed to load vector store for level {level}: {e}")
                    return []
            else:
                print(f"❌ No vector store found for level: {level}")
                return []

        # Determine score threshold
        if min_score is None:
            min_score = self.score_thresholds.get_threshold(query_type)

        # Prepare search query with safe length
        instruction = "为检索相关文档生成查询嵌入"
        if entity_name:
            instruction = f"为查找关于 {entity_name} 的信息生成查询嵌入"

        # Ensure query isn't too long
        if len(query) > 1000:
            query = query[:1000]

        instructed_query = f"Instruct: {instruction}\nQuery: {query}"

        # Perform search with error handling
        try:
            results = self.vector_stores[level].similarity_search_with_score(
                instructed_query, k=top_k * 2
            )
        except Exception as e:
            print(f"❌ Search failed: {e}")
            # Try one more time with even shorter query
            try:
                instructed_query = f"Query: {query[:500]}"
                results = self.vector_stores[level].similarity_search_with_score(
                    instructed_query, k=top_k
                )
            except Exception:
                return []

        # Filter and enrich results
        enriched_results = []
        seen_chunks = set()

        for doc, score in results:
            if score < min_score:
                continue

            chunk_id = doc.metadata.get("chunk_id")
            if chunk_id in seen_chunks:
                continue
            seen_chunks.add(chunk_id)

            # Get entities in this chunk
            chunk_entities = doc.metadata.get("entities_in_chunk", [])

            # Find related entities from graph
            related_entities = {}
            for e in chunk_entities[:5]:  # Limit to avoid performance issues
                if e in self.entity_graph:
                    neighbors = list(self.entity_graph.neighbors(e))[:3]
                    related_entities[e] = neighbors

            # Interpret the score
            score_category, score_description = self.score_thresholds.interpret_score(score)

            # Enrich result
            enriched_result = {
                "text": doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content,
                "full_text": doc.page_content,
                "score": float(score),
                "score_category": score_category,
                "score_description": score_description,
                "novel_title": doc.metadata.get("novel_title", "Unknown"),
                "chapter": doc.metadata.get("chapter_num", 0),
                "chapter_title": doc.metadata.get("chapter_title", ""),
                "level": doc.metadata.get("level", level),
                "entities_in_chunk": chunk_entities[:5],  # Limit to first 5 entities
                "related_entities": related_entities,
                "chunk_id": chunk_id,
                "query_type": query_type
            }

            # Add entity-specific fields if this is an entity chunk
            if doc.metadata.get("entity_focus"):
                enriched_result["entity_focus"] = doc.metadata.get("entity_focus")
                enriched_result["mention_index"] = doc.metadata.get("mention_index")
                enriched_result["total_mentions"] = doc.metadata.get("total_mentions")

            enriched_results.append(enriched_result)

        # Sort by score (highest first)
        enriched_results.sort(key=lambda x: x['score'], reverse=True)

        # If auto_filter is True, filter based on query_type
        if auto_filter:
            threshold = self.score_thresholds.get_threshold(query_type)
            enriched_results = [r for r in enriched_results if r['score'] >= threshold]

        return enriched_results[:top_k]

    def entity_centric_search(self,
                               entity_name: str,
                               context_chunks: int = 5,
                               min_score: float = 0.6) -> Dict[str, Any]:
        """Search centered around a specific entity."""
        if entity_name not in self.entity_index:
            return {"error": f"Entity '{entity_name}' not found"}

        entity_info = self.entity_index[entity_name]

        # Get all chunks mentioning this entity
        chunk_ids = self.chunk_registry.get(entity_name, [])

        # Get related entities
        related = {}
        if entity_name in self.entity_graph:
            for neighbor in self.entity_graph.neighbors(entity_name):
                weight = self.entity_graph[entity_name][neighbor]["weight"]
                if weight >= min_score * 10:  # Convert threshold for relationship strength
                    related[neighbor] = weight

        # Get chunks containing this entity
        chunks = []
        for chunk_id in chunk_ids[:context_chunks]:
            # In practice, you'd retrieve the actual chunks from storage
            chunks.append({
                "chunk_id": chunk_id,
                "context": f"Entity '{entity_name}' appears here"
            })

        # Get score category for relationship strengths
        relationship_categories = {}
        for rel, strength in related.items():
            category, _ = self.score_thresholds.interpret_score(strength / 10)  # Normalize
            relationship_categories[rel] = {
                "strength": strength,
                "category": category
            }

        return {
            "entity": entity_name,
            "type": entity_info.entity_type,
            "first_appearance": entity_info.first_appearance,
            "mention_count": len(entity_info.mentions),
            "related_entities": dict(sorted(related.items(),
                                             key=lambda x: x[1], reverse=True)[:10]),
            "relationship_categories": relationship_categories,
            "sample_chunks": chunks
        }

    def multi_level_search(self,
                            query: str,
                            top_k_per_level: int = 5,
                            query_type: str = "general_query",
                            auto_filter: bool = True) -> Dict[str, List]:
        """Search across all chunk levels for comprehensive results."""
        results = {}

        for level in ["chapter", "scene", "paragraph", "entity"]:
            level_results = self.search_with_entity_context(
                query,
                top_k=top_k_per_level,
                level=level,
                query_type=query_type,
                auto_filter=auto_filter
            )
            if level_results:
                results[level] = level_results

        return results

    def answer_with_entity_context(self,
                                    query: str,
                                    query_type: str = "general_query") -> str:
        """Generate comprehensive answer using multi-level search and entity context."""
        # Get results from all levels
        all_results = self.multi_level_search(query, query_type=query_type)

        if not all_results:
            return "No relevant information found."

        # Build comprehensive context
        context_parts = []

        # Get threshold info
        threshold = self.score_thresholds.get_threshold(query_type)
        context_parts.append(f"【查询类型: {query_type} | 阈值: {threshold}】")

        # Start with chapter-level overviews
        if "chapter" in all_results:
            context_parts.append("\n【章节概要】")
            for r in all_results["chapter"][:2]:
                context_parts.append(
                    f"《{r['novel_title']}》第{r['chapter']}章: {r['text']} "
                    f"[得分: {r['score']:.3f} - {r['score_description']}]"
                )

        # Add scene-level details
        if "scene" in all_results:
            context_parts.append("\n【场景细节】")
            for r in all_results["scene"][:3]:
                context_parts.append(
                    f"《{r['novel_title']}》: {r['text']} "
                    f"[得分: {r['score']:.3f}]"
                )

        # Add paragraph-level precision
        if "paragraph" in all_results:
            context_parts.append("\n【具体描述】")
            for r in all_results["paragraph"][:4]:
                context_parts.append(f"- {r['text']}")
                if r.get('entities_in_chunk'):
                    context_parts.append(f"  (涉及人物: {', '.join(r['entities_in_chunk'][:3])})")
                context_parts.append(f"  [得分: {r['score']:.3f} - {r['score_category']}]")

        # Add entity relationships
        all_entities = set()
        for level, results in all_results.items():
            for r in results:
                all_entities.update(r.get('entities_in_chunk', []))

        if all_entities:
            context_parts.append("\n【人物关系】")
            for entity in list(all_entities)[:5]:
                if entity in self.entity_index:
                    related = dict(sorted(
                        self.entity_index[entity].relationships.items(),
                        key=lambda x: x[1], reverse=True
                    )[:3])
                    if related:
                        context_parts.append(f"  {entity} 关联: {', '.join(related.keys())}")

        # Add summary statistics
        total_chunks = sum(len(results) for results in all_results.values())
        avg_score = np.mean([r['score'] for results in all_results.values() for r in results])

        context_parts.append(f"\n【统计】共检索到 {total_chunks} 个相关片段 | 平均得分: {avg_score:.3f}")

        return "\n".join(context_parts)

    def get_novel_info(self, novel_id: str) -> Optional[NovelMetadata]:
        """Get metadata for a specific novel."""
        return self.novels_registry.get(novel_id)

    def list_novels(self) -> List[Dict]:
        """List all novels in the system."""
        novels = []
        for novel_id, metadata in self.novels_registry.items():
            novels.append({
                "novel_id": novel_id,
                "title": metadata.title,
                "author": metadata.author,
                "genre": metadata.genre,
                "chapters": metadata.total_chapters,
                "processed": metadata.processed_date,
                "detection_method": metadata.chapter_detection_method,
                "file_size": metadata.file_size
            })
        return novels

    def debug_scores(self, query: str, results: List[Dict]):
        """Debug why certain scores were assigned."""
        print(f"\n🔍 Score Analysis for: '{query}'")
        print("=" * 60)

        # Get query embedding
        query_emb = np.array(self.embeddings.embed_query(query))

        for r in results[:3]:  # Analyze top 3
            print(f"\n📄 {r['novel_title']} - Ch. {r['chapter']}")
            print(f"Score: {r['score']:.4f} - {r['score_category']}")

            # Get document embedding (would need to store or recompute)
            doc_emb = np.array(self.embeddings.embed_query(r['full_text'][:1000]))

            # Calculate cosine similarity
            cosine = np.dot(query_emb, doc_emb) / (np.linalg.norm(query_emb) * np.linalg.norm(doc_emb))

            # Check for query terms
            query_terms = ["女儿", "孩子", "父亲", "母亲", "叶文洁", "杨冬"]
            text_sample = r['full_text'][:200]

            print(f"Cosine similarity: {cosine:.4f}")
            print(f"Contains query terms: {[t for t in query_terms if t in text_sample]}")
            print(f"Text sample: {text_sample[:150]}...")
