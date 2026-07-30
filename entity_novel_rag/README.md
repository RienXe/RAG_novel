# entity-novel-rag

An entity-aware, multi-level Retrieval-Augmented Generation (RAG) system for
Chinese novels. It chunks each novel at multiple granularities (chapter,
scene, paragraph, entity-mention), extracts named entities with spaCy, builds
an entity co-occurrence graph, and indexes everything in per-level FAISS
vector stores backed by Ollama embeddings.

## Features

- **Robust chapter detection** — multiple fallback strategies (regex
  patterns, alternative patterns, heuristic splitting, single-chapter
  fallback) so it degrades gracefully on non-standard formatting.
- **Multi-level chunking** — chapter / scene / paragraph / entity-context
  chunks, each with its own FAISS index, so searches can trade off precision
  vs. recall.
- **Entity-aware indexing** — named entities are extracted per chunk with
  spaCy's Chinese model, tracked in a co-occurrence graph (`networkx`), and
  searches can be scoped or enriched with related entities.
- **File-change tracking** — novels are hashed on disk; re-running against an
  unchanged file is a no-op, so incremental corpora are cheap to maintain.
- **Score-aware retrieval** — configurable similarity thresholds per query
  type (`exact_match`, `general_query`, `broad_research`, `entity_tracking`,
  `relationship_query`, `plot_analysis`) with human-readable interpretations.
- **Optional QA layer** — `EntityAwareMultiNovelRAGWithQA` generates answers
  (with cited sources, and multi-turn chat) over the retrieved context using
  a local Qwen model served by Ollama.

## Installation

```bash
pip install -e .
```

This project depends on:

- [LangChain](https://python.langchain.com/) + `langchain-community`
- [FAISS](https://github.com/facebookresearch/faiss) (`faiss-cpu`)
- [spaCy](https://spacy.io/) with the Chinese model `zh_core_web_sm`
- [Ollama](https://ollama.com/) running locally (or reachable) to serve the
  embedding model

Install the spaCy Chinese model separately:

```bash
python -m spacy download zh_core_web_sm
```

And make sure an Ollama server is running with your chosen embedding model
pulled, e.g.:

```bash
ollama pull qwen3-embedding:8b-q8_0
```

## Usage

### As a library

```python
from entity_novel_rag import EntityAwareMultiNovelRAG

rag = EntityAwareMultiNovelRAG(
    model_name="qwen3-embedding:8b-q8_0",
    base_url="http://localhost:11434",
    persist_directory="./entity_aware_rag",
)

rag.add_novel(
    file_path="path/to/novel.txt",
    title="三体",
    author="刘慈欣",
    genre="Science Fiction",
)

results = rag.search_with_entity_context("叶文洁的女儿是谁", query_type="exact_match")
for r in results:
    print(r["score"], r["text"])

print(rag.answer_with_entity_context("叶文洁的女儿是谁"))
```

See [`examples/basic_usage.py`](examples/basic_usage.py) for a runnable
script.

### Question answering (optional)

`EntityAwareMultiNovelRAGWithQA` extends the base class with a local Qwen
(via Ollama) answer-generation step on top of retrieval:

```python
from entity_novel_rag import EntityAwareMultiNovelRAGWithQA

rag = EntityAwareMultiNovelRAGWithQA(
    model_name="qwen3-embedding:8b-q8_0",  # embedding model
    qwen_model="qwen2.5:7b",                # generation model
    persist_directory="./entity_aware_rag",
)

response = rag.ask("叶文洁的女儿是谁", query_type="exact_match")
print(response["answer"])
for s in response["sources"]:
    print(s["novel"], s["chapter"], s["relevance"])

# Multi-turn conversation
result = rag.ask_with_followup("三体中有哪些主要人物？")
result2 = rag.ask_with_followup("叶文洁在故事中扮演什么角色？", history=result["history"])
```

Requires `qwen2.5:7b` (or similar) pulled in Ollama, e.g. `ollama pull qwen2.5:7b`.

### As a CLI

Process every `.txt` file under a directory:

```bash
entity-novel-rag --dir_novel path/to/novels --persist_directory ./entity_aware_rag
```

Options:

| Flag | Default | Description |
| --- | --- | --- |
| `--dir_novel` | *(required)* | Directory to recursively scan for `.txt` novels |
| `--persist_directory` | `./entity_aware_rag` | Where indices/metadata are stored |
| `--max_file_size_mb` | `2` | Skip files larger than this |
| `--model_name` | `qwen3-embedding:8b-q8_0` | Ollama embedding model |
| `--base_url` | `http://localhost:11434` | Ollama server URL |
| `--force_reprocess` | off | Reprocess files even if unchanged |

## Project layout

```
entity_novel_rag/
├── src/entity_novel_rag/
│   ├── __init__.py          # public API
│   ├── models.py             # EntityInfo, NovelMetadata, ScoreThresholds
│   ├── chapter_detector.py   # RobustChapterDetector
│   ├── rag.py                 # EntityAwareMultiNovelRAG
│   ├── qa.py                   # EntityAwareMultiNovelRAGWithQA, QwenLocalGenerator
│   └── cli.py                 # `entity-novel-rag` command-line entry point
├── examples/
│   └── basic_usage.py
├── tests/
└── pyproject.toml
```

## License

MIT — see [LICENSE](LICENSE).
