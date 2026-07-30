"""Command-line entry point for building an entity-aware RAG index from a
directory of novel .txt files."""

import argparse
from pathlib import Path

from .rag import EntityAwareMultiNovelRAG


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Entity-Aware Multi-Novel RAG System")
    parser.add_argument("--dir_novel", required=True, type=str, help="Path to directory of the novel text files")
    parser.add_argument("--persist_directory", type=str, default="./entity_aware_rag", help="Directory to persist data")
    parser.add_argument("--max_file_size_mb", type=int, default=2, help="Maximum file size (MB) to process")
    parser.add_argument("--model_name", type=str, default="qwen3-embedding:8b-q8_0", help="Ollama embedding model name")
    parser.add_argument("--base_url", type=str, default="http://localhost:11434", help="Ollama server base URL")
    parser.add_argument("--force_reprocess", action="store_true", help="Reprocess files even if unchanged")
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    dir_novels = Path(args.dir_novel)
    max_file_size_bytes = args.max_file_size_mb * 1024 * 1024

    all_txt_files = [p for p in dir_novels.rglob("*.txt") if p.is_file()]
    list_novel_files = [str(p) for p in all_txt_files if p.stat().st_size <= max_file_size_bytes]
    excluded_large_files = [str(p) for p in all_txt_files if p.stat().st_size > max_file_size_bytes]

    print(f"Found {len(list_novel_files)} txt files (<= {args.max_file_size_mb} MB)")
    print(f"Excluded {len(excluded_large_files)} large files (> {args.max_file_size_mb} MB)")
    print(list_novel_files[:5])  # preview first 5
    print(excluded_large_files[:5])  # preview first 5

    rag = EntityAwareMultiNovelRAG(
        model_name=args.model_name,
        base_url=args.base_url,
        persist_directory=args.persist_directory,
        force_reprocess=args.force_reprocess,
    )

    for novel_file in list_novel_files:
        title = Path(novel_file).stem
        author = title.split("作者")[-1].strip() if "作者" in title else "Unknown Author"
        print(title, author)

        rag.add_novel(novel_file, title, author, "Unknown Genre")


if __name__ == "__main__":
    main()
