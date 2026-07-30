"""Minimal example: index a novel and run a couple of searches."""

from entity_novel_rag import EntityAwareMultiNovelRAG


def main():
    rag = EntityAwareMultiNovelRAG(
        model_name="qwen3-embedding:8b-q8_0",
        base_url="http://localhost:11434",
        persist_directory="./entity_aware_rag",
    )

    rag.add_novel(
        file_path="path/to/your/novel.txt",
        title="示例小说",
        author="示例作者",
        genre="Unknown Genre",
    )

    print(rag.list_novels())

    results = rag.search_with_entity_context("主角的性格", query_type="general_query")
    for r in results:
        print(f"[{r['score']:.3f}] {r['novel_title']} ch.{r['chapter']}: {r['text']}")

    print(rag.answer_with_entity_context("主角的性格"))


if __name__ == "__main__":
    main()
