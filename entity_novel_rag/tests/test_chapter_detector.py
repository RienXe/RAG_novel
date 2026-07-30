from entity_novel_rag.chapter_detector import RobustChapterDetector


def test_detects_standard_chapters():
    # Each chapter must stay under RobustChapterDetector's default 30%-of-total
    # size ratio, so use enough equally-sized chapters to satisfy that check.
    detector = RobustChapterDetector(min_chapter_length=5)
    chapter_titles = ["第一章 开始", "第二章 发展", "第三章 转折", "第四章 结局"]
    lines = []
    for title in chapter_titles:
        lines.append(title)
        lines.append(f"这是{title}的内容。" * 5)
    text = "\n".join(lines)

    chapters, method = detector.detect_chapters(text, title="测试小说")

    assert method == "standard_patterns"
    assert len(chapters) == 4
    assert chapters[0]["title"] == "第一章 开始"


def test_falls_back_to_single_chapter_when_no_structure():
    detector = RobustChapterDetector()
    text = "没有任何章节标记的纯文本。" * 10

    chapters, method = detector.detect_chapters(text, title="无章节小说")

    assert method in {"single_chapter", "heuristic_split"}
    assert len(chapters) >= 1
