from entity_novel_rag.models import ScoreThresholds


def test_get_threshold_known_and_unknown():
    thresholds = ScoreThresholds()

    assert thresholds.get_threshold("exact_match") == thresholds.exact_match
    assert thresholds.get_threshold("nonexistent_type") == thresholds.general_query


def test_interpret_score_categories():
    thresholds = ScoreThresholds()

    category, _ = thresholds.interpret_score(0.9)
    assert category == "exact_match"

    category, _ = thresholds.interpret_score(0.1)
    assert category == "irrelevant"
