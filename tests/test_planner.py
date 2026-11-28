"""
Unit tests for the planner's fast-path follow-up detection.
Run with: pytest tests/test_planner.py -v
"""

from agents.nodes.planner import _is_obvious_followup, _FOLLOWUP_RE, _NEW_TOPIC_RE


class TestFollowUpDetection:
    """Test the local pattern-based follow-up detector."""

    def test_simple_reformatting_is_followup(self):
        assert _is_obvious_followup("explain it in simple words", has_history=True)

    def test_summarize_request_is_followup(self):
        assert _is_obvious_followup("summarize that in 100 words", has_history=True)

    def test_bullet_points_request_is_followup(self):
        assert _is_obvious_followup("give me bullet points", has_history=True)

    def test_easy_language_is_followup(self):
        assert _is_obvious_followup("explain it in easy language", has_history=True)

    def test_200_words_easy_is_followup(self):
        assert _is_obvious_followup("explain it in 200 words and easy", has_history=True)

    def test_no_history_not_followup(self):
        # Without history, nothing is a follow-up
        assert not _is_obvious_followup("explain it in simple words", has_history=False)

    def test_new_technical_topic_not_followup(self):
        # Contains "kubernetes" — a new topic noun
        assert not _is_obvious_followup("explain kubernetes in simple words", has_history=True)

    def test_long_message_not_followup(self):
        # > 25 words — too long for the fast path
        long_msg = " ".join(["word"] * 30)
        assert not _is_obvious_followup(long_msg, has_history=True)

    def test_pure_technical_question_not_followup(self):
        assert not _is_obvious_followup("What is a Kubernetes pod?", has_history=True)


class TestPatterns:
    def test_followup_regex_matches_common_words(self):
        for word in ["simple", "easy", "brief", "summarize", "bullet", "points", "words", "elaborate"]:
            assert _FOLLOWUP_RE.search(word), f"FOLLOW_UP_PATTERN should match '{word}'"

    def test_new_topic_regex_matches_domain_terms(self):
        for word in ["kubernetes", "vlan", "intel", "pod", "bgp", "docker"]:
            assert _NEW_TOPIC_RE.search(word), f"NEW_TOPIC_RE should match '{word}'"

    def test_new_topic_regex_ignores_common_words(self):
        for word in ["simple", "easy", "explain", "words"]:
            assert not _NEW_TOPIC_RE.search(word), f"NEW_TOPIC_RE should NOT match '{word}'"

