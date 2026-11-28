"""
Unit tests for the guardrails gate system.
Run with: pytest tests/test_guardrails.py -v
"""

from guardrails.colang_rules import (
    GREETING_TRIGGERS, FAREWELL_TRIGGERS, CAPABILITIES_TRIGGERS,
    GREETING_RESPONSE, FAREWELL_RESPONSE, CAPABILITIES_RESPONSE,
    OFF_TOPIC_KEYWORDS, OFF_TOPIC_RESPONSE,
)


# ---------------------------------------------------------------------------
# Gate 1 — Dialog keyword matching
# ---------------------------------------------------------------------------
class TestGate1Dialog:
    def test_greeting_triggers_contain_hello(self):
        assert "hello" in GREETING_TRIGGERS

    def test_greeting_detected(self):
        msg = "hello there"
        assert any(t in msg.lower() for t in GREETING_TRIGGERS)

    def test_farewell_detected(self):
        msg = "thanks bye"
        assert any(t in msg.lower() for t in FAREWELL_TRIGGERS)

    def test_capabilities_detected(self):
        msg = "what can you do"
        assert any(t in msg.lower() for t in CAPABILITIES_TRIGGERS)

    def test_technical_query_not_dialog(self):
        msg = "explain kubernetes pods"
        assert not any(t in msg.lower() for t in GREETING_TRIGGERS)
        assert not any(t in msg.lower() for t in FAREWELL_TRIGGERS)


# ---------------------------------------------------------------------------
# Gate 2 — Off-topic keyword blocking
# ---------------------------------------------------------------------------
class TestGate2OffTopic:
    def test_recipe_blocked(self):
        msg = "give me a recipe for pasta"
        assert any(kw in msg.lower() for kw in OFF_TOPIC_KEYWORDS)

    def test_joke_blocked(self):
        msg = "tell me a joke"
        assert any(kw in msg.lower() for kw in OFF_TOPIC_KEYWORDS)

    def test_kubernetes_not_blocked(self):
        msg = "how do kubernetes pods communicate"
        assert not any(kw in msg.lower() for kw in OFF_TOPIC_KEYWORDS)

    def test_intel_not_blocked(self):
        msg = "what is intel acc100"
        assert not any(kw in msg.lower() for kw in OFF_TOPIC_KEYWORDS)


# ---------------------------------------------------------------------------
# Response constants are non-empty
# ---------------------------------------------------------------------------
class TestResponses:
    def test_greeting_response_non_empty(self):
        assert len(GREETING_RESPONSE) > 10

    def test_farewell_response_non_empty(self):
        assert len(FAREWELL_RESPONSE) > 10

    def test_off_topic_response_non_empty(self):
        assert len(OFF_TOPIC_RESPONSE) > 10

