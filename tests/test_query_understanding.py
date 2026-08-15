from hybrid_rag_demo.query_understanding import (
    ExtractedEntity,
    QueryIntent,
    RuleBasedQueryUnderstanding,
    group_entities,
)


def test_classifies_definition_intent():
    result = RuleBasedQueryUnderstanding().analyze("What is Hull All-Risk coverage?")
    assert result.intent == QueryIntent.DEFINITION


def test_classifies_procedure_intent():
    result = RuleBasedQueryUnderstanding().analyze("How do I file a claim for hull damage?")
    assert result.intent == QueryIntent.PROCEDURE


def test_classifies_comparison_intent():
    result = RuleBasedQueryUnderstanding().analyze(
        "Compare third-party liability vs passenger liability"
    )
    assert result.intent == QueryIntent.COMPARISON


def test_extracts_policy_number_entity():
    result = RuleBasedQueryUnderstanding().analyze("What's the status of claim CL-88213?")
    assert "policy_or_claim_number" in result.entities
    assert "CL-88213" in result.entities["policy_or_claim_number"]


def test_extracts_date_entity():
    result = RuleBasedQueryUnderstanding().analyze("What happened on 2026-03-14?")
    assert "date" in result.entities
    assert "2026-03-14" in result.entities["date"]


def test_general_intent_for_unmatched_query():
    result = RuleBasedQueryUnderstanding().analyze("aircraft insurance")
    assert result.intent == QueryIntent.GENERAL


def test_suggested_top_k_varies_by_intent():
    definition = RuleBasedQueryUnderstanding().analyze("What is War Risk coverage?")
    procedure = RuleBasedQueryUnderstanding().analyze("How do I file a claim?")
    assert definition.suggested_top_k != procedure.suggested_top_k


class TestGroupEntities:
    """Covers the flat-list -> dict regrouping that Gemini's response goes
    through -- this is exactly the shape that caused the original
    'additionalProperties is only supported in ... Enterprise ... mode'
    failure, so it's worth pinning down on its own."""

    def test_groups_multiple_values_under_the_same_type(self):
        entities = [
            ExtractedEntity(type="date", value="2026-03-14"),
            ExtractedEntity(type="date", value="2026-04-01"),
        ]
        assert group_entities(entities) == {"date": ["2026-03-14", "2026-04-01"]}

    def test_separates_different_types(self):
        entities = [
            ExtractedEntity(type="policy_or_claim_number", value="CL-88213"),
            ExtractedEntity(type="date", value="2026-03-14"),
        ]
        result = group_entities(entities)
        assert result["policy_or_claim_number"] == ["CL-88213"]
        assert result["date"] == ["2026-03-14"]

    def test_empty_list_returns_empty_dict(self):
        assert group_entities([]) == {}