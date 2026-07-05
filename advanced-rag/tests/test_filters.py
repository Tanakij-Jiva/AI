from rag_core.retrieval.filters import MetadataFilter, RangeCondition


def test_equals():
    flt = MetadataFilter(equals={"department": "it-security"})
    assert flt.matches({"department": "it-security", "x": 1})
    assert not flt.matches({"department": "people-ops"})
    assert not flt.matches({})


def test_any_of():
    flt = MetadataFilter(any_of={"doc_type": ["policy", "runbook"]})
    assert flt.matches({"doc_type": "policy"})
    assert not flt.matches({"doc_type": "guide"})


def test_range():
    flt = MetadataFilter(ranges={"year": RangeCondition(gte=2023, lte=2025)})
    assert flt.matches({"year": 2024})
    assert not flt.matches({"year": 2020})
    assert not flt.matches({"year": "2024"})  # non-numeric never passes a range
    assert not flt.matches({})


def test_combined_conditions_are_conjunctive():
    flt = MetadataFilter(
        equals={"department": "it"},
        any_of={"doc_type": ["policy"]},
    )
    assert flt.matches({"department": "it", "doc_type": "policy"})
    assert not flt.matches({"department": "it", "doc_type": "guide"})


def test_is_empty():
    assert MetadataFilter().is_empty()
    assert MetadataFilter().to_qdrant() is None
    assert not MetadataFilter(equals={"a": 1}).is_empty()
