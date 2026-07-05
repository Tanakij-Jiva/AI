from rag_core.retrieval.bm25 import BM25Index, tokenize
from rag_core.retrieval.filters import MetadataFilter
from rag_core.stores.docstore import ChildRecord


def make_index():
    index = BM25Index()
    index.rebuild(
        [
            ChildRecord(
                "c1", "p1", "VPN access requires hardware-key MFA", {"d": "it"}
            ),
            ChildRecord(
                "c2", "p2", "Expense reports are handled in Workday", {"d": "hr"}
            ),
            ChildRecord(
                "c3", "p3", "The VPN service is Acme SecureTunnel", {"d": "it"}
            ),
        ]
    )
    return index


def test_lexical_match_ranks_relevant_chunks():
    hits = make_index().search("VPN MFA", top_k=3)
    assert hits
    assert hits[0].chunk_id == "c1"
    assert all(hit.source == "bm25" for hit in hits)


def test_hard_filter_excludes_out_of_scope():
    hits = make_index().search(
        "VPN", top_k=5, metadata_filter=MetadataFilter(equals={"d": "hr"})
    )
    assert hits == []


def test_empty_index_returns_nothing():
    assert BM25Index().search("anything", top_k=5) == []


def test_tokenizer_normalizes():
    assert tokenize("Hardware-Key MFA!") == ["hardware", "key", "mfa"]
