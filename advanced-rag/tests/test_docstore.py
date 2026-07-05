from langchain_core.documents import Document

from rag_core.stores.docstore import SQLiteDocStore


def make_store():
    store = SQLiteDocStore(":memory:")
    parents = [
        Document(page_content="parent one", metadata={"parent_id": "p1", "d": "it"}),
        Document(page_content="parent two", metadata={"parent_id": "p2", "d": "hr"}),
    ]
    children = [
        Document(
            page_content="child a",
            metadata={"chunk_id": "c1", "parent_id": "p1", "d": "it"},
        ),
        Document(
            page_content="child b",
            metadata={"chunk_id": "c2", "parent_id": "p2", "d": "hr"},
        ),
    ]
    store.add_parents(parents)
    store.add_children(children)
    return store


def test_roundtrip_parents():
    store = make_store()
    parents = store.get_parents(["p1", "p2", "missing"])
    assert set(parents) == {"p1", "p2"}
    assert parents["p1"].page_content == "parent one"
    assert parents["p2"].metadata["d"] == "hr"


def test_iter_children_for_bm25_rebuild():
    store = make_store()
    records = store.iter_children()
    assert {r.chunk_id for r in records} == {"c1", "c2"}
    assert all(r.parent_id and r.text and isinstance(r.metadata, dict) for r in records)


def test_upsert_replaces():
    store = make_store()
    store.add_parents(
        [Document(page_content="parent one v2", metadata={"parent_id": "p1"})]
    )
    assert store.counts()["parents"] == 2
    assert store.get_parents(["p1"])["p1"].page_content == "parent one v2"
