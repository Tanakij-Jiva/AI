from langchain_core.documents import Document

from rag_core.chunking.parent_child import ParentChildChunker, default_child_splitter


def make_doc(paragraphs: int = 20) -> Document:
    body = "\n\n".join(
        f"Paragraph {i} discusses topic {i} in enough detail to fill space. " * 3
        for i in range(paragraphs)
    )
    return Document(page_content=body, metadata={"title": "Doc", "department": "it"})


def test_children_reference_existing_parents():
    chunker = ParentChildChunker(
        child_splitter=default_child_splitter(200, 20),
        parent_chunk_size=800,
        parent_chunk_overlap=80,
    )
    parents, children = chunker.split([make_doc()])
    assert parents and children
    parent_ids = {p.metadata["parent_id"] for p in parents}
    assert all(c.metadata["parent_id"] in parent_ids for c in children)


def test_children_are_smaller_and_metadata_propagates():
    chunker = ParentChildChunker(
        child_splitter=default_child_splitter(200, 20),
        parent_chunk_size=800,
        parent_chunk_overlap=80,
    )
    parents, children = chunker.split([make_doc()])
    max_parent = max(len(p.page_content) for p in parents)
    max_child = max(len(c.page_content) for c in children)
    assert max_child < max_parent
    assert all(c.metadata["department"] == "it" for c in children)
    assert all("chunk_id" in c.metadata for c in children)


def test_chunk_ids_unique():
    chunker = ParentChildChunker(
        child_splitter=default_child_splitter(200, 20),
        parent_chunk_size=800,
        parent_chunk_overlap=80,
    )
    _, children = chunker.split([make_doc()])
    ids = [c.metadata["chunk_id"] for c in children]
    assert len(ids) == len(set(ids))
