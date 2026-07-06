"""Parent-child chunking (small-to-big retrieval).

Small *child* chunks are what gets embedded and matched — precise vectors with
a single idea each — while large *parent* chunks are what gets handed to the
LLM, so the generator sees the surrounding context of every hit. Children
carry a ``parent_id`` pointer; retrieval resolves children back to deduplicated
parents via the docstore.
"""

from __future__ import annotations

from typing import Protocol
from uuid import uuid4

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class TextSplitterLike(Protocol):
    def split_text(self, text: str) -> list[str]: ...


class ParentChildChunker:
    def __init__(
        self,
        *,
        child_splitter: TextSplitterLike,
        parent_chunk_size: int = 2000,
        parent_chunk_overlap: int = 200,
    ) -> None:
        self.parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_chunk_size,
            chunk_overlap=parent_chunk_overlap,
        )
        self.child_splitter = child_splitter

    def split(self, documents: list[Document]) -> tuple[list[Document], list[Document]]:
        """Return ``(parents, children)``.

        Parent metadata carries ``parent_id``; child metadata carries both
        ``chunk_id`` and ``parent_id`` plus the source document metadata so
        hard metadata filters apply at the child (index) level too.
        """
        parents: list[Document] = []
        children: list[Document] = []
        for doc in documents:
            for parent_text in self.parent_splitter.split_text(doc.page_content):
                parent_id = str(uuid4())
                parents.append(
                    Document(
                        page_content=parent_text,
                        metadata={**doc.metadata, "parent_id": parent_id},
                    )
                )
                for child_text in self.child_splitter.split_text(parent_text):
                    children.append(
                        Document(
                            page_content=child_text,
                            metadata={
                                **doc.metadata,
                                "chunk_id": str(uuid4()),
                                "parent_id": parent_id,
                            },
                        )
                    )
        return parents, children


def default_child_splitter(chunk_size: int = 400, chunk_overlap: int = 50) -> TextSplitterLike:
    """Fixed-size fallback child splitter, used when semantic chunking is off."""
    return RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
