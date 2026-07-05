"""SQLite-backed document store for parent-child chunking.

Parents are the large context windows served to the LLM; children are the
small indexed units. Persisting both lets the BM25 index rebuild from disk on
startup and lets retrieval resolve child hits back to parents without a
round-trip to the vector store.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document


@dataclass(frozen=True)
class ChildRecord:
    chunk_id: str
    parent_id: str
    text: str
    metadata: dict


class SQLiteDocStore:
    def __init__(self, path: str = ":memory:") -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS parents (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    metadata TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS children (
                    id TEXT PRIMARY KEY,
                    parent_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_children_parent ON children (parent_id);
                """
            )
            self._conn.commit()

    def add_parents(self, parents: Iterable[Document]) -> int:
        rows = [
            (doc.metadata["parent_id"], doc.page_content, json.dumps(doc.metadata))
            for doc in parents
        ]
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO parents (id, content, metadata) VALUES (?, ?, ?)",
                rows,
            )
            self._conn.commit()
        return len(rows)

    def add_children(self, children: Iterable[Document]) -> int:
        rows = [
            (
                doc.metadata["chunk_id"],
                doc.metadata["parent_id"],
                doc.page_content,
                json.dumps(doc.metadata),
            )
            for doc in children
        ]
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO children (id, parent_id, content, metadata) "
                "VALUES (?, ?, ?, ?)",
                rows,
            )
            self._conn.commit()
        return len(rows)

    def get_parents(self, parent_ids: list[str]) -> dict[str, Document]:
        if not parent_ids:
            return {}
        placeholders = ",".join("?" for _ in parent_ids)
        with self._lock:
            cursor = self._conn.execute(
                f"SELECT id, content, metadata FROM parents WHERE id IN ({placeholders})",
                parent_ids,
            )
            rows = cursor.fetchall()
        return {
            row[0]: Document(page_content=row[1], metadata=json.loads(row[2]))
            for row in rows
        }

    def iter_children(self) -> list[ChildRecord]:
        with self._lock:
            cursor = self._conn.execute(
                "SELECT id, parent_id, content, metadata FROM children"
            )
            rows = cursor.fetchall()
        return [
            ChildRecord(chunk_id=r[0], parent_id=r[1], text=r[2], metadata=json.loads(r[3]))
            for r in rows
        ]

    def counts(self) -> dict[str, int]:
        with self._lock:
            parents = self._conn.execute("SELECT COUNT(*) FROM parents").fetchone()[0]
            children = self._conn.execute("SELECT COUNT(*) FROM children").fetchone()[0]
        return {"parents": parents, "children": children}

    def close(self) -> None:
        with self._lock:
            self._conn.close()
