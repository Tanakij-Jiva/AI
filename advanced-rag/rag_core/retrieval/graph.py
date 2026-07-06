"""Graph-RAG channel backed by Neo4j.

Ingestion has the LLM extract (entity)-[predicate]->(entity) triples from each
parent chunk (structured output, temperature 0) and MERGEs them into Neo4j
with provenance edges back to the source chunks. Retrieval extracts the
entities named in the question, expands their neighbourhood, and returns both
human-readable facts for the prompt and the supporting parent-chunk IDs for
rank fusion — catching multi-hop, relationship-shaped questions that pure
similarity search misses.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from rag_core.config import Settings
from rag_core.prompts.templates import GRAPH_EXTRACTION_PROMPT, QUERY_ENTITY_PROMPT
from rag_core.retrieval.types import GraphHit

logger = logging.getLogger(__name__)


class GraphEntity(BaseModel):
    name: str
    type: str = "Concept"


class GraphRelation(BaseModel):
    subject: str
    predicate: str
    object: str


class ExtractedGraph(BaseModel):
    entities: list[GraphEntity] = Field(default_factory=list)
    relations: list[GraphRelation] = Field(default_factory=list)


class QueryEntities(BaseModel):
    entities: list[str] = Field(default_factory=list)


class Neo4jGraphStore:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._driver: Any = None

    @property
    def driver(self) -> Any:
        if self._driver is None:
            from neo4j import GraphDatabase

            self._driver = GraphDatabase.driver(
                self._settings.neo4j_uri,
                auth=(self._settings.neo4j_user, self._settings.neo4j_password),
            )
        return self._driver

    def upsert_graph(self, parent_id: str, graph: ExtractedGraph) -> None:
        entities = {e.name.strip(): e for e in graph.entities if e.name.strip()}
        # Relation endpoints must exist as entities even if the extractor
        # listed them only inside a relation.
        for relation in graph.relations:
            for name in (relation.subject.strip(), relation.object.strip()):
                if name and name not in entities:
                    entities[name] = GraphEntity(name=name)

        with self.driver.session() as session:
            session.run("MERGE (:Chunk {id: $parent_id})", parent_id=parent_id)
            if entities:
                session.run(
                    """
                    UNWIND $entities AS ent
                    MERGE (e:Entity {name: ent.name})
                    ON CREATE SET e.type = ent.type
                    WITH e
                    MATCH (c:Chunk {id: $parent_id})
                    MERGE (e)-[:MENTIONED_IN]->(c)
                    """,
                    entities=[e.model_dump() for e in entities.values()],
                    parent_id=parent_id,
                )
            relations = [
                r.model_dump()
                for r in graph.relations
                if r.subject.strip() and r.object.strip() and r.predicate.strip()
            ]
            if relations:
                session.run(
                    """
                    UNWIND $relations AS rel
                    MATCH (a:Entity {name: rel.subject})
                    MATCH (b:Entity {name: rel.object})
                    MERGE (a)-[r:RELATES_TO {predicate: rel.predicate}]->(b)
                    """,
                    relations=relations,
                )

    def query_entities(self, names: list[str], limit: int) -> list[GraphHit]:
        names = [n.strip() for n in names if n.strip()]
        if not names:
            return []
        with self.driver.session() as session:
            result = session.run(
                """
                UNWIND $names AS name
                MATCH (e:Entity) WHERE toLower(e.name) CONTAINS toLower(name)
                MATCH (e)-[r:RELATES_TO]-(other:Entity)
                WITH DISTINCT r, startNode(r) AS subj, endNode(r) AS obj
                OPTIONAL MATCH (subj)-[:MENTIONED_IN]->(c:Chunk)
                RETURN subj.name AS subject, r.predicate AS predicate,
                       obj.name AS object, collect(DISTINCT c.id) AS chunk_ids
                LIMIT $limit
                """,
                names=names,
                limit=limit,
            )
            hits: list[GraphHit] = []
            for record in result:
                fact = f"{record['subject']} —[{record['predicate']}]→ {record['object']}"
                hits.append(
                    GraphHit(fact=fact, parent_ids=tuple(record["chunk_ids"] or ()))
                )
            return hits

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()


_CAPITALIZED = re.compile(r"\b[A-Z][A-Za-z0-9-]{2,}\b")


class GraphRAG:
    """LLM-driven extraction + Neo4j traversal, packaged as one channel."""

    def __init__(self, store: Neo4jGraphStore, llm: Any) -> None:
        self._store = store
        # json_schema mode uses Ollama structured outputs — reliable on Llama 3.x.
        self._extract_chain = GRAPH_EXTRACTION_PROMPT | llm.with_structured_output(
            ExtractedGraph, method="json_schema"
        )
        self._entity_chain = QUERY_ENTITY_PROMPT | llm.with_structured_output(
            QueryEntities, method="json_schema"
        )

    def ingest(self, parent: Document) -> bool:
        try:
            graph = self._extract_chain.invoke({"text": parent.page_content})
            self._store.upsert_graph(parent.metadata["parent_id"], graph)
            return True
        except Exception:
            logger.exception("graph extraction failed for one chunk; continuing")
            return False

    def retrieve(self, question: str, top_k: int) -> list[GraphHit]:
        try:
            extracted = self._entity_chain.invoke({"question": question})
            names = extracted.entities
        except Exception:
            logger.warning("entity extraction failed; falling back to heuristic")
            names = _CAPITALIZED.findall(question)
        try:
            return self._store.query_entities(names, top_k)
        except Exception:
            logger.exception("graph query failed; returning no graph hits")
            return []
