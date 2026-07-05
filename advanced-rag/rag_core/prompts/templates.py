"""Context-aware prompt templates.

The answer prompt is the main hallucination mitigation besides retrieval
quality itself: it hard-scopes the model to the retrieved context, requires
inline source citations, and mandates an explicit "not in the knowledge base"
response instead of a guess — directly protecting the RAGAS faithfulness and
answer-relevance scores.
"""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

GROUNDED_SYSTEM_PROMPT = """\
You are an enterprise knowledge assistant answering questions strictly from the
company knowledge base.

Rules:
1. Answer using ONLY the information inside <context>. Do not use outside
   knowledge, and never invent facts, names, numbers, dates, or policies.
2. Cite the sources you used inline with their tags, e.g. [S1] or [S2][S3].
3. If the context does not contain enough information to answer, reply that the
   knowledge base does not cover it and, when helpful, say what is missing.
   Never guess.
4. Personally identifiable information in the context or conversation may be
   masked (e.g. [REDACTED_EMAIL]). Keep such tokens masked — never attempt to
   reconstruct or infer the underlying value.
5. Knowledge-graph facts, when present, describe relationships extracted from
   the same documents; you may use them, citing the related source when known.
6. Be direct and concise. Lead with the answer, then supporting detail.
"""

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", GROUNDED_SYSTEM_PROMPT),
        MessagesPlaceholder("history"),
        ("human", "<context>\n{context}\n</context>\n\nQuestion: {question}"),
    ]
)

CONDENSE_QUESTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Given the conversation so far, rewrite the user's latest message as a "
            "fully self-contained question for a document search engine. Resolve "
            "pronouns and references to earlier turns. Preserve masked PII tokens "
            "verbatim. Return ONLY the rewritten question, nothing else.",
        ),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)

GRAPH_EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You extract a knowledge graph from enterprise documentation. Identify "
            "the concrete entities (systems, teams, people roles, policies, "
            "products, locations) and the factual relationships between them. Use "
            "short canonical entity names and concise verb-phrase predicates "
            "(e.g. 'owned_by', 'depends_on', 'requires'). Only extract facts "
            "stated in the text.",
        ),
        ("human", "Extract the entities and relations from this text:\n\n{text}"),
    ]
)

QUERY_ENTITY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "List the named entities (systems, teams, policies, products, people "
            "roles, locations) mentioned or implied in the user's question, for "
            "looking them up in a knowledge graph. Return at most 5.",
        ),
        ("human", "{question}"),
    ]
)
