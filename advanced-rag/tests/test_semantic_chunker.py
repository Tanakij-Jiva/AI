from rag_core.chunking.semantic import SemanticChunker, percentile, split_sentences


class TopicFakeEmbeddings:
    """Orthogonal vectors per topic so the boundary has cosine distance 1."""

    def embed_documents(self, texts):
        return [[1.0, 0.0] if "cat" in t.lower() else [0.0, 1.0] for t in texts]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def test_splits_at_topic_boundary():
    text = (
        "Cats sleep for most of the day. A cat grooms itself constantly. "
        "Every cat owner knows the sound of purring. "
        "Quarterly revenue exceeded projections. The finance team reported "
        "strong margins. Budgets are reviewed in January."
    )
    chunker = SemanticChunker(
        TopicFakeEmbeddings(), buffer_size=0, min_chunk_chars=10, max_chunk_chars=5000
    )
    chunks = chunker.split_text(text)
    assert len(chunks) == 2
    assert "cat" in chunks[0].lower()
    assert "revenue" in chunks[1].lower()
    assert "revenue" not in chunks[0].lower()


def test_single_sentence_passthrough():
    chunker = SemanticChunker(TopicFakeEmbeddings())
    assert chunker.split_text("Just one sentence.") == ["Just one sentence."]
    assert chunker.split_text("   ") == []


def test_small_chunks_merge_forward():
    chunker = SemanticChunker(
        TopicFakeEmbeddings(), buffer_size=0, min_chunk_chars=10_000
    )
    text = "Cats nap. Cats purr. Revenue grew. Margins held."
    chunks = chunker.split_text(text)
    assert len(chunks) == 1  # everything below min size merges into one chunk


def test_sentence_splitting():
    assert split_sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]
    assert split_sentences("Para one.\n\nPara two") == ["Para one.", "Para two"]


def test_percentile_interpolation():
    assert percentile([0.0, 1.0], 50) == 0.5
    assert percentile([], 90) == 0.0
