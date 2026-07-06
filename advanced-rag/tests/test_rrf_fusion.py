from rag_core.retrieval.hybrid import HybridRetriever


def test_item_in_multiple_channels_outranks_single_channel_top():
    dense = ["a", "b", "c"]
    sparse = ["b", "d"]
    graph = ["b"]
    fused = HybridRetriever.rrf_fuse([dense, sparse, graph], k=60)
    assert fused[0][0] == "b"


def test_scores_are_descending():
    fused = HybridRetriever.rrf_fuse([["a", "b"], ["b", "c"]], k=60)
    scores = [score for _, score in fused]
    assert scores == sorted(scores, reverse=True)


def test_empty_rankings():
    assert HybridRetriever.rrf_fuse([[], []], k=60) == []


def test_rrf_score_formula():
    fused = dict(HybridRetriever.rrf_fuse([["a"], ["a"]], k=60))
    assert abs(fused["a"] - 2 / 61) < 1e-9
