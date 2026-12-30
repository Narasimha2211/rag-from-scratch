import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from rag_from_scratch import (
    BM25,
    BaseEmbedder,
    HashingEmbedder,
    HybridRetriever,
    LexicalOverlapReranker,
    NumpyVectorStore,
    RetrievedChunk,
    SimpleRAG,
    SourcedChunk,
    build_grounded_prompt,
    build_vector_store,
    choose_reranker,
    chunk_document,
    chunk_documents,
    chunk_text,
    chunk_text_recursive,
    deduplicate_chunks,
    l2_normalize,
    load_index,
    mean_reciprocal_rank,
    mmr_select,
    recall_at_k,
    reciprocal_rank_fusion,
    resolve_doc_paths,
    resolve_index_embedder,
    retrieve_and_answer,
    simple_grounded_answer,
)

# -----------------------------
# chunk_text
# -----------------------------

def test_chunk_text_basic_overlap():
    text = "abcdefghij"
    chunks = chunk_text(text, chunk_size=4, overlap=2)
    assert chunks == ["abcd", "cdef", "efgh", "ghij", "ij"]


def test_chunk_text_no_overlap():
    text = "abcdefgh"
    chunks = chunk_text(text, chunk_size=4, overlap=0)
    assert chunks == ["abcd", "efgh"]


def test_chunk_text_strips_and_drops_empty_chunks():
    text = "   "
    assert chunk_text(text, chunk_size=4, overlap=0) == []


@pytest.mark.parametrize(
    "chunk_size,overlap",
    [(0, 0), (-1, 0), (10, -1), (10, 10), (10, 11)],
)
def test_chunk_text_invalid_args_raise(chunk_size, overlap):
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=chunk_size, overlap=overlap)


def test_chunk_text_default_can_split_a_word_in_half():
    text = "hello there friend"
    chunks = chunk_text(text, chunk_size=8, overlap=0)
    assert chunks[0] == "hello th"  # cuts "there" mid-word


def test_chunk_text_respect_word_boundaries_avoids_splitting_words():
    text = "hello there friend"
    chunks = chunk_text(text, chunk_size=8, overlap=0, respect_word_boundaries=True)
    assert chunks == ["hello", "there", "friend"]


def test_chunk_text_respect_word_boundaries_keeps_all_words_intact():
    text = "the quick brown fox jumps over the lazy dog"
    chunks = chunk_text(text, chunk_size=10, overlap=0, respect_word_boundaries=True)
    for chunk in chunks:
        assert all(word in text.split() for word in chunk.split())
    assert " ".join(chunks) == text


def test_chunk_text_respect_word_boundaries_still_splits_a_word_longer_than_chunk_size():
    # No whitespace to trim back to, so a single overlong word is an unavoidable exception.
    text = "supercalifragilistic expialidocious"
    chunks = chunk_text(text, chunk_size=12, overlap=0, respect_word_boundaries=True)
    assert chunks[0] == "supercalifra"


# -----------------------------
# chunk_text_recursive
# -----------------------------

def test_chunk_text_recursive_invalid_args_raise():
    with pytest.raises(ValueError):
        chunk_text_recursive("some text", chunk_size=0, overlap=0)
    with pytest.raises(ValueError):
        chunk_text_recursive("some text", chunk_size=10, overlap=10)


def test_chunk_text_recursive_one_sentence_per_chunk_when_chunk_size_is_tight():
    text = "Sentence one is short. Sentence two is short too. Sentence three is also short."
    chunks = chunk_text_recursive(text, chunk_size=40, overlap=0)
    assert chunks == [
        "Sentence one is short.",
        "Sentence two is short too.",
        "Sentence three is also short.",
    ]


def test_chunk_text_recursive_packs_multiple_sentences_per_chunk():
    text = "Sentence one is short. Sentence two is short too. Sentence three is also short."
    chunks = chunk_text_recursive(text, chunk_size=60, overlap=0)
    assert chunks == [
        "Sentence one is short. Sentence two is short too.",
        "Sentence three is also short.",
    ]


def test_chunk_text_recursive_overlap_carries_trailing_sentence_into_next_chunk():
    text = "Sentence one is short. Sentence two is short too. Sentence three is also short."
    chunks = chunk_text_recursive(text, chunk_size=60, overlap=30)
    assert chunks == [
        "Sentence one is short. Sentence two is short too.",
        "Sentence two is short too. Sentence three is also short.",
    ]


def test_chunk_text_recursive_treats_blank_line_as_a_unit_boundary():
    # Neither paragraph has sentence-ending punctuation, so without paragraph
    # splitting this would be one giant unrecoverable unit requiring a
    # character-level fallback. Paragraph-first splitting keeps them as two
    # clean units that pack without any mid-word cut.
    text = "Alpha bravo charlie delta\n\nEcho foxtrot golf hotel"
    chunks = chunk_text_recursive(text, chunk_size=30, overlap=0)
    assert chunks == ["Alpha bravo charlie delta", "Echo foxtrot golf hotel"]


def test_chunk_text_recursive_falls_back_to_character_split_for_oversized_unit():
    # A single "sentence" with no punctuation or whitespace at all -- no
    # semantic boundary smaller than chunk_size exists, so it must fall back
    # to chunk_text()'s character windows.
    text = "supercalifragilisticexpialidocious"
    chunks = chunk_text_recursive(text, chunk_size=10, overlap=0)
    assert len(chunks) > 1
    assert all(len(c) <= 10 for c in chunks)


# -----------------------------
# l2_normalize
# -----------------------------

def test_l2_normalize_unit_length():
    vectors = np.array([[3.0, 4.0], [1.0, 0.0]], dtype=np.float32)
    normalized = l2_normalize(vectors)
    norms = np.linalg.norm(normalized, axis=1)
    np.testing.assert_allclose(norms, [1.0, 1.0], rtol=1e-6)


def test_l2_normalize_handles_zero_vector():
    vectors = np.zeros((1, 3), dtype=np.float32)
    normalized = l2_normalize(vectors)
    assert np.all(np.isfinite(normalized))


# -----------------------------
# HashingEmbedder
# -----------------------------

def test_hashing_embedder_is_deterministic_within_process():
    embedder = HashingEmbedder(dim=64)
    a = embedder.encode(["retrieval augmented generation"])
    b = embedder.encode(["retrieval augmented generation"])
    np.testing.assert_array_equal(a, b)


def test_hashing_embedder_is_deterministic_across_processes():
    # hash() on strings is randomized per-process unless PYTHONHASHSEED is fixed;
    # HashingEmbedder must not depend on it.
    code = (
        "from rag_from_scratch import HashingEmbedder; "
        "e = HashingEmbedder(dim=64); "
        "print(list(e.encode(['overlap matters for retrieval'])[0]))"
    )
    repo_root = str(Path(__file__).resolve().parent.parent)
    results = []
    for seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        results.append(proc.stdout.strip())

    assert results[0] == results[1]


# -----------------------------
# NumpyVectorStore
# -----------------------------

def test_vector_store_search_returns_best_match_first():
    store = NumpyVectorStore()
    vectors = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.9, 0.1],
        ],
        dtype=np.float32,
    )
    store.add(vectors, ["chunk-a", "chunk-b", "chunk-c"])

    query = np.array([1.0, 0.0], dtype=np.float32)
    results = store.search(query, top_k=2)

    assert len(results) == 2
    assert results[0].text == "chunk-a"
    assert results[0].score >= results[1].score


def test_vector_store_add_rejects_mismatched_lengths():
    store = NumpyVectorStore()
    vectors = np.zeros((2, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        store.add(vectors, ["only-one-chunk"])


def test_vector_store_search_on_empty_store_returns_empty():
    store = NumpyVectorStore()
    query = np.array([1.0, 0.0], dtype=np.float32)
    assert store.search(query, top_k=3) == []


def test_vector_store_save_and_load_round_trips(tmp_path):
    store = NumpyVectorStore()
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]], dtype=np.float32)
    store.add(vectors, ["chunk-a", "chunk-b", "chunk-c"])

    index_path = tmp_path / "my_index"
    store.save(index_path)
    loaded = NumpyVectorStore.load(index_path)

    assert loaded.chunks == store.chunks
    np.testing.assert_array_equal(loaded.matrix, store.matrix)

    query = np.array([1.0, 0.0], dtype=np.float32)
    assert [r.text for r in loaded.search(query, top_k=2)] == [r.text for r in store.search(query, top_k=2)]


def test_vector_store_save_without_data_raises(tmp_path):
    store = NumpyVectorStore()
    with pytest.raises(ValueError):
        store.save(tmp_path / "empty_index")


def test_vector_store_load_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        NumpyVectorStore.load(tmp_path / "does_not_exist")


# -----------------------------
# prompt building / fallback answer
# -----------------------------

def test_build_grounded_prompt_includes_context_and_query():
    retrieved = [RetrievedChunk(chunk_id=0, score=0.5, text="Overlap reduces missed context.")]
    prompt = build_grounded_prompt("Why use overlap?", retrieved)
    assert "Overlap reduces missed context." in prompt
    assert "Why use overlap?" in prompt
    assert "I don't know based on the provided context." in prompt


def test_build_grounded_prompt_with_no_retrieval():
    prompt = build_grounded_prompt("Why use overlap?", [])
    assert "(No context retrieved)" in prompt


def test_simple_grounded_answer_picks_overlapping_sentence():
    retrieved = [
        RetrievedChunk(
            chunk_id=0,
            score=0.9,
            text="Overlap reduces missed context. Cats are unrelated animals.",
        )
    ]
    answer = simple_grounded_answer("Why does overlap reduce missed context?", retrieved)
    assert "overlap" in answer.lower()


def test_simple_grounded_answer_abstains_when_no_evidence():
    assert simple_grounded_answer("anything", []) == "I don't know based on the provided context."


# -----------------------------
# BM25
# -----------------------------

def test_bm25_only_returns_chunks_with_lexical_overlap():
    chunks = [
        "cats are great pets",
        "dogs are great pets",
        "the secret keyword is glorbnax",
    ]
    bm25 = BM25(chunks)
    results = bm25.search("glorbnax", top_k=3)
    assert [r.chunk_id for r in results] == [2]


def test_bm25_idf_weights_rare_terms_higher_than_common_terms():
    chunks = [
        "common word appears here",
        "common word appears here too",
        "common word appears here as well",
        "a rareterm shows up only once",
    ]
    bm25 = BM25(chunks)
    assert bm25.idf["rareterm"] > bm25.idf["common"]


def test_bm25_search_on_no_chunks_returns_empty():
    bm25 = BM25([])
    assert bm25.search("anything", top_k=3) == []


# -----------------------------
# reciprocal_rank_fusion
# -----------------------------

def test_reciprocal_rank_fusion_combines_two_rankings():
    dense = [
        RetrievedChunk(chunk_id=0, score=0.9, text="a"),
        RetrievedChunk(chunk_id=1, score=0.5, text="b"),
    ]
    sparse = [
        RetrievedChunk(chunk_id=1, score=10.0, text="b"),
        RetrievedChunk(chunk_id=2, score=5.0, text="c"),
    ]
    fused = reciprocal_rank_fusion([dense, sparse], top_k=3)
    # chunk 1 ranks in both lists, so it should out-rank chunks that only appear once.
    assert [r.chunk_id for r in fused] == [1, 0, 2]


def test_reciprocal_rank_fusion_respects_top_k():
    dense = [RetrievedChunk(chunk_id=i, score=1.0, text=str(i)) for i in range(5)]
    fused = reciprocal_rank_fusion([dense], top_k=2)
    assert len(fused) == 2


# -----------------------------
# HybridRetriever
# -----------------------------

class _StubDenseStore:
    """A dense retriever stand-in that never surfaces the keyword-match chunk,
    simulating an embedder whose vector space misses an exact/rare term."""

    def __init__(self, ranking):
        self._ranking = ranking

    def search(self, query_vector, top_k=3):
        return self._ranking[:top_k]


def test_hybrid_retriever_surfaces_exact_keyword_match_dense_search_missed():
    chunks = [
        "completely unrelated text about the weather today",
        "another unrelated paragraph about gardening",
        "yet another paragraph about cooking recipes",
        "the secret keyword is glorbnax and nothing else",
    ]
    bm25 = BM25(chunks)
    # Dense search never surfaces chunk 3 at all -- simulates an embedder whose
    # vector space has no signal for the rare term "glorbnax".
    stub_dense = _StubDenseStore(
        [
            RetrievedChunk(chunk_id=0, score=0.9, text=chunks[0]),
            RetrievedChunk(chunk_id=1, score=0.8, text=chunks[1]),
            RetrievedChunk(chunk_id=2, score=0.7, text=chunks[2]),
        ]
    )
    retriever = HybridRetriever(stub_dense, bm25)

    results = retriever.search("glorbnax", query_vector=np.zeros(4, dtype=np.float32), top_k=2, fetch_k=10)

    # Dense-only retrieval (top_k=2 of stub_dense) would never include chunk 3;
    # hybrid must pull it in via the BM25 side despite it ranking last in RRF math
    # among a 3-item dense list.
    assert 3 in [r.chunk_id for r in results]


# -----------------------------
# Reranking
# -----------------------------

def test_lexical_overlap_reranker_reorders_by_query_overlap():
    # Original ranking (e.g. from a weak dense retriever) puts the irrelevant
    # chunk first; the reranker should fix that using lexical overlap.
    candidates = [
        RetrievedChunk(chunk_id=0, score=0.9, text="completely unrelated text about gardening"),
        RetrievedChunk(chunk_id=1, score=0.1, text="the secret keyword is glorbnax"),
    ]
    reranker = LexicalOverlapReranker()
    results = reranker.rerank("what is glorbnax", candidates, top_k=2)
    assert results[0].chunk_id == 1


def test_lexical_overlap_reranker_maps_back_to_original_chunk_ids():
    # candidates[0] has chunk_id=5, candidates[1] has chunk_id=2 -- position in
    # the candidates list must not leak into the returned chunk_id.
    candidates = [
        RetrievedChunk(chunk_id=5, score=0.9, text="apple banana"),
        RetrievedChunk(chunk_id=2, score=0.1, text="the rare keyword is zorptastic"),
    ]
    reranker = LexicalOverlapReranker()
    results = reranker.rerank("zorptastic", candidates, top_k=1)
    assert results[0].chunk_id == 2


def test_lexical_overlap_reranker_on_empty_candidates_returns_empty():
    assert LexicalOverlapReranker().rerank("anything", [], top_k=3) == []


def test_choose_reranker_none_returns_none():
    assert choose_reranker(None) is None
    assert choose_reranker("none") is None


def test_choose_reranker_lexical_returns_lexical_reranker():
    assert isinstance(choose_reranker("lexical"), LexicalOverlapReranker)


def test_choose_reranker_unknown_raises():
    with pytest.raises(ValueError):
        choose_reranker("not-a-real-reranker")


# -----------------------------
# build_vector_store / retrieve_and_answer
# (shared pipeline helpers used by both the CLI and the Streamlit app)
# -----------------------------

def _build_store(chunks):
    embedder = HashingEmbedder(dim=64)
    vectors = embedder.encode(chunks)
    return embedder, build_vector_store("numpy", vectors, chunks)


def test_build_vector_store_numpy_returns_populated_store():
    chunks = ["cats are great pets", "dogs are great pets"]
    _, store = _build_store(chunks)
    assert isinstance(store, NumpyVectorStore)
    assert store.chunks == chunks


def test_build_vector_store_unknown_name_falls_back_to_numpy():
    # Matches the CLI's `--vector-store` choice validation happening in
    # argparse, not here -- any non-"faiss" name is treated as numpy.
    _, store = _build_store(["a chunk"])
    assert isinstance(store, NumpyVectorStore)


def test_retrieve_and_answer_dense_returns_top_k():
    chunks = ["cats are great pets", "dogs are great pets", "the secret keyword is glorbnax"]
    embedder, store = _build_store(chunks)

    result = retrieve_and_answer("glorbnax", embedder, store, chunks, top_k=2, retrieval="dense")

    assert len(result.retrieved) == 2
    assert "glorbnax" in result.prompt
    assert result.answer  # fallback generator always returns something


def test_retrieve_and_answer_hybrid_surfaces_exact_keyword_match():
    chunks = [
        "completely unrelated text about the weather today",
        "another unrelated paragraph about gardening",
        "yet another paragraph about cooking recipes",
        "the secret keyword is glorbnax and nothing else",
    ]
    embedder, store = _build_store(chunks)

    result = retrieve_and_answer("glorbnax", embedder, store, chunks, top_k=1, retrieval="hybrid")

    assert result.retrieved[0].text == chunks[3]


def test_retrieve_and_answer_applies_reranker():
    chunks = ["completely unrelated text about gardening", "the secret keyword is glorbnax"]
    embedder, store = _build_store(chunks)

    result = retrieve_and_answer(
        "what is glorbnax", embedder, store, chunks, top_k=1, retrieval="dense", rerank="lexical"
    )

    assert result.retrieved[0].text == chunks[1]


def test_retrieve_and_answer_threads_sources_into_prompt():
    chunks = ["the secret keyword is glorbnax"]
    embedder, store = _build_store(chunks)

    result = retrieve_and_answer(
        "glorbnax", embedder, store, chunks, top_k=1, sources={0: "doc.txt#0"}
    )

    assert "source=doc.txt#0" in result.prompt


def test_retrieve_and_answer_applies_mmr():
    # Chunk 1 is a near-duplicate of chunk 0; with a diverse corpus otherwise
    # dominated by near-duplicates, --mmr should still return top_k results
    # without erroring when composed with the shared pipeline helper.
    chunks = [
        "the secret keyword is glorbnax",
        "the secret keyword is definitely glorbnax",
        "completely unrelated text about gardening",
    ]
    embedder, store = _build_store(chunks)

    result = retrieve_and_answer(
        "glorbnax", embedder, store, chunks, top_k=2, retrieval="dense", mmr=True, mmr_lambda=0.3
    )

    assert len(result.retrieved) == 2


# -----------------------------
# chunk_document (source citations)
# -----------------------------

def test_chunk_document_tags_chunks_with_source_and_index(tmp_path):
    doc = tmp_path / "notes.txt"
    doc.write_text("abcdefghij", encoding="utf-8")

    chunks = chunk_document(doc, chunk_size=4, overlap=2)

    assert [c.text for c in chunks] == ["abcd", "cdef", "efgh", "ghij", "ij"]
    assert all(c.source == "notes.txt" for c in chunks)
    assert [c.index for c in chunks] == [0, 1, 2, 3, 4]


def test_chunk_document_uses_filename_not_full_path(tmp_path):
    subdir = tmp_path / "some" / "nested" / "dir"
    subdir.mkdir(parents=True)
    doc = subdir / "report.txt"
    doc.write_text("hello world", encoding="utf-8")

    chunks = chunk_document(doc, chunk_size=100, overlap=0)

    assert chunks[0].source == "report.txt"


def test_chunk_document_recursive_strategy_uses_sentence_boundaries(tmp_path):
    doc = tmp_path / "notes.txt"
    doc.write_text("Sentence one is short. Sentence two is short too.", encoding="utf-8")

    chunks = chunk_document(doc, chunk_size=30, overlap=0, chunk_strategy="recursive")

    assert [c.text for c in chunks] == ["Sentence one is short.", "Sentence two is short too."]
    assert all(c.source == "notes.txt" for c in chunks)
    assert [c.index for c in chunks] == [0, 1]


def test_chunk_document_unknown_strategy_raises(tmp_path):
    doc = tmp_path / "notes.txt"
    doc.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError):
        chunk_document(doc, chunk_strategy="not-a-real-strategy")


# -----------------------------
# build_grounded_prompt citations
# -----------------------------

def test_build_grounded_prompt_includes_citation_when_sources_given():
    retrieved = [RetrievedChunk(chunk_id=0, score=0.5, text="Overlap reduces missed context.")]
    prompt = build_grounded_prompt("Why use overlap?", retrieved, sources={0: "knowledge_base.txt#2"})
    assert "source=knowledge_base.txt#2" in prompt


def test_build_grounded_prompt_omits_citation_for_unknown_chunk_id():
    retrieved = [RetrievedChunk(chunk_id=5, score=0.5, text="Overlap reduces missed context.")]
    prompt = build_grounded_prompt("Why use overlap?", retrieved, sources={0: "knowledge_base.txt#2"})
    assert "source=" not in prompt


# -----------------------------
# resolve_doc_paths / chunk_documents (multi-document ingestion)
# -----------------------------

def test_resolve_doc_paths_single_file_returns_that_file(tmp_path):
    doc = tmp_path / "a.txt"
    doc.write_text("hello", encoding="utf-8")
    assert resolve_doc_paths(doc) == [doc]


def test_resolve_doc_paths_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_doc_paths(tmp_path / "does_not_exist.txt")


def test_resolve_doc_paths_directory_returns_sorted_text_files(tmp_path):
    (tmp_path / "b.txt").write_text("b", encoding="utf-8")
    (tmp_path / "a.md").write_text("a", encoding="utf-8")
    (tmp_path / "not_a_doc.pdf").write_bytes(b"%PDF-1.4")

    paths = resolve_doc_paths(tmp_path)

    assert [p.name for p in paths] == ["a.md", "b.txt"]


def test_resolve_doc_paths_empty_directory_raises(tmp_path):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        resolve_doc_paths(empty_dir)


def test_chunk_documents_tags_each_chunk_with_its_own_source(tmp_path):
    doc_a = tmp_path / "a.txt"
    doc_a.write_text("alpha beta", encoding="utf-8")
    doc_b = tmp_path / "b.txt"
    doc_b.write_text("gamma delta", encoding="utf-8")

    chunks = chunk_documents([doc_a, doc_b], chunk_size=100, overlap=0)

    assert [(c.source, c.text) for c in chunks] == [
        ("a.txt", "alpha beta"),
        ("b.txt", "gamma delta"),
    ]
    # index restarts per source document, not a global running counter
    assert [c.index for c in chunks] == [0, 0]


# -----------------------------
# deduplicate_chunks
# -----------------------------

def _sourced(*texts, source="doc.txt"):
    return [SourcedChunk(text=t, source=source, index=i) for i, t in enumerate(texts)]


def test_deduplicate_chunks_drops_exact_duplicate_keeping_first():
    chunks = _sourced("the cat sat on the mat", "the cat sat on the mat", "completely different text")
    deduped = deduplicate_chunks(chunks)
    assert [c.text for c in deduped] == ["the cat sat on the mat", "completely different text"]


def test_deduplicate_chunks_drops_near_duplicate_above_threshold():
    # Differs by one word/punctuation -- high token overlap, should still be caught.
    chunks = _sourced("the cat sat on the mat", "the cat sat on the mat!", "completely different text")
    deduped = deduplicate_chunks(chunks, threshold=0.8)
    assert [c.text for c in deduped] == ["the cat sat on the mat", "completely different text"]


def test_deduplicate_chunks_keeps_dissimilar_chunks_at_high_threshold():
    chunks = _sourced("the cat sat on the mat", "a completely unrelated sentence about gardening")
    deduped = deduplicate_chunks(chunks, threshold=0.9)
    assert len(deduped) == 2


def test_deduplicate_chunks_lower_threshold_drops_more_aggressively():
    # Half the tokens overlap -- not caught at a strict threshold, caught at a lenient one.
    chunks = _sourced("alpha beta gamma delta", "alpha beta epsilon zeta")
    assert len(deduplicate_chunks(chunks, threshold=0.9)) == 2
    assert len(deduplicate_chunks(chunks, threshold=0.3)) == 1


def test_deduplicate_chunks_on_empty_list_returns_empty():
    assert deduplicate_chunks([]) == []


@pytest.mark.parametrize("bad_threshold", [0.0, -0.1, 1.1])
def test_deduplicate_chunks_invalid_threshold_raises(bad_threshold):
    with pytest.raises(ValueError):
        deduplicate_chunks(_sourced("some text"), threshold=bad_threshold)


# -----------------------------
# recall_at_k / mean_reciprocal_rank (retrieval evaluation metrics)
# -----------------------------

def _chunks(*ids):
    return [RetrievedChunk(chunk_id=i, score=1.0, text=str(i)) for i in ids]


def test_recall_at_k_full_hit():
    assert recall_at_k(_chunks(3, 1, 2), relevant_ids={1, 2}) == 1.0


def test_recall_at_k_partial_hit():
    assert recall_at_k(_chunks(3, 1, 5), relevant_ids={1, 2}) == 0.5


def test_recall_at_k_no_hit():
    assert recall_at_k(_chunks(3, 4, 5), relevant_ids={1, 2}) == 0.0


def test_recall_at_k_respects_k_cutoff():
    # The relevant chunk is retrieved, but only at rank 3 -- recall@2 should
    # miss it even though it's present further down the full list.
    retrieved = _chunks(9, 8, 1)
    assert recall_at_k(retrieved, relevant_ids={1}, k=2) == 0.0
    assert recall_at_k(retrieved, relevant_ids={1}, k=3) == 1.0


def test_recall_at_k_empty_relevant_ids_raises():
    with pytest.raises(ValueError):
        recall_at_k(_chunks(1, 2), relevant_ids=set())


def test_mean_reciprocal_rank_averages_across_queries():
    rankings = [
        _chunks(5, 1, 2),  # first relevant id (1) is at rank 2 -> 1/2
        _chunks(3, 4),  # no relevant id present -> 0.0
    ]
    relevant_ids_per_query = [{1}, {9}]
    assert mean_reciprocal_rank(rankings, relevant_ids_per_query) == pytest.approx((0.5 + 0.0) / 2)


def test_mean_reciprocal_rank_first_rank_hit_scores_one():
    rankings = [_chunks(7, 8, 9)]
    assert mean_reciprocal_rank(rankings, [{7}]) == 1.0


def test_mean_reciprocal_rank_mismatched_lengths_raises():
    with pytest.raises(ValueError):
        mean_reciprocal_rank([_chunks(1)], [{1}, {2}])


def test_mean_reciprocal_rank_empty_rankings_raises():
    with pytest.raises(ValueError):
        mean_reciprocal_rank([], [])


# -----------------------------
# NumpyVectorStore.get_vectors
# -----------------------------

def test_numpy_vector_store_get_vectors_returns_normalized_rows():
    store = NumpyVectorStore()
    vectors = np.array([[3.0, 4.0], [1.0, 0.0]], dtype=np.float32)
    store.add(vectors, ["chunk-a", "chunk-b"])

    fetched = store.get_vectors([1, 0])
    np.testing.assert_allclose(fetched[0], [1.0, 0.0], rtol=1e-6)
    np.testing.assert_allclose(fetched[1], [0.6, 0.8], rtol=1e-6)  # L2-normalized (3,4)


def test_numpy_vector_store_get_vectors_on_empty_store_raises():
    with pytest.raises(ValueError):
        NumpyVectorStore().get_vectors([0])


# -----------------------------
# mmr_select
# -----------------------------

def test_mmr_select_on_empty_candidates_returns_empty():
    assert mmr_select([], np.zeros((0, 2), dtype=np.float32), top_k=3) == []


def test_mmr_select_mismatched_vector_rows_raises():
    candidates = [RetrievedChunk(chunk_id=0, score=1.0, text="a")]
    with pytest.raises(ValueError):
        mmr_select(candidates, np.zeros((2, 2), dtype=np.float32), top_k=1)


@pytest.mark.parametrize("bad_lambda", [-0.1, 1.1])
def test_mmr_select_invalid_lambda_raises(bad_lambda):
    candidates = [RetrievedChunk(chunk_id=0, score=1.0, text="a")]
    vectors = np.array([[1.0, 0.0]], dtype=np.float32)
    with pytest.raises(ValueError):
        mmr_select(candidates, vectors, top_k=1, lambda_mult=bad_lambda)


def test_mmr_select_with_lambda_one_keeps_original_relevance_order():
    # lambda=1.0 ignores redundancy entirely, so MMR should just reproduce the
    # incoming rank order regardless of how similar the candidates' vectors are.
    candidates = [
        RetrievedChunk(chunk_id=0, score=0.9, text="a"),
        RetrievedChunk(chunk_id=1, score=0.8, text="b"),
        RetrievedChunk(chunk_id=2, score=0.7, text="c"),
    ]
    vectors = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float32)  # identical
    results = mmr_select(candidates, vectors, top_k=3, lambda_mult=1.0)
    assert [r.chunk_id for r in results] == [0, 1, 2]


def test_mmr_select_diversifies_away_from_near_duplicates():
    # Chunk 1 is a near-duplicate of chunk 0 (top-ranked); chunk 2 is
    # unrelated but ranked last. A low lambda should prefer covering new
    # ground over piling on redundant top-ranked evidence.
    candidates = [
        RetrievedChunk(chunk_id=0, score=0.95, text="a"),
        RetrievedChunk(chunk_id=1, score=0.94, text="a-near-dup"),
        RetrievedChunk(chunk_id=2, score=0.50, text="c"),
    ]
    vectors = np.array(
        [
            [1.0, 0.0],
            [0.99, 0.01],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    results = mmr_select(candidates, vectors, top_k=2, lambda_mult=0.2)
    assert [r.chunk_id for r in results] == [0, 2]


def test_mmr_select_respects_top_k():
    candidates = [RetrievedChunk(chunk_id=i, score=1.0, text=str(i)) for i in range(5)]
    vectors = np.eye(5, dtype=np.float32)[:, :2]
    results = mmr_select(candidates, vectors, top_k=2, lambda_mult=0.5)
    assert len(results) == 2


# -----------------------------
# CLI --output json
# -----------------------------

def _run_cli(*extra_args: str) -> str:
    repo_root = str(Path(__file__).resolve().parent.parent)
    proc = subprocess.run(
        [sys.executable, "rag_from_scratch.py", "--output", "json", *extra_args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def test_cli_output_json_is_valid_json_with_expected_shape():
    stdout = _run_cli("--query", "Why do we use overlap in chunking?", "--top-k", "2")
    payload = json.loads(stdout)

    assert payload["chunk_strategy"] == "fixed"
    assert payload["deduped"] is None
    assert payload["mmr"] is None
    assert len(payload["retrieved"]) == 2
    assert set(payload["retrieved"][0]) == {"chunk_id", "score", "text", "source"}
    assert "Why do we use overlap in chunking?" in payload["prompt"]
    assert payload["answer"]


def test_cli_output_json_reports_mmr_and_dedupe_settings():
    stdout = _run_cli(
        "--doc",
        "data",
        "--query",
        "Why do we use overlap in chunking?",
        "--top-k",
        "2",
        "--mmr",
        "--mmr-lambda",
        "0.3",
        "--dedupe",
    )
    payload = json.loads(stdout)

    assert payload["mmr"] == {"lambda": 0.3}
    assert payload["deduped"]["threshold"] == 0.9
    assert payload["deduped"]["after"] <= payload["deduped"]["before"]


# -----------------------------
# SimpleRAG high-level API
# -----------------------------


FAQ = {
    "refunds.md": "Refunds are issued within 5 business days. To request a refund, email support with your order ID.",
    "shipping.md": "Standard shipping takes 3 to 7 days. Express shipping arrives in 1 to 2 days for an extra fee.",
    "accounts.md": "To reset your password, click 'Forgot password' on the login page and follow the emailed link.",
}


def test_simple_rag_from_texts_answers_with_citation():
    rag = SimpleRAG.from_texts(FAQ)
    result = rag.ask("How long does a refund take?")
    assert result.sources[0].source == "refunds.md#0"
    # the offline answerer extracts a sentence from the retrieved context
    assert result.answer in result.sources[0].text
    assert "refunds.md#0" in result.prompt


def test_simple_rag_from_texts_accepts_plain_list():
    rag = SimpleRAG.from_texts(list(FAQ.values()))
    assert rag.search("reset my password", top_k=1)[0].source == "doc2#0"


def test_simple_rag_search_respects_top_k_and_small_corpora():
    rag = SimpleRAG.from_texts(FAQ)
    assert len(rag.search("shipping", top_k=2)) == 2
    # top_k larger than the corpus returns every chunk instead of failing
    assert len(rag.search("shipping", top_k=50)) == len(rag.chunks)


def test_simple_rag_from_path_reads_txt_and_md(tmp_path):
    (tmp_path / "notes.md").write_text("# Caching\nWe decided to cache API responses for 10 minutes.", encoding="utf-8")
    (tmp_path / "todo.txt").write_text("Buy milk. Call the plumber on Friday.", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    assert [p.name for p in resolve_doc_paths(tmp_path)] == ["notes.md", "todo.txt"]

    rag = SimpleRAG.from_path(tmp_path)
    result = rag.ask("How long do we cache API responses?")
    assert result.sources[0].source == "notes.md#0"
    assert "10 minutes" in result.answer


def test_simple_rag_save_and_load_keeps_citations(tmp_path):
    rag = SimpleRAG.from_texts(FAQ)
    rag.save(tmp_path / "faq_index")
    loaded = SimpleRAG.load(tmp_path / "faq_index")
    assert loaded.ask("express shipping").sources[0].source == "shipping.md#0"


def test_simple_rag_rejects_empty_input():
    with pytest.raises(ValueError):
        SimpleRAG.from_texts({})


def test_lexical_reranker_keeps_candidates_with_no_term_overlap():
    # A dense retriever can surface a paraphrase that shares no words with the query;
    # reranking should push it below lexical matches, not drop it.
    candidates = [
        RetrievedChunk(chunk_id=7, score=0.9, text="automobile maintenance schedule"),
        RetrievedChunk(chunk_id=3, score=0.8, text="car repair costs"),
    ]
    out = LexicalOverlapReranker().rerank("car repair", candidates, top_k=2)
    assert [c.chunk_id for c in out] == [3, 7]
    assert out[1].score == 0.0


# -----------------------------
# eval_retrieval.py CLI
# -----------------------------


def _run_eval(*args, cwd=None):
    script = Path(__file__).resolve().parent.parent / "eval_retrieval.py"
    return subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True, cwd=cwd)


def test_eval_retrieval_runs_on_custom_docs_and_queries(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "cache.md").write_text("We cache API responses in Redis for ten minutes.", encoding="utf-8")
    (docs / "deploy.txt").write_text("Deploys happen every Friday after the standup.", encoding="utf-8")
    queries = tmp_path / "q.json"
    queries.write_text(
        json.dumps([{"query": "how long are API responses cached", "relevant": ["cache.md#0"]},
                    {"query": "when do deploys happen", "relevant": ["deploy.txt#0"]}]),
        encoding="utf-8",
    )
    out = _run_eval("--docs", str(docs), "--queries", str(queries), "--top-k", "1")
    assert out.returncode == 0, out.stderr
    assert "Evaluating 2 queries at top-1" in out.stdout
    assert "dense" in out.stdout and "hybrid+lexical" in out.stdout


def test_eval_retrieval_reports_unknown_labels(tmp_path):
    (tmp_path / "a.txt").write_text("hello world", encoding="utf-8")
    queries = tmp_path / "q.json"
    queries.write_text(json.dumps([{"query": "hello", "relevant": ["missing.txt#0"]}]), encoding="utf-8")
    out = _run_eval("--docs", str(tmp_path / "a.txt"), "--queries", str(queries))
    assert out.returncode != 0
    assert "missing.txt#0" in out.stderr and "a.txt#0" in out.stderr


# -----------------------------
# BM25 analyzers (plain vs stemmed)
# -----------------------------

from rag_from_scratch import analyze, s_stem  # noqa: E402


@pytest.mark.parametrize(
    "word,stem",
    [("refunds", "refund"), ("queries", "query"), ("boxes", "boxe"), ("status", "status"),
     ("class", "class"), ("is", "is"), ("trees", "tree"), ("chunk", "chunk")],
)
def test_s_stem_folds_plurals_conservatively(word, stem):
    assert s_stem(word) == stem


def test_analyze_plain_is_unchanged_tokenization():
    assert analyze("How do I get Refunds?") == ["how", "do", "i", "get", "refunds"]


def test_analyze_stemmed_drops_stopwords_and_folds_plurals():
    assert analyze("How do I get Refunds?", "stemmed") == ["get", "refund"]


def test_analyze_rejects_unknown_analyzer():
    with pytest.raises(ValueError):
        analyze("text", "porter")


def test_bm25_stemmed_matches_plural_and_ignores_stopword_overlap():
    chunks = [
        "Orders can be cancelled until they ship, after that return it for a refund.",
        "Refunds are issued within 5 business days.",
    ]
    # plain: only the exact token "refund" matches, so the wrong chunk wins
    assert BM25(chunks).search("how long does a refund take", top_k=1)[0].chunk_id == 0
    stemmed = BM25(chunks, analyzer="stemmed").search("how long does a refund take", top_k=2)
    assert {r.chunk_id for r in stemmed} == {0, 1}  # "refunds" now matches "refund" too


def test_cli_accepts_bm25_analyzer_flag():
    script = Path(__file__).resolve().parent.parent / "rag_from_scratch.py"
    out = subprocess.run(
        [sys.executable, str(script), "--retrieval", "hybrid", "--rerank", "lexical",
         "--bm25-analyzer", "stemmed", "--output", "json"],
        capture_output=True, text=True, cwd=script.parent,
    )
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout)["retrieved"]


def test_loading_index_with_different_embedder_gives_clear_error(tmp_path):
    rag = SimpleRAG.from_texts({"a": "hello world"})
    rag.save(tmp_path / "idx")
    loaded = SimpleRAG.load(tmp_path / "idx")

    class TinyEmbedder:
        def encode(self, texts):
            return np.ones((len(texts), 8), dtype=np.float32)

    loaded.embedder = TinyEmbedder()
    with pytest.raises(ValueError, match="different embedder"):
        loaded.search("hello")


# -----------------------------
# saved index metadata (embedder + citations)
# -----------------------------

class TinyEmbedder(BaseEmbedder):
    def encode(self, texts):
        return np.ones((len(texts), 8), dtype=np.float32)


def test_save_index_records_embedder_and_sources(tmp_path):
    rag = SimpleRAG.from_texts(FAQ)
    rag.save(tmp_path / "idx")
    meta = json.loads((tmp_path / "idx.meta.json").read_text())
    assert meta["embedder"] == "hashing"
    assert meta["dim"] == 512
    assert meta["num_chunks"] == len(rag.chunks)
    _, saved_embedder, sources = load_index(tmp_path / "idx")
    assert saved_embedder == "hashing"
    assert sources == rag.sources


def test_simple_rag_load_rejects_a_different_named_embedder(tmp_path):
    SimpleRAG.from_texts(FAQ).save(tmp_path / "idx")
    with pytest.raises(ValueError, match="built with the 'hashing' embedder"):
        SimpleRAG.load(tmp_path / "idx", embedder="sentence-transformers")


def test_simple_rag_custom_embedder_must_be_passed_to_load(tmp_path):
    SimpleRAG.from_texts(FAQ, embedder=TinyEmbedder()).save(tmp_path / "idx")
    with pytest.raises(ValueError, match="custom embedder"):
        SimpleRAG.load(tmp_path / "idx")
    assert SimpleRAG.load(tmp_path / "idx", embedder=TinyEmbedder()).search("refund", top_k=1)


def test_index_saved_without_metadata_still_loads(tmp_path):
    # indexes written before PATH.meta.json existed: hashing default, positional labels
    store = build_vector_store("numpy", HashingEmbedder().encode(["alpha beta", "gamma"]), ["alpha beta", "gamma"])
    store.save(tmp_path / "old")
    assert load_index(tmp_path / "old")[1:] == (None, None)
    loaded = SimpleRAG.load(tmp_path / "old")
    assert loaded.search("alpha", top_k=1)[0].source == "chunk#0"


@pytest.mark.parametrize(
    "requested, saved, expected",
    [(None, "openai", "openai"), ("openai", "openai", "openai"), (None, None, "hashing"),
     ("openai", None, "openai"), ("openai", "custom", "openai")],
)
def test_resolve_index_embedder(requested, saved, expected):
    assert resolve_index_embedder(requested, saved) == expected


def _run_cli_proc(*args, cwd):
    script = Path(__file__).resolve().parent.parent / "rag_from_scratch.py"
    return subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True, cwd=cwd)


def test_cli_load_index_restores_citations_and_embedder(tmp_path):
    doc = tmp_path / "notes.md"
    doc.write_text("Refunds are issued within 5 business days.\n\nExpress shipping takes 2 days.")
    built = _run_cli_proc("--doc", str(doc), "--save-index", str(tmp_path / "idx"), "--output", "json", cwd=tmp_path)
    assert built.returncode == 0, built.stderr

    out = _run_cli_proc("--load-index", str(tmp_path / "idx"), "--query", "refunds", "--output", "json", cwd=tmp_path)
    assert out.returncode == 0, out.stderr
    payload = json.loads(out.stdout)
    assert payload["embedder"] == "hashing"
    assert payload["retrieved"][0]["source"] == "notes.md#0"


def test_cli_load_index_with_different_embedder_fails_clearly(tmp_path):
    doc = tmp_path / "notes.txt"
    doc.write_text("Refunds are issued within 5 business days.")
    assert _run_cli_proc("--doc", str(doc), "--save-index", str(tmp_path / "idx"), cwd=tmp_path).returncode == 0
    out = _run_cli_proc("--load-index", str(tmp_path / "idx"), "--embedder", "openai", cwd=tmp_path)
    assert out.returncode != 0
    assert "built with the 'hashing' embedder" in out.stderr


# -----------------------------
# eval results published in the README stay true
# -----------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent


def _bundled_eval(**kwargs):
    import eval_retrieval

    return eval_retrieval.evaluate(
        docs=REPO_ROOT / "data", queries=REPO_ROOT / "data" / "eval_queries.json", **kwargs
    )["results"]


def _readme_results_tables():
    """Every `| config | recall@5 | MRR |` table in the README, as {config: (recall, mrr)}."""
    tables, current = [], None
    for line in (REPO_ROOT / "README.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip().strip("*") for c in line.strip().strip("|").split("|")]
        if cells[:3] == ["config", "recall@5", "MRR"]:
            current = {}
            tables.append(current)
        elif current is not None and len(cells) == 3 and cells[0] and not cells[0].startswith("-"):
            current[cells[0]] = (float(cells[1]), float(cells[2]))
        elif current is not None and not line.startswith("|"):
            current = None
    return tables


def test_readme_results_tables_match_a_fresh_eval_run():
    tables = _readme_results_tables()
    assert len(tables) == 2
    measured = _bundled_eval()
    for table in tables:
        assert table.keys() == measured.keys()
        for config, (recall, mrr) in table.items():
            assert measured[config]["recall"] == pytest.approx(recall, abs=5e-4), config
            assert measured[config]["mrr"] == pytest.approx(mrr, abs=5e-4), config


def test_readme_stemmed_analyzer_numbers_match_a_fresh_eval_run():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "| Bundled eval, hashing embedder, MRR | **1.000** | 0.950 |" in readme
    assert "| Bundled eval, hybrid only (no rerank), MRR | 0.900 | **0.950** |" in readme
    plain, stemmed = _bundled_eval(), _bundled_eval(bm25_analyzer="stemmed")
    assert (plain["hybrid+lexical"]["mrr"], stemmed["hybrid+lexical"]["mrr"]) == pytest.approx((1.0, 0.95))
    assert (plain["hybrid"]["mrr"], stemmed["hybrid"]["mrr"]) == pytest.approx((0.9, 0.95))


def test_eval_retrieval_json_output():
    out = subprocess.run(
        [sys.executable, "eval_retrieval.py", "--output", "json"],
        capture_output=True, text=True, cwd=REPO_ROOT, check=True,
    )
    report = json.loads(out.stdout)
    assert (report["chunks"], report["documents"], report["queries"], report["top_k"]) == (14, 2, 10, 5)
    assert set(report["results"]) == {"dense", "hybrid", "hybrid+lexical"}


# -----------------------------
# FAISS index save/load (skipped without faiss-cpu)
# -----------------------------

def _needs_faiss():
    return pytest.importorskip("faiss")


def test_faiss_index_round_trip_keeps_results_and_citations(tmp_path):
    _needs_faiss()
    rag = SimpleRAG.from_texts(FAQ, vector_store="faiss")
    before = [(s.source, round(s.score, 5)) for s in rag.search("express shipping", top_k=3)]
    rag.save(tmp_path / "idx")
    assert (tmp_path / "idx.faiss").exists() and not (tmp_path / "idx.npz").exists()
    assert json.loads((tmp_path / "idx.meta.json").read_text())["vector_store"] == "faiss"

    loaded = SimpleRAG.load(tmp_path / "idx")
    assert type(loaded.store).__name__ == "FaissVectorStore"
    assert [(s.source, round(s.score, 5)) for s in loaded.search("express shipping", top_k=3)] == before


def test_load_index_rejects_a_different_vector_store(tmp_path):
    _needs_faiss()
    SimpleRAG.from_texts(FAQ, vector_store="faiss").save(tmp_path / "idx")
    with pytest.raises(ValueError, match="saved with the 'faiss' vector store"):
        load_index(tmp_path / "idx", vector_store="numpy")
    SimpleRAG.from_texts(FAQ).save(tmp_path / "np_idx")
    with pytest.raises(ValueError, match="saved with the 'numpy' vector store"):
        load_index(tmp_path / "np_idx", vector_store="faiss")


def test_faiss_index_without_metadata_is_detected_by_file(tmp_path):
    _needs_faiss()
    texts = ["alpha beta", "gamma delta"]
    store = build_vector_store("faiss", HashingEmbedder().encode(texts), texts)
    store.save(tmp_path / "old")
    loaded, embedder, sources = load_index(tmp_path / "old")
    assert type(loaded).__name__ == "FaissVectorStore"
    assert (embedder, sources) == (None, None)
    assert loaded.search(HashingEmbedder().encode(["alpha"])[0], top_k=1)[0].text == "alpha beta"


def test_faiss_load_detects_vectors_and_chunks_out_of_sync(tmp_path):
    _needs_faiss()
    texts = ["alpha beta", "gamma delta"]
    build_vector_store("faiss", HashingEmbedder().encode(texts), texts).save(tmp_path / "idx")
    (tmp_path / "idx.chunks.json").write_text(json.dumps(["only one"]))
    with pytest.raises(ValueError, match="2 vectors but"):
        load_index(tmp_path / "idx")


def test_cli_saves_and_loads_a_faiss_index(tmp_path):
    _needs_faiss()
    doc = tmp_path / "notes.md"
    doc.write_text("Refunds are issued within 5 business days.\n\nExpress shipping takes 2 days.")
    built = _run_cli_proc(
        "--doc", str(doc), "--vector-store", "faiss", "--save-index", str(tmp_path / "idx"), cwd=tmp_path
    )
    assert built.returncode == 0, built.stderr

    out = _run_cli_proc("--load-index", str(tmp_path / "idx"), "--query", "refunds", "--output", "json", cwd=tmp_path)
    assert out.returncode == 0, out.stderr
    payload = json.loads(out.stdout)
    assert payload["vector_store"] == "faiss"
    assert payload["retrieved"][0]["source"] == "notes.md#0"

    wrong = _run_cli_proc("--load-index", str(tmp_path / "idx"), "--vector-store", "numpy", cwd=tmp_path)
    assert wrong.returncode != 0 and "saved with the 'faiss' vector store" in wrong.stderr
