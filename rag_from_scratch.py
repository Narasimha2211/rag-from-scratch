#!/usr/bin/env python3
"""
My RAG Learning Project (No LangChain/LlamaIndex)

I built this script while learning RAG deeply from first principles.
It demonstrates the full pipeline with minimal abstractions:
1) Document chunking with overlap
2) Embedding generation (local sentence-transformers OR OpenAI API OR fallback)
3) Manual vector store (NumPy) + optional FAISS
4) Top-K retrieval using cosine similarity
5) Context injection prompt for grounded generation

Run examples:
  python rag_from_scratch.py --query "Why do we use overlap in chunking?"
  python rag_from_scratch.py --embedder openai --query "What is cosine similarity?"

Environment variables (optional):
  OPENAI_API_KEY=...           # needed only for --embedder openai or --generate-with-llm
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List

import numpy as np

# -----------------------------
# 1) DOCUMENT CHUNKING
# -----------------------------

def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 100,
    respect_word_boundaries: bool = False,
) -> List[str]:
    """
    Split text into overlapping character windows.

    WHY overlap helps:
    - Important facts may be split across chunk boundaries.
    - Overlap duplicates boundary content into neighboring chunks,
      improving retrieval recall and reducing missed context.

    Args:
        text: Source document text.
        chunk_size: Number of characters per chunk.
        overlap: Number of characters shared with the next chunk.
        respect_word_boundaries: If True, a chunk that would end mid-word is
            trimmed back to the previous whitespace so words aren't split in
            half (which can otherwise weaken embeddings for boundary words).
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    start = 0
    step = chunk_size - overlap

    while start < len(text):
        if respect_word_boundaries:
            # A start that lands on whitespace (e.g. right after a trimmed
            # chunk) leaves no earlier boundary to trim back to; skip past it
            # so the next chunk begins on a real word.
            while start < len(text) and text[start].isspace():
                start += 1
            if start >= len(text):
                break

        end = min(start + chunk_size, len(text))
        if respect_word_boundaries and end < len(text) and not text[end].isspace():
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if respect_word_boundaries:
            if end >= len(text):
                # Reached the end of the document; further windows would just be
                # shrinking, redundant suffixes of the tail already captured.
                break
            # Advance from the (possibly trimmed) end, not the fixed step, so the
            # next chunk also starts on a word boundary instead of drifting mid-word.
            start = max(start + 1, end - overlap)
        else:
            start += step

    return chunks


_PARAGRAPH_SEP = re.compile(r"\n\s*\n")
_SENTENCE_SEP = re.compile(r"(?<=[.!?])\s+")


def _split_semantic_units(text: str) -> List[str]:
    """
    Splits text into paragraphs (blank-line separated), then splits each
    paragraph into sentences. A paragraph break is respected as a unit
    boundary even when the paragraph has no sentence-ending punctuation, so
    a run of unpunctuated text can't grow into one giant unit that would
    later need a character-level fallback split.
    """
    units: List[str] = []
    for paragraph in _PARAGRAPH_SEP.split(text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        units.extend(s.strip() for s in _SENTENCE_SEP.split(paragraph) if s.strip())
    return units


def _pack_units(units: List[str], chunk_size: int, overlap: int) -> List[str]:
    """
    Greedily packs semantic units (sentences) into chunks up to chunk_size
    characters, joined with a single space. When adding a unit would
    overflow the current chunk, flushes it and carries however many
    trailing units fit within `overlap` characters into the next chunk, so
    context survives the boundary the same way chunk_text()'s overlap does
    for fixed windows.

    A single unit longer than chunk_size (an unusually long sentence) has no
    smaller semantic boundary left to respect, so it's hard-split with
    chunk_text() as a fallback.
    """
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    def flush() -> None:
        if current:
            chunks.append(" ".join(current))

    for unit in units:
        if len(unit) > chunk_size:
            flush()
            current, current_len = [], 0
            chunks.extend(
                chunk_text(unit, chunk_size=chunk_size, overlap=min(overlap, chunk_size - 1), respect_word_boundaries=True)
            )
            continue

        added_len = len(unit) + (1 if current else 0)
        if current and current_len + added_len > chunk_size:
            flush()
            carried: List[str] = []
            carried_len = 0
            for u in reversed(current):
                if carried_len + len(u) > overlap:
                    break
                carried.insert(0, u)
                carried_len += len(u) + 1
            current, current_len = carried, sum(len(u) for u in carried) + max(0, len(carried) - 1)

        current.append(unit)
        current_len += len(unit) + (1 if len(current) > 1 else 0)

    flush()
    return chunks


def chunk_text_recursive(text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
    """
    Recursive/semantic chunking: splits text along a hierarchy of natural
    boundaries (paragraphs, then sentences) instead of cutting at a fixed
    character offset, then greedily packs the resulting units into
    chunk_size windows with overlap (see _pack_units). Keeps whole sentences
    intact where chunk_text()'s fixed windows might cut mid-sentence, at the
    cost of chunk sizes that vary more -- packing stops at a sentence
    boundary, not exactly chunk_size.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    return _pack_units(_split_semantic_units(text), chunk_size, overlap)


@dataclass
class SourcedChunk:
    """A chunk tagged with where it came from, for citations in the final answer."""

    text: str
    source: str
    index: int  # position of this chunk within its source document (0-based)


def chunk_document(
    path: str | Path,
    chunk_size: int = 500,
    overlap: int = 100,
    respect_word_boundaries: bool = False,
    chunk_strategy: str = "fixed",
) -> List[SourcedChunk]:
    """
    Reads and chunks a single file, tagging each chunk with its source
    filename and position so retrieved results can be cited (e.g.
    "knowledge_base.txt#3") instead of showing bare, unattributed text.

    Uses the source filename + chunk index rather than character offsets:
    chunk_text() strips and can trim chunk boundaries (respect_word_boundaries),
    so the returned strings don't align 1:1 with raw offsets into the
    original text.

    `chunk_strategy`: "fixed" (default) uses chunk_text()'s character
    windows (respect_word_boundaries applies here); "recursive" uses
    chunk_text_recursive()'s paragraph/sentence-aware packing instead
    (respect_word_boundaries doesn't apply -- it already keeps whole
    sentences together).
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if chunk_strategy == "recursive":
        pieces = chunk_text_recursive(text, chunk_size=chunk_size, overlap=overlap)
    elif chunk_strategy == "fixed":
        pieces = chunk_text(text, chunk_size=chunk_size, overlap=overlap, respect_word_boundaries=respect_word_boundaries)
    else:
        raise ValueError(f"Unknown chunk_strategy: {chunk_strategy}")
    return [SourcedChunk(text=piece, source=path.name, index=i) for i, piece in enumerate(pieces)]


SUPPORTED_EXTENSIONS = (".txt", ".md")


def resolve_doc_paths(doc: str | Path) -> List[Path]:
    """
    `doc` may point at a single text file or a directory. A directory is
    expanded (non-recursively, sorted for a stable ingestion order) into all
    its .txt and .md files, each ingested as a separate source so citations
    still point at the right file.
    """
    path = Path(doc)
    if path.is_dir():
        paths = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
        if not paths:
            raise FileNotFoundError(f"No .txt or .md files found in directory: {path}")
        return paths
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")
    return [path]


def chunk_documents(
    paths: List[Path],
    chunk_size: int = 500,
    overlap: int = 100,
    respect_word_boundaries: bool = False,
    chunk_strategy: str = "fixed",
) -> List[SourcedChunk]:
    """Chunks every file in `paths` (see resolve_doc_paths), concatenating results in path order."""
    all_chunks: List[SourcedChunk] = []
    for path in paths:
        all_chunks.extend(
            chunk_document(
                path,
                chunk_size=chunk_size,
                overlap=overlap,
                respect_word_boundaries=respect_word_boundaries,
                chunk_strategy=chunk_strategy,
            )
        )
    return all_chunks


# -----------------------------
# 1b) CHUNK DEDUPLICATION
# -----------------------------
#
# Overlapping windows (chunk_text's --overlap) or repeated boilerplate
# across documents (headers, disclaimers, section titles) can produce
# multiple chunks that are effectively the same text. Left in, they waste
# embedding calls and index space, and at retrieval time a near-duplicate
# can crowd another, genuinely different chunk out of a limited top-k.


def deduplicate_chunks(chunks: List[SourcedChunk], threshold: float = 0.9) -> List[SourcedChunk]:
    """
    Drops near-duplicate chunks, keeping the first occurrence of each.

    Similarity is Jaccard overlap of token sets (reusing BM25's `_tokenize`,
    so "duplicate" means the same, rather than exact string equality --
    chunks differing only in whitespace, punctuation, or a couple of words
    still count. threshold=1.0 only drops exact token-set matches; lower
    values drop more aggressively. O(n^2) in the number of chunks, which is
    fine at the corpus sizes this project chunks in memory.
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")

    kept: List[SourcedChunk] = []
    kept_token_sets: List[set[str]] = []

    for chunk in chunks:
        tokens = set(_tokenize(chunk.text))
        is_duplicate = False
        for kept_tokens in kept_token_sets:
            union = tokens | kept_tokens
            if not union:
                continue  # both sides empty (e.g. punctuation-only chunks) -- nothing to compare
            if len(tokens & kept_tokens) / len(union) >= threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            kept.append(chunk)
            kept_token_sets.append(tokens)

    return kept


# -----------------------------
# 2) EMBEDDING GENERATION
# -----------------------------

class BaseEmbedder:
    # Recorded in a saved index so it can be reloaded with the right embedder.
    name = "custom"

    def encode(self, texts: List[str]) -> np.ndarray:
        raise NotImplementedError


class SentenceTransformerEmbedder(BaseEmbedder):
    """Local embeddings using sentence-transformers (if installed)."""

    name = "sentence-transformers"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:
            raise RuntimeError(
                "sentence-transformers is not available. "
                "Install with: pip install sentence-transformers"
            ) from exc

        self.model = SentenceTransformer(model_name)

    def encode(self, texts: List[str]) -> np.ndarray:
        vectors = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return vectors.astype(np.float32)


class OpenAIEmbedder(BaseEmbedder):
    """API embeddings using OpenAI (if API key/package available)."""

    name = "openai"

    def __init__(self, model: str = "text-embedding-3-small") -> None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")

        try:
            from openai import OpenAI
        except Exception as exc:
            raise RuntimeError("openai package not available. Install with: pip install openai") from exc

        self.client = OpenAI(api_key=api_key)
        self.model = model

    def encode(self, texts: List[str]) -> np.ndarray:
        response = self.client.embeddings.create(model=self.model, input=texts)
        vectors = [item.embedding for item in response.data]
        return np.array(vectors, dtype=np.float32)


class HashingEmbedder(BaseEmbedder):
    """
    Lightweight local fallback embedder (dependency-free).

    This is NOT as semantically strong as transformer/API embeddings,
    but keeps the full RAG math visible and runnable anywhere.
    """

    name = "hashing"

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in text.lower().split():
            # Python's built-in hash() is randomized per-process (PYTHONHASHSEED),
            # so the same token would map to different indices across runs.
            # Use a stable hash so embeddings are reproducible.
            digest = hashlib.md5(token.encode("utf-8")).hexdigest()
            idx = int(digest, 16) % self.dim
            vec[idx] += 1.0
        return vec

    def encode(self, texts: List[str]) -> np.ndarray:
        return np.vstack([self._embed_one(t) for t in texts]).astype(np.float32)


# -----------------------------
# 3) VECTOR STORE (MANUAL)
# -----------------------------


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, eps, None)


def _check_query_dim(query_dim: int, index_dim: int) -> None:
    """
    A query embedded with a different embedder than the index was built with
    otherwise fails deep inside NumPy/FAISS with a shape error that doesn't
    say what went wrong.
    """
    if query_dim != index_dim:
        raise ValueError(
            f"Query embedding has {query_dim} dimensions but the index has {index_dim}. "
            "The index was built with a different embedder: load or query it with the same "
            "embedder it was built with (e.g. --embedder / embedder=)."
        )


@dataclass
class RetrievedChunk:
    chunk_id: int
    score: float
    text: str


class NumpyVectorStore:
    """
    A simple in-memory vector store:
    - stores normalized embeddings in a matrix (N x D)
    - retrieval uses cosine similarity = dot product (after normalization)
    """

    def __init__(self) -> None:
        self.matrix: np.ndarray | None = None
        self.chunks: List[str] = []

    def add(self, vectors: np.ndarray, chunks: List[str]) -> None:
        if vectors.shape[0] != len(chunks):
            raise ValueError("Number of vectors must match number of chunks")

        vectors = l2_normalize(vectors)
        self.matrix = vectors if self.matrix is None else np.vstack([self.matrix, vectors])
        self.chunks.extend(chunks)

    def search(self, query_vector: np.ndarray, top_k: int = 3) -> List[RetrievedChunk]:
        if self.matrix is None or len(self.chunks) == 0:
            return []

        query = query_vector.reshape(1, -1)
        _check_query_dim(query.shape[1], self.matrix.shape[1])
        query = l2_normalize(query)

        # Cosine similarity when both sides are normalized
        scores = self.matrix @ query.T  # (N, 1)
        scores = scores.ravel()

        top_k = min(top_k, len(scores))
        idx = np.argpartition(-scores, kth=top_k - 1)[:top_k]
        idx = idx[np.argsort(-scores[idx])]

        return [
            RetrievedChunk(chunk_id=int(i), score=float(scores[i]), text=self.chunks[int(i)])
            for i in idx
        ]

    def save(self, path: str | Path) -> None:
        """
        Persist the index to disk as `{path}.npz` (the embedding matrix) plus
        `{path}.chunks.json` (the chunk texts), so a slow embedder (API calls,
        a local transformer model) doesn't have to re-embed on every run.

        Deliberately avoids pickling the chunks (`np.savez` with an object
        array would need `allow_pickle=True` to load) -- plain JSON is enough
        for a list of strings and doesn't risk executing arbitrary code from
        an index file.
        """
        if self.matrix is None:
            raise ValueError("Nothing to save -- call add() first")

        base = Path(path)
        np.savez(base.with_suffix(".npz"), matrix=self.matrix)
        base.with_suffix(".chunks.json").write_text(json.dumps(self.chunks), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "NumpyVectorStore":
        base = Path(path)
        npz_path = base.with_suffix(".npz")
        chunks_path = base.with_suffix(".chunks.json")
        if not npz_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(f"No saved index found at '{path}' (expected {npz_path} and {chunks_path})")

        store = cls()
        with np.load(npz_path) as data:
            store.matrix = data["matrix"]
        store.chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        return store

    def get_vectors(self, chunk_ids: List[int]) -> np.ndarray:
        """Fetch the (already L2-normalized) embeddings for a set of chunk_ids, e.g. for MMR."""
        if self.matrix is None:
            raise ValueError("Store is empty -- call add() first")
        return self.matrix[chunk_ids]

    @property
    def dim(self) -> int:
        if self.matrix is None:
            raise ValueError("Store is empty -- call add() first")
        return int(self.matrix.shape[1])


# Optional FAISS variant for scale/performance
class FaissVectorStore:
    def __init__(self) -> None:
        try:
            import faiss
        except Exception as exc:
            raise RuntimeError("faiss is not available. Install with: pip install faiss-cpu") from exc

        self.faiss = faiss
        self.index: Any = None
        self.chunks: List[str] = []

    def add(self, vectors: np.ndarray, chunks: List[str]) -> None:
        vectors = l2_normalize(vectors).astype(np.float32)
        d = vectors.shape[1]

        if self.index is None:
            # Inner product index + normalized vectors => cosine similarity search
            self.index = self.faiss.IndexFlatIP(d)

        self.index.add(vectors)
        self.chunks.extend(chunks)

    def search(self, query_vector: np.ndarray, top_k: int = 3) -> List[RetrievedChunk]:
        if self.index is None or self.index.ntotal == 0:
            return []
        _check_query_dim(query_vector.reshape(1, -1).shape[1], self.index.d)

        query = l2_normalize(query_vector.reshape(1, -1)).astype(np.float32)
        scores, ids = self.index.search(query, top_k)

        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            results.append(RetrievedChunk(chunk_id=int(idx), score=float(score), text=self.chunks[int(idx)]))
        return results

    def get_vectors(self, chunk_ids: List[int]) -> np.ndarray:
        """Fetch the (already L2-normalized) embeddings for a set of chunk_ids, e.g. for MMR."""
        if self.index is None:
            raise ValueError("Store is empty -- call add() first")
        return np.array([self.index.reconstruct(i) for i in chunk_ids], dtype=np.float32)

    @property
    def dim(self) -> int:
        if self.index is None:
            raise ValueError("Store is empty -- call add() first")
        return int(self.index.d)

    def save(self, path: str | Path) -> None:
        """
        Persist as `{path}.faiss` (FAISS's own binary index format, written by
        faiss.write_index -- not pickle) plus `{path}.chunks.json`, mirroring
        NumpyVectorStore.save.
        """
        if self.index is None:
            raise ValueError("Nothing to save -- call add() first")
        base = Path(path)
        self.faiss.write_index(self.index, str(base.with_suffix(".faiss")))
        base.with_suffix(".chunks.json").write_text(json.dumps(self.chunks), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "FaissVectorStore":
        base = Path(path)
        index_path = base.with_suffix(".faiss")
        chunks_path = base.with_suffix(".chunks.json")
        if not index_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(f"No saved FAISS index found at '{path}' (expected {index_path} and {chunks_path})")
        store = cls()
        store.index = store.faiss.read_index(str(index_path))
        store.chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        if store.index.ntotal != len(store.chunks):
            raise ValueError(f"{index_path} holds {store.index.ntotal} vectors but {chunks_path} has {len(store.chunks)} chunks")
        return store


# -----------------------------
# 3b) SPARSE RETRIEVAL (BM25) + HYBRID FUSION
# -----------------------------
#
# Dense embedding search is weak on exact keyword/entity matches (rare terms,
# IDs, names) because those get diluted into a fixed-size vector. Sparse
# lexical retrieval (BM25) is weak on synonyms/paraphrase. RAG research
# consistently finds that combining both, fused by rank rather than raw
# score, beats either alone:
#   - Cormack, Clarke & Buettcher (2009), "Reciprocal Rank Fusion outperforms
#     Condorcet and Individual Rank Learning Methods" -- source of the RRF
#     formula used below (k=60).
#   - 2025-2026 RAG surveys/benchmarks (e.g. arXiv:2506.00054) report hybrid
#     retrieval + reranking as the highest-ROI upgrade over naive single-method
#     retrieval, and one 2026 benchmark found BM25 alone outperformed a
#     state-of-the-art dense retriever on most metrics for keyword-heavy
#     (financial) documents.


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


# Common English function words. On small corpora their IDF is still high
# enough that matching "can" or "do" can outrank the chunk that actually
# answers the question.
STOPWORDS = frozenset(
    "a an and are as at be but by can could did do does for from had has have how i if in into is it its "
    "me my no not of on or our so that the their them then there these they this to was we were what "
    "when where which who why will with would you your t s".split()
)


def s_stem(word: str) -> str:
    """
    Harman's "S-stemmer" (Harman, 1991): a conservative stemmer that only
    folds plurals, so "refunds" matches "refund" and "queries" matches
    "query", without the over-stemming of fuller stemmers (Porter turns
    "university" and "universe" into the same stem).
    """
    if len(word) > 3 and word.endswith("ies") and not word.endswith(("eies", "aies")):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("es") and not word.endswith(("aes", "ees", "oes")):
        return word[:-1]
    if len(word) > 2 and word.endswith("s") and not word.endswith(("us", "ss")):
        return word[:-1]
    return word


BM25_ANALYZERS = ("plain", "stemmed")


def analyze(text: str, analyzer: str = "plain") -> List[str]:
    """
    Turns text into BM25 terms. "plain" is lowercase alphanumeric tokens.
    "stemmed" also drops STOPWORDS and applies s_stem().
    """
    if analyzer == "plain":
        return _tokenize(text)
    if analyzer == "stemmed":
        return [s_stem(t) for t in _tokenize(text) if t not in STOPWORDS]
    raise ValueError(f"Unknown BM25 analyzer: {analyzer} (expected one of {BM25_ANALYZERS})")


class BM25:
    """
    Okapi BM25 sparse (lexical) retriever, implemented from scratch.

    Scores chunks by term overlap with the query, weighting rarer
    (more discriminative) terms higher via inverse document frequency,
    and normalizing for document length so long chunks aren't favored
    just for containing more words.
    """

    def __init__(self, chunks: List[str], k1: float = 1.5, b: float = 0.75, analyzer: str = "plain") -> None:
        self.k1 = k1
        self.b = b
        self.analyzer = analyzer
        self.chunks = chunks
        self.doc_tokens = [analyze(c, analyzer) for c in chunks]
        self.doc_lengths = [len(toks) for toks in self.doc_tokens]
        self.avg_doc_length = (sum(self.doc_lengths) / len(self.doc_lengths)) if self.doc_lengths else 0.0

        doc_freq: dict[str, int] = {}
        for toks in self.doc_tokens:
            for term in set(toks):
                doc_freq[term] = doc_freq.get(term, 0) + 1

        n_docs = len(self.doc_tokens)
        # "+1" idf variant (as used by e.g. Lucene's BM25Similarity) keeps idf
        # non-negative even for terms that appear in most documents.
        self.idf = {term: math.log(1 + (n_docs - df + 0.5) / (df + 0.5)) for term, df in doc_freq.items()}

    def score(self, query: str) -> np.ndarray:
        query_terms = analyze(query, self.analyzer)
        scores = np.zeros(len(self.doc_tokens), dtype=np.float32)

        for i, toks in enumerate(self.doc_tokens):
            if not toks:
                continue

            term_freq: dict[str, int] = {}
            for t in toks:
                term_freq[t] = term_freq.get(t, 0) + 1

            length_norm = 1 - self.b + self.b * (self.doc_lengths[i] / self.avg_doc_length)

            doc_score = 0.0
            for term in query_terms:
                freq = term_freq.get(term)
                if not freq:
                    continue
                idf = self.idf.get(term, 0.0)
                doc_score += idf * (freq * (self.k1 + 1)) / (freq + self.k1 * length_norm)
            scores[i] = doc_score

        return scores

    def search(self, query: str, top_k: int = 3) -> List[RetrievedChunk]:
        scores = self.score(query)
        if len(scores) == 0:
            return []

        candidate_k = min(top_k, len(scores))
        idx = np.argpartition(-scores, kth=candidate_k - 1)[:candidate_k]
        idx = idx[np.argsort(-scores[idx])]

        return [
            RetrievedChunk(chunk_id=int(i), score=float(scores[i]), text=self.chunks[int(i)])
            for i in idx
            if scores[i] > 0.0  # no lexical overlap at all -- not a real match
        ]


def reciprocal_rank_fusion(
    rankings: List[List[RetrievedChunk]],
    top_k: int = 3,
    k: int = 60,
) -> List[RetrievedChunk]:
    """
    Fuse multiple ranked result lists (e.g. dense + BM25) into one ranking.

    Each chunk earns 1 / (k + rank) from each list it appears in (rank is
    1-indexed); scores are summed across lists. Using rank instead of the
    raw similarity/BM25 score avoids having to make the two scales
    comparable, and lets a chunk that ranks well in *either* retriever surface
    near the top -- this is what lets hybrid search catch cases either
    method misses alone.
    """
    fused_scores: dict[int, float] = {}
    chunk_text_by_id: dict[int, str] = {}

    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused_scores[item.chunk_id] = fused_scores.get(item.chunk_id, 0.0) + 1.0 / (k + rank)
            chunk_text_by_id[item.chunk_id] = item.text

    ranked_ids = sorted(fused_scores, key=lambda cid: fused_scores[cid], reverse=True)[:top_k]

    return [RetrievedChunk(chunk_id=cid, score=fused_scores[cid], text=chunk_text_by_id[cid]) for cid in ranked_ids]


class HybridRetriever:
    """Combines a dense vector store with BM25 sparse search via Reciprocal Rank Fusion."""

    def __init__(self, vector_store, bm25: BM25) -> None:
        self.vector_store = vector_store
        self.bm25 = bm25

    def search(
        self,
        query: str,
        query_vector: np.ndarray,
        top_k: int = 3,
        fetch_k: int = 10,
    ) -> List[RetrievedChunk]:
        dense_results = self.vector_store.search(query_vector, top_k=fetch_k)
        sparse_results = self.bm25.search(query, top_k=fetch_k)
        return reciprocal_rank_fusion([dense_results, sparse_results], top_k=top_k)


# -----------------------------
# 3c) RERANKING
# -----------------------------
#
# RAG research consistently pairs hybrid retrieval with reranking as the two
# highest-impact additions over naive single-pass retrieval (2025-2026 RAG
# surveys/benchmarks; one 2026 benchmark measured hybrid + rerank at +17.4%
# relative Recall@5 over hybrid alone). A reranker scores each (query, chunk)
# pair jointly, which a bi-encoder embedder can't do since it encodes the
# query and each chunk independently -- that's why rerankers are applied as a
# second pass over a retriever's shortlist rather than as the retriever
# itself (scoring every chunk in a corpus jointly with the query doesn't
# scale).


class BaseReranker:
    def rerank(self, query: str, candidates: List[RetrievedChunk], top_k: int = 3) -> List[RetrievedChunk]:
        raise NotImplementedError


class LexicalOverlapReranker(BaseReranker):
    """
    Dependency-free reranker: re-scores a candidate shortlist with BM25
    restricted to just that shortlist. Works anywhere (no extra install),
    and is still a legitimate second pass -- it lets exact term overlap
    correct a shortlist that a dense-only retriever ranked by embedding
    similarity alone.
    """

    def __init__(self, analyzer: str = "plain") -> None:
        self.analyzer = analyzer

    def rerank(self, query: str, candidates: List[RetrievedChunk], top_k: int = 3) -> List[RetrievedChunk]:
        if not candidates:
            return []

        bm25 = BM25([c.text for c in candidates], analyzer=self.analyzer)
        rescored = bm25.search(query, top_k=len(candidates))

        # BM25 chunk_ids here are positions within `candidates`, not the
        # original chunk_ids -- map back before returning.
        reranked = [
            RetrievedChunk(chunk_id=candidates[r.chunk_id].chunk_id, score=r.score, text=r.text)
            for r in rescored
        ]
        # BM25.search drops chunks with zero term overlap. As a retriever that's
        # right, but here those candidates were already judged relevant by the
        # first-stage (e.g. dense) retriever -- a paraphrase or synonym match has
        # no shared terms. Keep them, after the lexical matches, in their
        # original order (score 0.0), instead of silently shrinking the result.
        matched = {r.chunk_id for r in rescored}
        reranked += [
            RetrievedChunk(chunk_id=c.chunk_id, score=0.0, text=c.text)
            for pos, c in enumerate(candidates)
            if pos not in matched
        ]
        return reranked[:top_k]


class CrossEncoderReranker(BaseReranker):
    """
    Cross-encoder reranking using sentence-transformers (if installed).

    A cross-encoder scores the (query, chunk) pair through one joint forward
    pass, which is typically far more accurate than cosine similarity of
    independently-computed embeddings, at the cost of being too slow to run
    over an entire corpus -- hence applying it only to a retriever's
    shortlist.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        try:
            from sentence_transformers import CrossEncoder
        except Exception as exc:
            raise RuntimeError(
                "sentence-transformers is not available. Install with: pip install sentence-transformers"
            ) from exc

        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: List[RetrievedChunk], top_k: int = 3) -> List[RetrievedChunk]:
        if not candidates:
            return []

        pairs = [(query, c.text) for c in candidates]
        scores = self.model.predict(pairs)

        rescored = [
            RetrievedChunk(chunk_id=c.chunk_id, score=float(s), text=c.text) for c, s in zip(candidates, scores)
        ]
        rescored.sort(key=lambda c: c.score, reverse=True)
        return rescored[:top_k]


def choose_reranker(name: str | None, bm25_analyzer: str = "plain") -> BaseReranker | None:
    if name is None or name == "none":
        return None
    if name == "lexical":
        return LexicalOverlapReranker(analyzer=bm25_analyzer)
    if name == "cross-encoder":
        return CrossEncoderReranker()
    raise ValueError(f"Unknown reranker: {name}")


# -----------------------------
# 3d) RETRIEVAL EVALUATION METRICS
# -----------------------------
#
# The README/CHANGELOG cite external benchmarks for why hybrid retrieval and
# reranking help; these two metrics let eval_retrieval.py measure recall and
# rank quality on this project's own data instead of only taking those
# claims on faith.


def recall_at_k(retrieved: List[RetrievedChunk], relevant_ids: set[int], k: int | None = None) -> float:
    """
    Fraction of `relevant_ids` (the gold chunk_ids for a query) that appear
    anywhere in the top-k of `retrieved`. Every retriever/reranker in this
    module already returns best-first, so this just checks membership in a
    prefix -- k defaults to the full list (checking recall at whatever depth
    was actually retrieved) but can be set lower to check recall at a
    shallower cutoff.
    """
    if not relevant_ids:
        raise ValueError("relevant_ids must not be empty")

    top = retrieved[:k] if k is not None else retrieved
    hit_ids = {item.chunk_id for item in top}
    return len(hit_ids & relevant_ids) / len(relevant_ids)


def mean_reciprocal_rank(
    rankings: List[List[RetrievedChunk]], relevant_ids_per_query: List[set[int]]
) -> float:
    """
    Mean, across queries, of 1 / (rank of the first relevant chunk_id in
    that query's ranking) -- 0.0 for a query whose ranking contains none of
    its relevant chunk_ids. Rewards surfacing a relevant chunk early, not
    just somewhere in the list, which recall_at_k doesn't distinguish.
    """
    if len(rankings) != len(relevant_ids_per_query):
        raise ValueError("rankings and relevant_ids_per_query must be the same length")
    if not rankings:
        raise ValueError("rankings must not be empty")

    reciprocal_ranks = []
    for ranking, relevant_ids in zip(rankings, relevant_ids_per_query):
        rr = 0.0
        for rank, item in enumerate(ranking, start=1):
            if item.chunk_id in relevant_ids:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

    return sum(reciprocal_ranks) / len(reciprocal_ranks)


# -----------------------------
# 3e) MAXIMAL MARGINAL RELEVANCE (DIVERSITY)
# -----------------------------
#
# A retriever (or reranker) optimizes purely for relevance, which can surface
# several near-duplicate chunks that all happen to score well -- wasting a
# limited top-k on redundant evidence instead of covering the query from
# multiple angles. MMR (Carbonell & Goldstein, 1998, "The Use of MMR,
# Diversity-Based Reranking for Reordering Documents and Producing Summaries")
# greedily builds the final top-k by trading relevance off against similarity
# to chunks already selected.


def mmr_select(
    candidates: List[RetrievedChunk],
    candidate_vectors: np.ndarray,
    top_k: int = 3,
    lambda_mult: float = 0.5,
) -> List[RetrievedChunk]:
    """
    Greedily select `top_k` candidates balancing relevance against redundancy:

        mmr(d) = lambda * relevance(d) - (1 - lambda) * max_{s in selected} sim(d, s)

    `relevance(d)` is derived from d's rank in `candidates` (`1 / (1 + rank)`)
    rather than its raw `.score` -- the same reasoning as `reciprocal_rank_fusion`:
    candidates may come from dense search, BM25, RRF fusion, or a cross-encoder
    reranker, and those scores live on incomparable scales. Redundancy is
    always measured in embedding space via cosine similarity, independent of
    how `candidates` was ranked.

    `candidate_vectors` must be row-aligned with `candidates`, i.e.
    `candidate_vectors[i]` is the embedding for `candidates[i]` (e.g. from
    `NumpyVectorStore.get_vectors([c.chunk_id for c in candidates])`).

    lambda_mult=1.0 ignores redundancy entirely (same order as `candidates`,
    truncated to top_k); lower values favor diversity more strongly.
    """
    if not candidates:
        return []
    if candidate_vectors.shape[0] != len(candidates):
        raise ValueError("candidate_vectors must have one row per candidate")
    if not 0.0 <= lambda_mult <= 1.0:
        raise ValueError("lambda_mult must be between 0 and 1")

    vectors = l2_normalize(candidate_vectors)
    relevance = np.array([1.0 / (1 + rank) for rank in range(len(candidates))], dtype=np.float32)

    top_k = min(top_k, len(candidates))
    selected: List[int] = []
    remaining = set(range(len(candidates)))

    while remaining and len(selected) < top_k:
        if not selected:
            best = max(remaining, key=lambda i: relevance[i])
        else:
            selected_vectors = vectors[selected]

            def mmr_score(i: int) -> float:
                redundancy = float(np.max(vectors[i] @ selected_vectors.T))
                return lambda_mult * float(relevance[i]) - (1 - lambda_mult) * redundancy

            best = max(remaining, key=mmr_score)
        selected.append(best)
        remaining.discard(best)

    return [candidates[i] for i in selected]


# -----------------------------
# 4) RETRIEVAL + 5) AUGMENTATION
# -----------------------------

def build_grounded_prompt(
    query: str, retrieved: List[RetrievedChunk], sources: dict[int, str] | None = None
) -> str:
    """
    Context injection prompt:
    - Explicitly tells model to only use retrieved context
    - Forces abstention when evidence is missing

    This is a key anti-hallucination control.

    `sources`, if given, maps chunk_id -> a citation label (e.g.
    "knowledge_base.txt#3") so each context block names where it came from.
    Optional and keyed by chunk_id (not positional) since --load-index and
    tests that build RetrievedChunk directly don't always have source
    metadata available.
    """
    context_blocks = []
    for i, item in enumerate(retrieved, start=1):
        citation = f" | source={sources[item.chunk_id]}" if sources and item.chunk_id in sources else ""
        context_blocks.append(f"[Chunk {i} | score={item.score:.4f}{citation}]\n{item.text}")

    context = "\n\n".join(context_blocks) if context_blocks else "(No context retrieved)"

    return f"""You are a grounded assistant. Use ONLY the context below.
If the answer is not present in the context, reply exactly: "I don't know based on the provided context."
Do not add external facts.

Context:
{context}

Question:
{query}

Answer (grounded in context only):"""


def simple_grounded_answer(query: str, retrieved: List[RetrievedChunk]) -> str:
    """
    Offline fallback generator:
    Selects the best-matching sentence from retrieved context by token overlap.
    """
    if not retrieved:
        return "I don't know based on the provided context."

    stopwords = {
        "the",
        "a",
        "an",
        "is",
        "are",
        "in",
        "on",
        "of",
        "to",
        "for",
        "and",
        "how",
        "does",
        "what",
        "why",
    }

    def tokens(text: str) -> set[str]:
        return {
            t
            for t in re.findall(r"[a-zA-Z0-9]+", text.lower())
            if t and t not in stopwords
        }

    q_tokens = tokens(query)
    best_sentence = ""
    best_score = 0.0

    for item in retrieved:
        sentences = [s.strip() for s in item.text.split(".") if s.strip()]
        for s in sentences:
            s_tokens = tokens(s)
            overlap = len(q_tokens.intersection(s_tokens))
            score = overlap + (0.5 * max(item.score, 0.0))
            if score > best_score:
                best_score = score
                best_sentence = s

    if best_score <= 0.0:
        return "I don't know based on the provided context."
    return best_sentence + "."


def generate_with_openai(prompt: str, model: str = "gpt-4o-mini") -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return "OPENAI_API_KEY not set. Skipping LLM call."

    try:
        from openai import OpenAI
    except Exception:
        return "openai package not available. Install with: pip install openai"

    client = OpenAI(api_key=api_key)
    resp = client.responses.create(
        model=model,
        input=[
            {
                "role": "user",
                "content": [{"type": "input_text", "text": prompt}],
            }
        ],
        temperature=0.0,
    )
    return resp.output_text.strip()


def choose_embedder(name: str) -> BaseEmbedder:
    if name == "sentence-transformers":
        return SentenceTransformerEmbedder()
    if name == "openai":
        return OpenAIEmbedder()
    if name == "hashing":
        return HashingEmbedder()
    raise ValueError(f"Unknown embedder: {name}")


def build_vector_store(
    vector_store_name: str, chunk_vectors: np.ndarray, chunks: List[str]
) -> "NumpyVectorStore | FaissVectorStore":
    store: NumpyVectorStore | FaissVectorStore
    store = FaissVectorStore() if vector_store_name == "faiss" else NumpyVectorStore()
    store.add(chunk_vectors, chunks)
    return store


# A saved index is three files: the vectors (PATH.npz for numpy, PATH.faiss for
# FAISS), PATH.chunks.json (texts) and PATH.meta.json (which vector store and
# embedder built it + per-chunk citations). Without the metadata, reloading meant
# remembering the embedder yourself and lost citations.
INDEX_META_SUFFIX = ".meta.json"


def vector_store_name(store: "NumpyVectorStore | FaissVectorStore") -> str:
    return "faiss" if isinstance(store, FaissVectorStore) else "numpy"


def save_index(
    store: "NumpyVectorStore | FaissVectorStore",
    path: str | Path,
    embedder_name: str,
    sources: dict[int, str] | None = None,
) -> None:
    store.save(path)  # raises on an empty store
    meta = {
        "vector_store": vector_store_name(store),
        "embedder": embedder_name,
        "dim": store.dim,
        "num_chunks": len(store.chunks),
        "sources": {str(k): v for k, v in sources.items()} if sources else None,
    }
    Path(path).with_suffix(INDEX_META_SUFFIX).write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_index(
    path: str | Path, vector_store: str | None = None
) -> tuple["NumpyVectorStore | FaissVectorStore", str | None, dict[int, str] | None]:
    """
    Load a saved index. Returns (store, embedder name it was built with, sources).
    The vector store is the one it was saved with (from the metadata, else from
    which vector file exists); passing a different `vector_store` is an error.
    Indexes saved before metadata existed load fine; embedder and sources are None.
    """
    meta_path = Path(path).with_suffix(INDEX_META_SUFFIX)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    saved = meta.get("vector_store") or ("faiss" if Path(path).with_suffix(".faiss").exists() else "numpy")
    if vector_store is not None and vector_store != saved:
        raise ValueError(
            f"This index was saved with the '{saved}' vector store, but '{vector_store}' was requested. "
            f"Drop the vector store option to load it as '{saved}', or rebuild the index."
        )
    store: NumpyVectorStore | FaissVectorStore
    store = FaissVectorStore.load(path) if saved == "faiss" else NumpyVectorStore.load(path)
    raw_sources = meta.get("sources")
    sources = {int(k): v for k, v in raw_sources.items()} if raw_sources else None
    return store, meta.get("embedder"), sources


def resolve_index_embedder(requested: str | None, saved: str | None) -> str:
    """
    Pick the embedder for a loaded index: the one it was saved with, unless the
    caller asked for a different one, which can only give wrong results.
    """
    if saved is None or saved == "custom":
        if requested is None and saved == "custom":
            raise ValueError("This index was built with a custom embedder: pass that embedder explicitly to load it.")
        return requested or "hashing"
    if requested is not None and requested != saved:
        raise ValueError(
            f"This index was built with the '{saved}' embedder, but '{requested}' was requested. "
            f"Drop the embedder option to use '{saved}', or rebuild the index with '{requested}'."
        )
    return saved


@dataclass
class PipelineResult:
    retrieved: List[RetrievedChunk]
    prompt: str
    answer: str


def retrieve_and_answer(
    query: str,
    embedder: BaseEmbedder,
    store: "NumpyVectorStore | FaissVectorStore",
    chunks: List[str],
    top_k: int = 3,
    retrieval: str = "dense",
    rerank: str | None = "none",
    mmr: bool = False,
    mmr_lambda: float = 0.5,
    generate_with_llm: bool = False,
    sources: dict[int, str] | None = None,
    bm25_analyzer: str = "plain",
) -> PipelineResult:
    """
    Runs retrieval through generation (pipeline steps 4-5) against an
    already-built store. Shared by the CLI and the Streamlit app so the two
    don't drift out of sync on how reranking/hybrid/generation are wired
    together.

    `sources`, if given, maps chunk_id -> citation label and is threaded
    through to build_grounded_prompt() (see there for why it's a dict
    keyed by chunk_id rather than a positional list).

    `mmr`, if True, diversifies the final top-k with mmr_select() after
    retrieval/reranking, trading relevance off against redundancy in
    embedding space -- see mmr_select() for why it composes safely with
    any of the retrieval/rerank options above.
    """
    query_vector = embedder.encode([query])[0]
    reranker = choose_reranker(rerank, bm25_analyzer=bm25_analyzer)
    # When reranking or diversifying, fetch a broader shortlist first so
    # there's something worth rescoring/reselecting instead of just
    # re-sorting the final top-k.
    retrieval_k = max(10, top_k * 3) if (reranker or mmr) else top_k

    if retrieval == "hybrid":
        retriever = HybridRetriever(store, BM25(chunks, analyzer=bm25_analyzer))
        retrieved = retriever.search(query, query_vector, top_k=retrieval_k, fetch_k=max(10, retrieval_k * 3))
    else:
        retrieved = store.search(query_vector, top_k=retrieval_k)

    if reranker:
        retrieved = reranker.rerank(query, retrieved, top_k=retrieval_k if mmr else top_k)

    if mmr:
        candidate_vectors = store.get_vectors([c.chunk_id for c in retrieved])
        retrieved = mmr_select(retrieved, candidate_vectors, top_k=top_k, lambda_mult=mmr_lambda)

    prompt = build_grounded_prompt(query, retrieved, sources=sources)
    answer = generate_with_openai(prompt) if generate_with_llm else simple_grounded_answer(query, retrieved)

    return PipelineResult(retrieved=retrieved, prompt=prompt, answer=answer)


# -----------------------------
# 7) SIMPLE HIGH-LEVEL API
# -----------------------------
#
# Everything above is exposed step by step for learning. SimpleRAG wires
# those same steps together so the pipeline can be reused in a few lines:
#
#     rag = SimpleRAG.from_path("my_notes/")
#     print(rag.ask("What did we decide about caching?").answer)


@dataclass
class Source:
    """One retrieved chunk, with its citation label (e.g. "notes.md#2")."""

    source: str
    score: float
    text: str


@dataclass
class Answer:
    answer: str
    sources: List[Source]
    prompt: str


class SimpleRAG:
    """
    Build an index once, then ask questions or search it.

    Defaults match the CLI: dense retrieval, no reranking. For documents full
    of exact identifiers (error codes, product names, IDs) try
    retrieval="hybrid" and rerank="lexical"; see the README for when each helps.
    The default "hashing" embedder runs offline with no downloads or API keys
    but only matches shared words. Pass embedder="sentence-transformers" (or
    "openai") for real semantic search.
    """

    def __init__(
        self,
        sourced_chunks: List[SourcedChunk],
        embedder: str | BaseEmbedder = "hashing",
        vector_store: str = "numpy",
    ) -> None:
        if not sourced_chunks:
            raise ValueError("SimpleRAG needs at least one non-empty document")
        self.embedder = choose_embedder(embedder) if isinstance(embedder, str) else embedder
        self.chunks = [c.text for c in sourced_chunks]
        self.sources = {i: f"{c.source}#{c.index}" for i, c in enumerate(sourced_chunks)}
        self.store = build_vector_store(vector_store, self.embedder.encode(self.chunks), self.chunks)

    @classmethod
    def from_path(
        cls,
        path: str | Path,
        embedder: str | BaseEmbedder = "hashing",
        chunk_size: int = 450,
        overlap: int = 90,
        chunk_strategy: str = "recursive",
        dedupe: bool = False,
        vector_store: str = "numpy",
    ) -> "SimpleRAG":
        """Index a .txt/.md file, or every .txt/.md file in a directory."""
        chunks = chunk_documents(
            resolve_doc_paths(path), chunk_size=chunk_size, overlap=overlap, chunk_strategy=chunk_strategy
        )
        if dedupe:
            chunks = deduplicate_chunks(chunks)
        return cls(chunks, embedder=embedder, vector_store=vector_store)

    @classmethod
    def from_texts(
        cls,
        texts: dict[str, str] | List[str],
        embedder: str | BaseEmbedder = "hashing",
        chunk_size: int = 450,
        overlap: int = 90,
        chunk_strategy: str = "recursive",
        vector_store: str = "numpy",
    ) -> "SimpleRAG":
        """
        Index text you already have in memory: a {name: text} dict (names are
        used in citations), or a plain list of strings (cited as "doc0", "doc1", ...).
        """
        named = texts if isinstance(texts, dict) else {f"doc{i}": t for i, t in enumerate(texts)}
        splitter = chunk_text_recursive if chunk_strategy == "recursive" else chunk_text
        chunks = [
            SourcedChunk(text=piece, source=name, index=i)
            for name, text in named.items()
            for i, piece in enumerate(splitter(text, chunk_size=chunk_size, overlap=overlap))
        ]
        return cls(chunks, embedder=embedder, vector_store=vector_store)

    def _run(
        self,
        query: str,
        top_k: int,
        retrieval: str,
        rerank: str,
        mmr: bool,
        generate_with_llm: bool,
        bm25_analyzer: str = "plain",
    ) -> PipelineResult:
        return retrieve_and_answer(
            query,
            self.embedder,
            self.store,
            self.chunks,
            top_k=min(top_k, len(self.chunks)),
            retrieval=retrieval,
            rerank=rerank,
            mmr=mmr,
            generate_with_llm=generate_with_llm,
            sources=self.sources,
            bm25_analyzer=bm25_analyzer,
        )

    def _to_sources(self, retrieved: List[RetrievedChunk]) -> List[Source]:
        return [Source(source=self.sources[r.chunk_id], score=r.score, text=r.text) for r in retrieved]

    def search(
        self,
        query: str,
        top_k: int = 3,
        retrieval: str = "dense",
        rerank: str = "none",
        mmr: bool = False,
        bm25_analyzer: str = "plain",
    ) -> List[Source]:
        """Retrieval only: the top-k chunks with citations, to feed into your own LLM or app."""
        result = self._run(query, top_k, retrieval, rerank, mmr, generate_with_llm=False, bm25_analyzer=bm25_analyzer)
        return self._to_sources(result.retrieved)

    def ask(
        self,
        query: str,
        top_k: int = 3,
        retrieval: str = "dense",
        rerank: str = "none",
        mmr: bool = False,
        generate_with_llm: bool = False,
        bm25_analyzer: str = "plain",
    ) -> Answer:
        """
        Retrieve, build a grounded prompt, and answer. Without an LLM the answer is
        the best-matching sentence from the retrieved context; with
        generate_with_llm=True it calls OpenAI (needs OPENAI_API_KEY).
        """
        result = self._run(query, top_k, retrieval, rerank, mmr, generate_with_llm, bm25_analyzer=bm25_analyzer)
        return Answer(answer=result.answer, sources=self._to_sources(result.retrieved), prompt=result.prompt)

    def save(self, path: str | Path) -> None:
        """
        Save the index (numpy or faiss) with its citations and the embedder it was
        built with, so load() can restore both without re-embedding.
        """
        save_index(self.store, path, getattr(self.embedder, "name", "custom"), self.sources)

    @classmethod
    def load(cls, path: str | Path, embedder: str | BaseEmbedder | None = None) -> "SimpleRAG":
        """
        Reload a saved index. By default it uses the embedder the index was saved with;
        pass embedder= only for a custom embedder object (or an index saved without metadata).
        """
        store, saved_embedder, sources = load_index(path)
        rag = cls.__new__(cls)
        if embedder is not None and not isinstance(embedder, str):
            rag.embedder = embedder
        else:
            rag.embedder = choose_embedder(resolve_index_embedder(embedder, saved_embedder))
        rag.store = store
        rag.chunks = store.chunks
        rag.sources = sources or {i: f"chunk#{i}" for i in range(len(rag.chunks))}
        return rag


def main() -> None:
    parser = argparse.ArgumentParser(description="My from-scratch RAG learning pipeline.")
    parser.add_argument(
        "--doc",
        type=str,
        default="data/knowledge_base.txt",
        help="Path to a source .txt/.md file, or a directory of .txt/.md files to ingest together",
    )
    parser.add_argument("--query", type=str, default="Why do we use overlap in chunking?", help="User query")
    parser.add_argument("--chunk-size", type=int, default=450)
    parser.add_argument("--overlap", type=int, default=90)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--embedder",
        choices=["hashing", "sentence-transformers", "openai"],
        default=None,
        help="Embedding backend (default: hashing; with --load-index, the one the index was saved with)",
    )
    parser.add_argument(
        "--vector-store",
        choices=["numpy", "faiss"],
        default=None,
        help="Vector index (default: numpy; with --load-index, the one the index was saved with)",
    )
    parser.add_argument("--generate-with-llm", action="store_true", help="Call OpenAI for final generation")
    parser.add_argument(
        "--respect-word-boundaries",
        action="store_true",
        help="Trim chunks back to the previous space instead of splitting a word in half (--chunk-strategy fixed only)",
    )
    parser.add_argument(
        "--chunk-strategy",
        choices=["fixed", "recursive"],
        default="fixed",
        help="'fixed' uses character windows; 'recursive' packs whole paragraphs/sentences up to --chunk-size instead",
    )
    parser.add_argument(
        "--dedupe",
        action="store_true",
        help="Drop near-duplicate chunks (by token Jaccard overlap) before embedding",
    )
    parser.add_argument(
        "--dedupe-threshold",
        type=float,
        default=0.9,
        help="Jaccard similarity in (0, 1] above which two chunks count as duplicates (with --dedupe)",
    )
    parser.add_argument(
        "--retrieval",
        choices=["dense", "hybrid"],
        default="dense",
        help="'hybrid' fuses dense vector search with BM25 keyword search via Reciprocal Rank Fusion",
    )
    parser.add_argument(
        "--rerank",
        choices=["none", "lexical", "cross-encoder"],
        default="none",
        help="Rescore a broader candidate shortlist before taking the final top-k",
    )
    parser.add_argument(
        "--bm25-analyzer",
        choices=list(BM25_ANALYZERS),
        default="plain",
        help="How BM25 (hybrid retrieval, lexical rerank) tokenizes text: 'stemmed' drops stopwords and folds plurals",
    )
    parser.add_argument(
        "--mmr",
        action="store_true",
        help="Diversify the final top-k with Maximal Marginal Relevance instead of pure relevance ranking",
    )
    parser.add_argument(
        "--mmr-lambda",
        type=float,
        default=0.5,
        help="MMR relevance/diversity trade-off in [0, 1]; 1.0 = pure relevance, lower favors diversity",
    )
    parser.add_argument(
        "--save-index",
        type=str,
        default=None,
        help="Save the built index to this path (PATH.npz or PATH.faiss, PATH.chunks.json, PATH.meta.json)",
    )
    parser.add_argument(
        "--load-index",
        type=str,
        default=None,
        help="Load a saved index (numpy or faiss, with its embedder and citations) instead of re-embedding --doc",
    )
    parser.add_argument(
        "--output",
        choices=["text", "json"],
        default="text",
        help="'text' (default) prints the full step-by-step pipeline trace; 'json' prints one JSON object for scripting",
    )
    args = parser.parse_args()

    store: FaissVectorStore | NumpyVectorStore
    sources: dict[int, str] | None = None
    chunk_count_before_dedupe: int | None = None

    if args.load_index:
        store, saved_embedder, sources = load_index(args.load_index, vector_store=args.vector_store)
        args.vector_store = vector_store_name(store)
        args.embedder = resolve_index_embedder(args.embedder, saved_embedder)
        embedder = choose_embedder(args.embedder)
        chunks = store.chunks
        source_label = f"loaded index: {args.load_index}"
    else:
        args.embedder = args.embedder or "hashing"
        args.vector_store = args.vector_store or "numpy"
        embedder = choose_embedder(args.embedder)
        doc_paths = resolve_doc_paths(args.doc)
        source_label = args.doc if len(doc_paths) > 1 else str(doc_paths[0])

        # 1) Chunking (tagged with source filename + position for citations)
        sourced_chunks = chunk_documents(
            doc_paths,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            respect_word_boundaries=args.respect_word_boundaries,
            chunk_strategy=args.chunk_strategy,
        )
        chunk_count_before_dedupe = len(sourced_chunks)
        if args.dedupe:
            sourced_chunks = deduplicate_chunks(sourced_chunks, threshold=args.dedupe_threshold)
        chunks = [c.text for c in sourced_chunks]
        sources = {i: f"{c.source}#{c.index}" for i, c in enumerate(sourced_chunks)}

        # 2) Embeddings
        chunk_vectors = embedder.encode(chunks)

        # 3) Store vectors
        store = build_vector_store(args.vector_store, chunk_vectors, chunks)

        if args.save_index:
            save_index(store, args.save_index, args.embedder, sources)

    # 4) Retrieval + 5) Augmentation + generation
    result = retrieve_and_answer(
        args.query,
        embedder,
        store,
        chunks,
        top_k=args.top_k,
        retrieval=args.retrieval,
        rerank=args.rerank,
        bm25_analyzer=args.bm25_analyzer,
        mmr=args.mmr,
        mmr_lambda=args.mmr_lambda,
        generate_with_llm=args.generate_with_llm,
        sources=sources,
    )
    retrieved, prompt, answer = result.retrieved, result.prompt, result.answer

    if args.output == "json":
        payload = {
            "source": source_label,
            "chunks_created": len(chunks),
            "chunk_strategy": args.chunk_strategy,
            "deduped": (
                {"before": chunk_count_before_dedupe, "after": len(chunks), "threshold": args.dedupe_threshold}
                if chunk_count_before_dedupe is not None and args.dedupe
                else None
            ),
            "embedder": args.embedder,
            "vector_store": args.vector_store,
            "retrieval": args.retrieval,
            "rerank": args.rerank,
            "mmr": {"lambda": args.mmr_lambda} if args.mmr else None,
            "retrieved": [
                {
                    "chunk_id": item.chunk_id,
                    "score": item.score,
                    "text": item.text,
                    "source": sources.get(item.chunk_id) if sources else None,
                }
                for item in retrieved
            ],
            "prompt": prompt,
            "answer": answer,
        }
        print(json.dumps(payload, indent=2))
        return

    print("\n=== MY RAG LEARNING PIPELINE ===")
    print(f"Source: {source_label}")
    dedupe_note = (
        f", deduped {chunk_count_before_dedupe} -> {len(chunks)} at threshold={args.dedupe_threshold}"
        if chunk_count_before_dedupe is not None and args.dedupe
        else ""
    )
    print(f"Chunks created: {len(chunks)} (strategy={args.chunk_strategy}{dedupe_note})")
    print(f"Embedder: {args.embedder}")
    print(f"Vector store: {args.vector_store}")
    print(f"Retrieval: {args.retrieval}")
    print(f"Reranker: {args.rerank}")
    print(f"MMR: {'on (lambda=' + str(args.mmr_lambda) + ')' if args.mmr else 'off'}")

    print("\n--- Top Retrieved Chunks ---")
    for item in retrieved:
        preview = item.text.replace("\n", " ")[:180]
        citation = f"  source={sources[item.chunk_id]}" if sources and item.chunk_id in sources else ""
        print(f"- id={item.chunk_id:02d}  score={item.score:.4f}{citation}  text={preview}...")

    print("\n--- Grounded Prompt (Context Injection) ---")
    print(prompt)

    print("\n--- Final Answer ---")
    print(answer)


if __name__ == "__main__":
    main()
