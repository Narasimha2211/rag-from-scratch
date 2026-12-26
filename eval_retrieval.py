#!/usr/bin/env python3
"""
Measures retrieval quality (recall@k, MRR) on this project's own sample
documents (data/eval_queries.json), across dense / hybrid / hybrid+rerank
configurations. The README/CHANGELOG cite external RAG benchmarks for why
hybrid retrieval and reranking help; this reports a number computed on this
project's own chunking/embedding choices instead of only citing those
benchmarks.

Uses the dependency-free HashingEmbedder by default so this runs anywhere
with no extra installs (and matches what CI can exercise).

Run:
  python eval_retrieval.py
  python eval_retrieval.py --docs my-notes --queries my_queries.json --embedder sentence-transformers
  python eval_retrieval.py --output json   # machine-readable, e.g. to track scores over time

A queries file is a JSON list of {"query": ..., "relevant": ["file.md#0", ...]},
where each label is a chunk's citation (file name + chunk number, as shown in
the CLI output) for the chunking settings you evaluate with.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rag_from_scratch import (
    build_vector_store,
    choose_embedder,
    chunk_documents,
    mean_reciprocal_rank,
    recall_at_k,
    resolve_doc_paths,
    retrieve_and_answer,
)

EVAL_QUERIES_PATH = Path("data/eval_queries.json")
DOC_DIR = "data"
CHUNK_SIZE = 450
OVERLAP = 90
TOP_K = 5

# (retrieval mode, reranker) pairs to compare.
CONFIGS = [
    ("dense", "none"),
    ("hybrid", "none"),
    ("hybrid", "lexical"),
]


def load_eval_queries(path: Path = EVAL_QUERIES_PATH) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure recall@k and MRR across retrieval configurations.")
    parser.add_argument("--docs", default=DOC_DIR, help="A .txt/.md file or a directory of them (default: data)")
    parser.add_argument("--queries", type=Path, default=EVAL_QUERIES_PATH, help="Labeled queries JSON file")
    parser.add_argument(
        "--embedder", choices=["hashing", "sentence-transformers", "openai"], default="hashing"
    )
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=OVERLAP)
    parser.add_argument("--chunk-strategy", choices=["fixed", "recursive"], default="fixed")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--bm25-analyzer", choices=["plain", "stemmed"], default="plain")
    parser.add_argument(
        "--output", choices=["table", "json"], default="table",
        help="'table' (default) for reading; 'json' prints one object with every config's scores",
    )
    return parser.parse_args(argv)


def evaluate(
    docs: str | Path = DOC_DIR,
    queries: str | Path = EVAL_QUERIES_PATH,
    embedder: str = "hashing",
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
    chunk_strategy: str = "fixed",
    top_k: int = TOP_K,
    bm25_analyzer: str = "plain",
) -> dict:
    """
    Run every config in CONFIGS over the labeled queries and return
    {"chunks": N, "documents": N, "queries": N, "top_k": k,
     "results": {"dense": {"recall": r, "mrr": m}, ...}}.
    Raises ValueError if a query names a chunk label that doesn't exist.
    """
    eval_queries = load_eval_queries(Path(queries))
    doc_paths = resolve_doc_paths(str(docs))
    sourced_chunks = chunk_documents(doc_paths, chunk_size=chunk_size, overlap=overlap, chunk_strategy=chunk_strategy)
    chunks = [c.text for c in sourced_chunks]
    label_to_id = {f"{c.source}#{c.index}": i for i, c in enumerate(sourced_chunks)}

    unknown = sorted({label for item in eval_queries for label in item["relevant"]} - label_to_id.keys())
    if unknown:
        raise ValueError(
            f"Unknown chunk label(s) in {queries}: {', '.join(unknown)}\n"
            f"Valid labels with these chunking settings: {', '.join(label_to_id)}"
        )

    emb = choose_embedder(embedder)
    store = build_vector_store("numpy", emb.encode(chunks), chunks)

    results: dict[str, dict[str, float]] = {}
    for retrieval, rerank in CONFIGS:
        rankings = []
        relevant_ids_per_query = []
        recalls = []
        for item in eval_queries:
            relevant_ids = {label_to_id[label] for label in item["relevant"]}
            result = retrieve_and_answer(
                item["query"], emb, store, chunks, top_k=top_k, retrieval=retrieval, rerank=rerank,
                bm25_analyzer=bm25_analyzer,
            )
            rankings.append(result.retrieved)
            relevant_ids_per_query.append(relevant_ids)
            recalls.append(recall_at_k(result.retrieved, relevant_ids))

        label = retrieval if rerank == "none" else f"{retrieval}+{rerank}"
        results[label] = {
            "recall": sum(recalls) / len(recalls),
            "mrr": mean_reciprocal_rank(rankings, relevant_ids_per_query),
        }

    return {
        "chunks": len(chunks),
        "documents": len(doc_paths),
        "queries": len(eval_queries),
        "top_k": top_k,
        "embedder": embedder,
        "bm25_analyzer": bm25_analyzer,
        "results": results,
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        report = evaluate(
            docs=args.docs, queries=args.queries, embedder=args.embedder, chunk_size=args.chunk_size,
            overlap=args.overlap, chunk_strategy=args.chunk_strategy, top_k=args.top_k,
            bm25_analyzer=args.bm25_analyzer,
        )
    except ValueError as exc:
        sys.exit(str(exc))

    if args.output == "json":
        print(json.dumps(report, indent=2))
        return

    top_k = report["top_k"]
    print(f"Indexed {report['chunks']} chunks from {report['documents']} document(s) in '{args.docs}'")
    print(f"Evaluating {report['queries']} queries at top-{top_k} (embedder={args.embedder}, bm25={args.bm25_analyzer})\n")

    header = f"{'config':<20} {'recall@' + str(top_k):>10} {'MRR':>8}"
    print(header)
    print("-" * len(header))
    for label, scores in report["results"].items():
        print(f"{label:<20} {scores['recall']:>10.3f} {scores['mrr']:>8.3f}")


if __name__ == "__main__":
    main()
