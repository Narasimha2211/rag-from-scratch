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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    eval_queries = load_eval_queries(args.queries)

    doc_paths = resolve_doc_paths(args.docs)
    sourced_chunks = chunk_documents(
        doc_paths, chunk_size=args.chunk_size, overlap=args.overlap, chunk_strategy=args.chunk_strategy
    )
    chunks = [c.text for c in sourced_chunks]
    label_to_id = {f"{c.source}#{c.index}": i for i, c in enumerate(sourced_chunks)}

    unknown = sorted({label for item in eval_queries for label in item["relevant"]} - label_to_id.keys())
    if unknown:
        sys.exit(
            f"Unknown chunk label(s) in {args.queries}: {', '.join(unknown)}\n"
            f"Valid labels with these chunking settings: {', '.join(label_to_id)}"
        )

    embedder = choose_embedder(args.embedder)
    store = build_vector_store("numpy", embedder.encode(chunks), chunks)
    top_k = args.top_k

    print(f"Indexed {len(chunks)} chunks from {len(doc_paths)} document(s) in '{args.docs}'")
    print(f"Evaluating {len(eval_queries)} queries at top-{top_k} (embedder={args.embedder}, bm25={args.bm25_analyzer})\n")

    header = f"{'config':<20} {'recall@' + str(top_k):>10} {'MRR':>8}"
    print(header)
    print("-" * len(header))

    for retrieval, rerank in CONFIGS:
        rankings = []
        relevant_ids_per_query = []
        recalls = []

        for item in eval_queries:
            relevant_ids = {label_to_id[label] for label in item["relevant"]}
            result = retrieve_and_answer(
                item["query"], embedder, store, chunks, top_k=top_k, retrieval=retrieval, rerank=rerank,
                bm25_analyzer=args.bm25_analyzer,
            )
            rankings.append(result.retrieved)
            relevant_ids_per_query.append(relevant_ids)
            recalls.append(recall_at_k(result.retrieved, relevant_ids))

        mean_recall = sum(recalls) / len(recalls)
        mrr = mean_reciprocal_rank(rankings, relevant_ids_per_query)

        label = retrieval if rerank == "none" else f"{retrieval}+{rerank}"
        print(f"{label:<20} {mean_recall:>10.3f} {mrr:>8.3f}")


if __name__ == "__main__":
    main()
