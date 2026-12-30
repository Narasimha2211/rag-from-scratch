# rag-from-scratch

[![tests](https://github.com/Narasimha2211/rag-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/Narasimha2211/rag-from-scratch/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)
![no frameworks](https://img.shields.io/badge/LangChain%20%2F%20LlamaIndex-not%20used-lightgrey)

**A complete Retrieval-Augmented Generation pipeline written from first principles in plain Python + NumPy.**
Chunking, embeddings, vector search, BM25, hybrid fusion, reranking, MMR and evaluation are each implemented by hand in one readable file, so you can see exactly how RAG works instead of calling a framework.

![demo](docs/demo.gif)

## Quickstart

Runs fully offline with zero API keys (it falls back to a built-in hashing embedder):

```bash
git clone https://github.com/Narasimha2211/rag-from-scratch.git
cd rag-from-scratch
pip install numpy
python rag_from_scratch.py --doc data --query "Why do we use overlap in chunking?" --retrieval hybrid --rerank lexical
```

For real embeddings, FAISS, and the Streamlit UI: `pip install -r requirements.txt`, then `python -m streamlit run streamlit_app.py`.

## How it works

```mermaid
flowchart LR
    A[".txt documents"] --> B["Chunking<br/>fixed / recursive"]
    B --> C["Dedupe<br/>Jaccard"]
    C --> D["Embed<br/>hashing / sentence-transformers / OpenAI"]
    D --> E[("Vector store<br/>NumPy cosine / FAISS")]
    C --> F[("BM25 index")]
    Q(["Query"]) --> E
    Q --> F
    E --> G["Reciprocal Rank Fusion"]
    F --> G
    G --> H["Rerank<br/>lexical / cross-encoder"]
    H --> I["MMR diversity"]
    I --> J["Grounded prompt<br/>with citations"]
    J --> K(["Answer"])
```

## What's implemented

Everything below lives in [rag_from_scratch.py](rag_from_scratch.py). Optional libraries are only used where noted.

| Stage | Implemented from scratch | Optional backend |
|---|---|---|
| Chunking | `chunk_text` (overlapping windows), `chunk_text_recursive` (paragraph/sentence packing) | |
| Deduplication | `deduplicate_chunks` (token Jaccard) | |
| Embeddings | `HashingEmbedder` (offline, dependency-free) | sentence-transformers, OpenAI |
| Vector search | `NumpyVectorStore` (L2-normalized cosine as dot product), save/load as JSON + `.npz` | FAISS |
| Sparse retrieval | `BM25` | |
| Hybrid fusion | `reciprocal_rank_fusion`, `HybridRetriever` | |
| Reranking | `LexicalOverlapReranker` | cross-encoder |
| Diversity | `mmr_select` (Maximal Marginal Relevance) | |
| Generation | `build_grounded_prompt` (cite sources, abstain when unsupported), extractive fallback answer | OpenAI |
| Evaluation | `recall_at_k`, `mean_reciprocal_rank`, [eval_retrieval.py](eval_retrieval.py) | |

Also included: a 3-line [Python API](#use-it-on-your-own-documents) for your own documents, a [Streamlit app](streamlit_app.py) to try every option interactively, a `--output json` mode for scripting, and 136 tests with ruff + mypy in CI.

## Results on the bundled eval set

10 hand-labeled queries over the 2 sample documents (14 chunks), `python eval_retrieval.py`:

| config          | recall@5 | MRR   |
|-----------------|----------|-------|
| dense           | 0.950    | 0.767 |
| hybrid          | 0.950    | 0.900 |
| hybrid+lexical  | 0.950    | **1.000** |

Hybrid retrieval and reranking put the right chunk first more often. It's a small smoke test, not a benchmark; details [below](#measuring-retrieval-quality-on-this-projects-own-data).

## Use it on your own documents

Point it at a folder of `.txt` or `.md` files: your notes, docs, meeting minutes, a knowledge base.
Every answer comes with citations like `notes.md#2` (file name + chunk number), so you can check where it came from.

### From the command line

```bash
python rag_from_scratch.py --doc ~/my-notes --query "What did we decide about caching?"
```

### From Python, in 3 lines

```python
from rag_from_scratch import SimpleRAG

rag = SimpleRAG.from_path("my-notes/", embedder="sentence-transformers")
result = rag.ask("What did we decide about caching?")

print(result.answer)
for s in result.sources:
    print(s.source, round(s.score, 2))
```

Other things you can do with `SimpleRAG`:

```python
# Index text you already have in memory: database rows, scraped pages, API responses
rag = SimpleRAG.from_texts({"refunds": "Refunds are issued within 5 days...", "shipping": "..."})

# Retrieval only: get the top chunks with citations and send them to any LLM you like
chunks = rag.search("how long do refunds take?", top_k=3)

# Have OpenAI write the final answer from the retrieved context (needs OPENAI_API_KEY)
result = rag.ask("how long do refunds take?", generate_with_llm=True)

# Save the index so you don't re-embed every run, then load it later
# (the index remembers which embedder built it and the citations)
rag.save("my_index")
rag = SimpleRAG.load("my_index")
```

### In the browser

`python -m streamlit run streamlit_app.py`, upload your `.txt` or `.md` files, and try every setting with sliders, including the BM25 analyzer.

### Runnable examples

| Example | What it shows |
|---|---|
| [examples/ask_your_notes.py](examples/ask_your_notes.py) | Interactive Q&A over a folder of notes: `python examples/ask_your_notes.py ~/my-notes` |
| [examples/faq_bot.py](examples/faq_bot.py) | A support/FAQ bot built from a Python dict, no files needed |
| [examples/bring_your_own_llm.py](examples/bring_your_own_llm.py) | Use this repo for retrieval and send the grounded prompt to OpenAI, Ollama or any other LLM |

### Which settings should I use?

| Your situation | Use |
|---|---|
| Real use, questions phrased in your own words | `embedder="sentence-transformers"` (`pip install sentence-transformers`). The default `hashing` embedder only matches shared words. It's there so the repo runs offline with zero installs, not for real use. |
| Documents full of exact terms: error codes, product names, IDs, jargon | Add `retrieval="hybrid"` (and optionally `rerank="lexical"`), so BM25 can catch exact keywords that embeddings blur |
| Short, conversational content like an FAQ | Plain dense search (the default) |
| Lots of near-duplicate text | `from_path(..., dedupe=True)` and `ask(..., mmr=True)` |
| Hybrid search on conversational questions ("how do I...", "I can't...") | Add `bm25_analyzer="stemmed"` (CLI: `--bm25-analyzer stemmed`), so BM25 ignores filler words and matches plurals (see below) |

These recommendations come from measurements, and they cut both ways:

- On the bundled technical docs, hybrid + reranking ranked the right chunk first more often (MRR 0.767 → 1.000, [table above](#results-on-the-bundled-eval-set)).
- On the FAQ in [examples/faq_bot.py](examples/faq_bot.py), with 6 test questions, sentence-transformers with plain dense search got **6/6**, and adding hybrid search dropped it to **4/6**. Paraphrased questions like "I can't log in" share few words with the answer, so BM25 matched common words like "can" in the wrong entry instead.

So measure on your own data: put a few questions and their correct chunks in a JSON file like
[data/eval_queries.json](data/eval_queries.json), then run:

```bash
python eval_retrieval.py --docs my-notes --queries my_queries.json --embedder sentence-transformers
```

Chunk labels are the citations the CLI prints (`notes.md#2`). If a label doesn't exist with your
chunking settings, the script lists the valid ones.

## Why I built this

I wanted to understand the internals of RAG, not just call a library API: why overlap matters, why cosine similarity needs normalized vectors, why dense search misses exact keywords, and how much reranking actually helps. Building every stage myself, and measuring it, answered those questions. The sections below go deeper into each design choice.

---

## Hybrid retrieval + reranking

Dense embedding search is weak on exact keyword/entity matches (rare terms,
IDs, names) since they get diluted into a fixed-size vector. Sparse lexical
search (BM25) is weak on synonyms and paraphrase. Recent RAG research
consistently finds that combining both, then reranking the combined
shortlist, outperforms any single method:

- Cormack, Clarke & Buettcher (2009), *Reciprocal Rank Fusion outperforms
  Condorcet and Individual Rank Learning Methods* — source of the RRF fusion
  formula (`score = Σ 1 / (k + rank)`, `k=60`) used here.
- 2025–2026 RAG surveys (e.g. [arXiv:2506.00054](https://arxiv.org/abs/2506.00054))
  and benchmark studies report hybrid retrieval + reranking as the two
  highest-ROI additions over naive single-method retrieval — one 2026
  benchmark measured +17.4% relative Recall@5 from adding reranking on top of
  hybrid retrieval alone, and found BM25 alone even outperformed a
  state-of-the-art dense retriever on most metrics for keyword-heavy documents.

A reranker scores each `(query, chunk)` pair jointly instead of comparing
independently-computed vectors, which is why it's applied as a second pass
over a retriever's shortlist rather than as the retriever itself.

Try it:

```bash
python rag_from_scratch.py --query "Why do we use overlap in chunking?" --retrieval hybrid --rerank lexical
```

`BM25`, `reciprocal_rank_fusion`, and `LexicalOverlapReranker` are all
implemented from scratch in [rag_from_scratch.py](rag_from_scratch.py) —
no extra dependency required. `CrossEncoderReranker` is optional
(`sentence-transformers`).

---

## Measuring retrieval quality on this project's own data

The external benchmarks above are the reason hybrid + reranking is here at
all, but they're not *this* pipeline, on *this* chunking, on *these*
documents. [eval_retrieval.py](eval_retrieval.py) closes that gap: it builds
one index over `data/` (`HashingEmbedder`, dependency-free) and runs the 10
hand-labeled queries in [data/eval_queries.json](data/eval_queries.json)
through `recall_at_k`/`mean_reciprocal_rank` for each retrieval
configuration.

```bash
python eval_retrieval.py
# or: make eval
```

Measured on the two sample documents (`data/knowledge_base.txt`,
`data/bm25_and_hybrid_search.txt`, 14 chunks total):

| config          | recall@5 | MRR   |
|-----------------|----------|-------|
| dense           | 0.950    | 0.767 |
| hybrid          | 0.950    | 0.900 |
| hybrid+lexical  | 0.950    | 1.000 |

Recall@5 barely moves here because the corpus is tiny (5 of 14 chunks is a
lot of headroom), so it isn't a useful signal at this scale — but MRR shows
the effect clearly: hybrid retrieval and reranking don't just find the right
chunk, they rank it higher, and higher-ranked evidence matters more once
`--top-k` is small in a real deployment. This is a 10-query smoke test
against two short documents, not a rigorous benchmark — treat the numbers as
a sanity check that the pipeline's own retrieval choices behave the way the
research they're based on predicts, not as a substitute for evaluating on
your own documents and queries.

These numbers can't go stale: a test re-runs the eval and fails if any
table in this README no longer matches. To track your own scores over time
or in CI, use `python eval_retrieval.py --output json`, which prints every
config's recall and MRR as one JSON object.

---

## Diversity with MMR

Optimizing purely for relevance can waste a limited top-k on several
near-duplicate chunks that all happen to score well, instead of covering the
query from multiple angles. [Maximal Marginal Relevance](https://www.cs.cmu.edu/~jgc/publication/The_Use_of_MMR_Diversity_Based_LTMIR_1998.pdf)
(Carbonell & Goldstein, 1998) greedily re-selects the final top-k, trading
relevance off against similarity to chunks already picked:

```bash
python rag_from_scratch.py --query "Why do we use overlap in chunking?" --mmr --mmr-lambda 0.3
```

`--mmr-lambda` (default `0.5`) controls the trade-off: `1.0` ignores
redundancy entirely (same order as without `--mmr`); lower values favor
diversity more strongly. It composes with `--retrieval hybrid` and
`--rerank`, since `mmr_select` diversifies whatever candidate order they
produce using the underlying chunk embeddings. Also available in the
Streamlit app as a "Diversify with MMR" checkbox + lambda slider.

---

## Chunking strategies

`--chunk-strategy fixed` (the default) is easy to reason about but cuts at
an arbitrary character offset — even with `--respect-word-boundaries`, a
window can still land in the middle of a sentence, splitting a fact across
two chunks in a way overlap only partially compensates for.

`--chunk-strategy recursive` splits along a hierarchy of natural
boundaries instead — paragraphs first, then sentences — and greedily packs
the resulting units up to `--chunk-size`, carrying trailing sentences into
the next chunk for `--overlap` the same way the fixed strategy does for
characters. A sentence longer than `--chunk-size` (no smaller boundary left
to respect) falls back to a character-level split. The trade-off is chunk
sizes that vary more, since packing stops at a sentence boundary rather
than exactly at `--chunk-size`:

```bash
python rag_from_scratch.py --doc data --chunk-strategy recursive --chunk-size 300
```

`chunk_text_recursive()` (the standalone splitter) and the paragraph/sentence
unit-packing it's built on are implemented from scratch in
[rag_from_scratch.py](rag_from_scratch.py), same as the rest of this project.
Also available in the Streamlit app as a "Chunk Strategy" selector.

---

## Deduplicating chunks

Heavy `--overlap` (or repeated boilerplate across documents -- headers,
disclaimers, section titles) can produce chunks that are effectively the
same text. Left in, they waste embedding calls, waste index space, and can
crowd a genuinely different chunk out of a limited `--top-k` at retrieval
time. `--dedupe` drops near-duplicate chunks (keeping the first occurrence)
before embedding, comparing chunks by token Jaccard overlap rather than
exact string equality:

```bash
python rag_from_scratch.py --doc data --chunk-size 200 --overlap 190 --dedupe --dedupe-threshold 0.8
```

`--dedupe-threshold` (default `0.9`) is the Jaccard similarity above which
two chunks count as duplicates; `1.0` only drops exact token-set matches,
lower values drop more aggressively. `deduplicate_chunks()` reuses BM25's
`_tokenize`, implemented from scratch, same as the rest of this project.
Also available in the Streamlit app as a "Deduplicate near-identical chunks"
checkbox + threshold slider.

---

## BM25 analyzers: plain vs. stemmed

By default BM25 matches lowercase words exactly (`--bm25-analyzer plain`). That has two weaknesses:
"refund" doesn't match "Refunds", and on small corpora filler words like "can" or "do" still carry
enough weight to decide a match. `--bm25-analyzer stemmed` drops common stopwords and folds plurals
with Harman's S-stemmer (1991), a deliberately conservative stemmer: "refunds" → "refund",
"queries" → "query". Both are implemented from scratch (`analyze`, `s_stem`, `STOPWORDS`).

```bash
python rag_from_scratch.py --doc data --retrieval hybrid --rerank lexical --bm25-analyzer stemmed --query "..."
python eval_retrieval.py --bm25-analyzer stemmed
```

Measured, hybrid + lexical rerank:

| Test set | plain | stemmed |
|---|---|---|
| FAQ (6 paraphrased/keyword questions), sentence-transformers | 4/6 | **5/6** |
| FAQ, offline hashing embedder | 2/6 | **3/6** |
| Bundled eval, hashing embedder, MRR | **1.000** | 0.950 |
| Bundled eval, hybrid only (no rerank), MRR | 0.900 | **0.950** |

It isn't the default because it isn't a strict win. On the bundled eval, one query ("Why do we use
overlap in chunking?") drops from rank 1 to rank 2. Its rank-1 result partly came from matching
"why", "do", "we" and "in". Try both on your own data with `eval_retrieval.py`.

Also available in the Streamlit app as a "BM25 Analyzer" selector. It is enabled when hybrid
retrieval or the lexical reranker is on, the only two places BM25 runs.

---

## Scripting with `--output json`

The default `text` output is a step-by-step trace meant for reading in a
terminal; `--output json` prints a single JSON object instead, for piping
into `jq`, feeding another program, or asserting against in a test:

```bash
python rag_from_scratch.py --query "Why do we use overlap in chunking?" --output json | jq '.answer'
```

The object includes the run's config (`chunk_strategy`, `deduped`,
`embedder`, `vector_store`, `retrieval`, `rerank`, `mmr`) alongside
`retrieved` (each chunk's `chunk_id`/`score`/`text`/`source`), the full
`prompt`, and the final `answer`.

---

## Saving/loading an index

Re-embedding on every run is wasteful once you're using a real embedder
(API calls, a local transformer model). Save a built `numpy` index and
reload it later instead:

```bash
python rag_from_scratch.py --embedder sentence-transformers --save-index my_index
python rag_from_scratch.py --load-index my_index --query "..."
```

This writes `my_index.npz` (the embedding matrix), `my_index.chunks.json`
(the chunk texts) and `my_index.meta.json` (the embedder it was built with
and each chunk's citation). All plain JSON or NumPy arrays, not pickle, so
loading your own index file can't execute arbitrary code.

You don't repeat `--embedder` when loading: the index uses the one it was
built with, and citations like `knowledge_base.txt#1` come back too. Passing
a different `--embedder` is an error, because comparing vectors from two
different models gives meaningless scores.

FAISS indexes save and load the same way. `--vector-store faiss --save-index my_index` writes
`my_index.faiss` (FAISS's own binary format, via `faiss.write_index`) in place of the `.npz`.
`--load-index` picks the right store from the metadata, so you don't repeat `--vector-store` either.

---

## Full setup and development

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run CLI:

```bash
python rag_from_scratch.py --query "Why do we use overlap in chunking?"
```

3. Run Streamlit:

```bash
python -m streamlit run streamlit_app.py
```

4. Run tests (with coverage):

```bash
pip install -r requirements-dev.txt
pytest -v --cov=rag_from_scratch --cov-report=term-missing
```

Tests, linting (`ruff`), and type checking (`mypy`) run automatically on every push/PR via
[GitHub Actions](.github/workflows/tests.yml).

Or use the `Makefile` shortcuts once dev dependencies are installed:

```bash
make check      # lint + typecheck + test (what CI runs)
make coverage   # test with coverage report
make run        # run the CLI with a sample query
make eval       # measure retrieval quality (recall@k, MRR) on data/eval_queries.json
make streamlit  # launch the Streamlit app
```

---

## Sample learning insights

- **Overlap matters** because semantic boundaries rarely match fixed chunk boundaries.
- **Cosine similarity** works best when embeddings are L2-normalized.
- **Grounded prompts** are critical to reduce hallucinations.
- Retrieval quality strongly impacts final answer quality.

