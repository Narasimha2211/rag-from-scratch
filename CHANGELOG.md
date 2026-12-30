# Changelog

## Unreleased

- CI: tests now run on Python 3.10, 3.12 and 3.14 (was 3.10 and 3.12), and the workflow also
  runs weekly, so an upstream release that breaks the unpinned dependencies is caught without
  waiting for a commit. Updated `actions/checkout` and `actions/setup-python` to v7, off the
  deprecated Node.js 20 runtime.
- FAISS indexes can be saved and loaded (`--vector-store faiss --save-index`, `SimpleRAG.save`
  with `vector_store="faiss"`), like numpy ones. Before, all three entry points refused. The
  index is written with `faiss.write_index` (not pickle) next to the usual `.chunks.json` and
  `.meta.json`. The metadata now records the vector store, so `--load-index` and
  `SimpleRAG.load()` pick it automatically, and asking for a different one is a clear error.
  FAISS indexes saved without metadata are detected by their `.faiss` file. Loading checks
  that the vector count matches the chunk count.
- Streamlit app caught up with the CLI: it accepts `.md` uploads as well as `.txt` (from
  `SUPPORTED_EXTENSIONS`, so the two can't drift), has a BM25 Analyzer option (enabled only
  when hybrid retrieval or the lexical reranker uses BM25), and finds the sample document
  relative to the script, so `streamlit run path/to/streamlit_app.py` works from any directory.
- First tests for the Streamlit app (`tests/test_streamlit_app.py`, headless via Streamlit's
  `AppTest`): default document, `.md` upload with citation, analyzer enable/disable, and a
  hybrid + lexical + stemmed run. CI now installs streamlit so they run instead of skipping.
- `eval_retrieval.py --output json` prints every config's recall and MRR as one JSON object,
  for tracking scores over time or gating CI. The scoring loop is now an importable
  `evaluate()` function.
- A test re-runs the bundled eval and checks it against every results table in the README
  (and the stemmed-analyzer MRR rows), so the published numbers fail CI if they go stale.
- Saved indexes now include `PATH.meta.json` with the embedder that built them and each
  chunk's citation. `--load-index` and `SimpleRAG.load()` use that embedder automatically
  (the README's own `--embedder sentence-transformers --save-index` then `--load-index`
  example failed with a dimension error before) and loaded indexes keep their citations
  instead of losing them. Asking for a different embedder raises a clear error. Indexes
  saved without the metadata file still load, with the previous defaults.
- Querying an index with a different embedder than it was built with (e.g. `--load-index`
  with another `--embedder`) now raises a clear `ValueError` naming both dimensions, instead
  of a NumPy `matmul` / FAISS shape error. Applies to both vector stores.
- Added a `stemmed` BM25 analyzer (`--bm25-analyzer stemmed`, `bm25_analyzer=` in
  `retrieve_and_answer`/`SimpleRAG`/`LexicalOverlapReranker`): drops stopwords and folds plurals
  with a from-scratch Harman S-stemmer. Measured +1/6 on the FAQ set (both embedders) and
  hybrid-only MRR 0.900 -> 0.950, but hybrid+lexical MRR 1.000 -> 0.950 on the bundled eval,
  so `plain` stays the default.
- `eval_retrieval.py` takes `--docs`, `--queries`, `--embedder`, `--chunk-size`, `--overlap`,
  `--chunk-strategy` and `--top-k`, so retrieval settings can be measured on your own
  documents without editing the script. Unknown chunk labels now produce a clear error
  listing the valid labels instead of a `KeyError`.
- Added `SimpleRAG`, a small high-level API (`from_path`, `from_texts`, `ask`, `search`,
  `save`/`load`) that wires the existing pipeline steps together so the project can be
  used on your own documents in a few lines. Defaults match the CLI (dense, no rerank).
- Directory ingestion now includes `.md` files as well as `.txt`.
- Fixed `LexicalOverlapReranker` silently dropping candidates with zero term overlap.
  First-stage (e.g. dense) results that match by meaning but share no words with the
  query are now kept, ranked after lexical matches, so `top_k` is honored.
- Added runnable `examples/` (notes Q&A, FAQ bot, bring-your-own-LLM) and a README
  section on using the project with your own documents, including when hybrid
  retrieval helps and when it hurts.
- README: added a quickstart that runs offline with only NumPy, a terminal demo
  (`docs/demo.gif`, regenerated from `docs/demo.tape` with vhs), a Mermaid pipeline
  diagram, a table mapping each RAG stage to its implementation, and the eval results
  up front. Added an MIT `LICENSE`.
- Wired chunk strategy, deduplication, and MMR into the Streamlit app: sidebar controls
  for `chunk_strategy`, `dedupe`/`dedupe_threshold`, and `mmr`/`mmr_lambda` mirroring the
  CLI's equivalent flags. The upload handler now builds `SourcedChunk`s directly and calls
  `chunk_text_recursive`/`deduplicate_chunks` (previously CLI-only), so the two entry
  points no longer diverge on which chunking/dedup features are available.
- Added `--output {text,json}` (default `text`): `json` prints one JSON object (run
  config, retrieved chunks, prompt, answer) instead of the step-by-step trace, for
  scripting/automation. Covered by a subprocess-based CLI test, matching the existing
  pattern used for `HashingEmbedder`'s determinism test.
- Added chunk deduplication (`--dedupe`, `--dedupe-threshold`, default `0.9`):
  `deduplicate_chunks` drops near-duplicate chunks (by token Jaccard overlap, reusing
  BM25's `_tokenize`) before embedding, keeping the first occurrence. Heavy `--overlap`
  or repeated boilerplate across documents could otherwise waste embedding calls and
  crowd a genuinely different chunk out of a limited `--top-k`.
- Added a recursive/paragraph-aware chunking strategy (`--chunk-strategy {fixed,recursive}`,
  default `fixed`): `chunk_text_recursive` splits along a hierarchy of natural boundaries
  (paragraphs, then sentences) instead of a fixed character offset, then greedily packs the
  resulting units up to `--chunk-size` with `--overlap` carried across the boundary the same
  way the fixed strategy does for characters. Falls back to `chunk_text`'s character windows
  for a single unit longer than `--chunk-size`. Wired through `chunk_document`/`chunk_documents`.
- Added Maximal Marginal Relevance (`--mmr`, `--mmr-lambda`): `mmr_select` greedily
  re-selects the final top-k trading relevance off against redundancy (Carbonell &
  Goldstein, 1998), so results aren't dominated by several near-duplicate chunks.
  Relevance is derived from each candidate's incoming rank (like `reciprocal_rank_fusion`,
  to stay agnostic to dense/BM25/cross-encoder score scales); redundancy always uses
  cosine similarity in embedding space via new `NumpyVectorStore.get_vectors` /
  `FaissVectorStore.get_vectors` methods. Wired into `retrieve_and_answer()`, so it composes
  with `--retrieval hybrid` and `--rerank` for both the CLI and Streamlit.
- Added `eval_retrieval.py`, a runnable evaluation harness measuring `recall_at_k` and
  `mean_reciprocal_rank` (both new, with tests) over 10 hand-labeled queries in
  `data/eval_queries.json`, comparing dense / hybrid / hybrid+lexical-rerank side by side
  (`make eval`). Measured on the two sample documents: MRR goes 0.767 (dense) -> 0.900
  (hybrid) -> 1.000 (hybrid+rerank), backing the hybrid/reranking claims elsewhere in this
  changelog with a number computed on this project's own pipeline instead of only external
  benchmarks. See the README's "Measuring retrieval quality" section for the important caveat
  that this is a 10-query smoke test on two short documents, not a rigorous benchmark.
- Added multi-document ingestion: `--doc` now accepts a directory of `.txt` files (in addition
  to a single file), each ingested and chunked separately so citations stay tied to the right
  source (`resolve_doc_paths`, `chunk_documents`). Streamlit's uploader now accepts multiple
  files for the same effect. Added `data/bm25_and_hybrid_search.txt` as a second sample
  document so there's a real second file to ingest.
- Added source citations: chunks are now tagged with where they came from
  (`chunk_document`/`SourcedChunk`, e.g. `knowledge_base.txt#2`) and both the CLI output and
  the grounded prompt show it via `build_grounded_prompt`'s new `sources` parameter. Not
  available when using `--load-index`, since a saved index doesn't persist source metadata.
- Extracted `retrieve_and_answer()`/`build_vector_store()` in `rag_from_scratch.py` so the CLI
  and Streamlit app share one implementation of retrieval->reranking->generation instead of
  two copies that could silently drift apart as retrieval options were added.
- Added mypy static type checking with a dedicated CI job; fixed the issues it caught
  (implicit `None` typing on `FaissVectorStore.index`, a `store` variable inferred from only
  one branch of an if/else) and dropped now-redundant inline `# type: ignore` comments in
  favor of per-module overrides in `pyproject.toml`.
- Added `NumpyVectorStore.save`/`.load` (`--save-index`/`--load-index`) so a built index can
  be persisted to disk instead of re-embedding on every run. Uses plain JSON for the chunk
  texts (not pickle) so loading an index file can't execute arbitrary code.
- Added reranking (`--rerank {none,lexical,cross-encoder}`): `LexicalOverlapReranker`
  (dependency-free, reuses BM25 over the candidate shortlist) and `CrossEncoderReranker`
  (optional, `sentence-transformers`). Completes the "hybrid retrieval + reranking" pairing
  that 2025–2026 RAG research reports as the two highest-ROI additions over naive retrieval.
- Added hybrid retrieval: a from-scratch `BM25` sparse retriever fused with dense vector
  search via `reciprocal_rank_fusion` (Cormack, Clarke & Buettcher, 2009). Grounded in
  2025–2026 RAG survey/benchmark findings that hybrid + fusion is the highest-ROI upgrade
  over single-method retrieval. Available via CLI `--retrieval hybrid` and a Streamlit
  retrieval-mode selector.
- Added coverage reporting to CI (`pytest-cov`) and a CI status badge in the README.
- Added an optional `respect_word_boundaries` chunking mode (CLI `--respect-word-boundaries`,
  Streamlit checkbox) so chunk edges land on whitespace instead of splitting a word in half.
- Added `ruff` linting with a dedicated CI job; fixed the issues it caught (unused import,
  unsorted imports).
- Pinned minimum versions in `requirements.txt` instead of leaving dependencies unbounded.
- Fixed `HashingEmbedder` using Python's per-process-randomized `hash()`, which made the
  offline fallback embedder non-deterministic across runs; switched to a stable md5-based hash.
- Added a `pytest` suite (`tests/`) covering chunking, normalization, the vector store, and
  prompt/answer construction, plus a GitHub Actions workflow to run it on push/PR.
