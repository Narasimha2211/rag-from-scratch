"""
Ask questions about your own notes or docs.

    python examples/ask_your_notes.py data
    python examples/ask_your_notes.py ~/my-notes "What did we decide about caching?"

Point it at a .txt/.md file or a folder of them. With no question, it starts
an interactive prompt. Add --hybrid for documents full of exact terms
(error codes, product names, IDs).
"""

import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag_from_scratch import SimpleRAG  # noqa: E402

# Real semantic embeddings if installed, else the offline word-matching fallback.
EMBEDDER = "sentence-transformers" if importlib.util.find_spec("sentence_transformers") else "hashing"
if EMBEDDER == "hashing":
    print("Tip: pip install sentence-transformers for much better matching of paraphrased questions.\n")


HYBRID = "--hybrid" in sys.argv


def show(rag: SimpleRAG, question: str) -> None:
    result = rag.ask(question, retrieval="hybrid" if HYBRID else "dense")
    print(f"\nAnswer: {result.answer}\n\nSources:")
    for s in result.sources:
        print(f"  [{s.source}]  score={s.score:.2f}  {s.text[:90].replace(chr(10), ' ')}...")


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--hybrid"]
    if not args:
        sys.exit(__doc__)
    rag = SimpleRAG.from_path(Path(args[0]).expanduser(), embedder=EMBEDDER)
    print(f"Indexed {len(rag.chunks)} chunks from {args[0]}")

    if len(args) > 1:
        show(rag, " ".join(args[1:]))
        return
    while True:
        try:
            question = input("\nAsk (Enter to quit): ").strip()
        except EOFError:
            break
        if not question:
            break
        show(rag, question)


if __name__ == "__main__":
    main()
