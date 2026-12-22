"""
Use this repo for retrieval only, and send the grounded prompt to any LLM:
OpenAI, Anthropic, a local Ollama model, or anything else.

    python examples/bring_your_own_llm.py

Runs offline by default and prints the prompt it would send. Set
OPENAI_API_KEY to have it call OpenAI instead.
"""

import importlib.util
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag_from_scratch import SimpleRAG  # noqa: E402

# Real semantic embeddings if installed, else the offline word-matching fallback.
EMBEDDER = "sentence-transformers" if importlib.util.find_spec("sentence_transformers") else "hashing"
if EMBEDDER == "hashing":
    print("Tip: pip install sentence-transformers for much better matching of paraphrased questions.\n")

rag = SimpleRAG.from_path(Path(__file__).resolve().parent.parent / "data", embedder=EMBEDDER)
question = "Why does hybrid search combine BM25 with dense retrieval?"
sources = rag.search(question, top_k=3)

context = "\n\n".join(f"[{s.source}]\n{s.text}" for s in sources)
prompt = (
    "Answer using only the context below and cite sources in [brackets]. "
    "If the answer isn't there, say you don't know.\n\n"
    f"Context:\n{context}\n\nQuestion: {question}"
)


def call_llm(prompt: str) -> str:
    if os.getenv("OPENAI_API_KEY"):
        from openai import OpenAI

        return OpenAI().responses.create(model="gpt-4o-mini", input=prompt).output_text
    # Swap in any client here, e.g. a local model with Ollama:
    #   import ollama; return ollama.generate(model="llama3.2", prompt=prompt)["response"]
    return "(no OPENAI_API_KEY set: this is the prompt that would be sent)\n\n" + prompt


print(call_llm(prompt))
