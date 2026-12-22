"""
Build a support/FAQ bot from text you already have in memory: rows from a
database, scraped help pages, or a Python dict like this one. No files needed.

    python examples/faq_bot.py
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

FAQ = {
    "refunds": "Refunds are issued within 5 business days of approval. To request one, email support with your order ID.",
    "shipping": "Standard shipping takes 3 to 7 days. Express shipping arrives in 1 to 2 days for an extra fee.",
    "passwords": "To reset your password, click 'Forgot password' on the login page and follow the emailed link.",
    "cancellations": "Orders can be cancelled free of charge until they ship. After that, return the item for a refund.",
}

rag = SimpleRAG.from_texts(FAQ, embedder=EMBEDDER)

for question in ["How do I get my money back?", "I forgot my password", "Can I cancel my order?"]:
    best = rag.search(question, top_k=1)[0]
    print(f"Q: {question}\n   -> [{best.source}] {best.text}\n")
