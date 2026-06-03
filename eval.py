"""Eval harness: run a fixed question set through the full RAG pipeline and
print retrieved chunks + answers for eyeballing. Plain text, top-to-bottom.

Run after changing extraction/chunking/retrieval/prompt to judge whether the
change helped. Opens the chroma collection once and reuses it (plus the
memoized API clients) across all questions, so the loop is cheap to repeat.

  python eval.py
"""
from __future__ import annotations

import os

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")  # silence chromadb telemetry before it imports

from rag.answer import ANSWER_MODEL, answer
from rag.index import get_collection
from rag.retrieve import TOP_K

# Spread across the manual: safety, controls, maintenance, specs, warnings,
# operation, child safety — plus one deliberately out-of-scope question to
# confirm the no-hallucination guardrail. Add your own freely.
QUESTIONS = [
    "How do I adjust the head restraint height?",
    "How do I connect my phone to the car via Bluetooth?",
    "What type of engine oil should I use?",
    "What is the recommended tire pressure?",
    "What does the brake system warning light mean?",
    "How do I set the cruise control?",
    "How do I install a child seat using the LATCH anchors?",
    "What is the current price of gasoline?",  # out-of-scope: should refuse
]


def _one_line(text: str, width: int = 100) -> str:
    flat = " ".join(text.split())
    return flat[:width] + ("…" if len(flat) > width else "")


def main() -> None:
    coll = get_collection()  # open once; reused across every question
    print(f"Eval: {len(QUESTIONS)} questions | model={ANSWER_MODEL} | top_k={TOP_K}\n")

    for i, q in enumerate(QUESTIONS, 1):
        print("=" * 80)
        print(f"Q{i}: {q}")
        print("=" * 80)
        result = answer(q, collection=coll)

        print("Retrieved:")
        for rank, r in enumerate(result.retrieved, 1):
            c = r.chunk
            pages = f"p.{c.page_number}" if c.page_number == c.page_end else f"p.{c.page_number}–{c.page_end}"
            print(f"  [{rank}] {c.chunk_id} {pages:<11} ({r.score:.2f})  {_one_line(c.text)}")

        print(f"\nANSWER:\n{result.text}\n")


if __name__ == "__main__":
    main()
