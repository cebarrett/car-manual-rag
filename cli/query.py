"""Thin CLI over the RAG pipeline: retrieve chunks, then generate a cited answer.
Use --show-chunks to inspect what was retrieved before the answer (retrieval debugging)."""
from __future__ import annotations

import argparse

from rag.answer import answer
from rag.retrieve import TOP_K, format_retrieved


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the car manual a question")
    parser.add_argument("query", help="question to ask the manual")
    parser.add_argument("--top-k", type=int, default=TOP_K, help=f"chunks to retrieve (default {TOP_K})")
    parser.add_argument("--show-chunks", action="store_true", help="print retrieved chunks before the answer")
    parser.add_argument("--full", action="store_true", help="with --show-chunks, print full chunk text")
    args = parser.parse_args()

    result = answer(args.query, top_k=args.top_k)

    if args.show_chunks:
        print(f"Retrieved {len(result.retrieved)} chunks:")
        print(format_retrieved(result.retrieved, preview=0 if args.full else 400))
        print("\n" + "=" * 60 + "\nANSWER\n" + "=" * 60)

    print(result.text)


if __name__ == "__main__":
    main()
