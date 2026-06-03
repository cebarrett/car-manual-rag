"""Thin CLI over rag.retrieve. Step 6 will add Claude-generated answers here;
for now it's a retrieval inspector so we can debug what comes back."""
from __future__ import annotations

import argparse

from rag.retrieve import TOP_K, format_retrieved, retrieve


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the car manual (retrieval only, for now)")
    parser.add_argument("query", help="question to ask the manual")
    parser.add_argument("--top-k", type=int, default=TOP_K, help=f"chunks to retrieve (default {TOP_K})")
    parser.add_argument("--full", action="store_true", help="print full chunk text instead of a preview")
    args = parser.parse_args()

    results = retrieve(args.query, top_k=args.top_k)
    print(f"Query: {args.query!r}")
    print(f"Retrieved {len(results)} chunks:")
    print(format_retrieved(results, preview=0 if args.full else 400))


if __name__ == "__main__":
    main()
