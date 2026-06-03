from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import anthropic
import chromadb
from dotenv import load_dotenv

from rag.retrieve import TOP_K, Retrieved, retrieve

load_dotenv(override=True)  # .env is this project's source of truth; beat any stale shell vars

# Opus 4.8 per the claude-api skill's default. This is the cost lever: for this
# grounded-QA task (especially in repeated eval runs), claude-sonnet-4-6 or
# claude-haiku-4-5 are much cheaper with likely negligible quality loss.
ANSWER_MODEL = "claude-opus-4-8"
MAX_TOKENS = 1024  # manual answers are short; caps cost and stays well under timeout limits

SYSTEM_PROMPT = """You answer questions about a car owner's manual using only the provided excerpts.

Each excerpt is labeled with the manual page number(s) it came from.

Rules:
- Base your answer solely on the excerpts. Do not use outside knowledge about cars.
- Cite the page number(s) you relied on, like "(p. 38)".
- If the excerpts do not contain the answer, say so plainly — e.g. "The provided manual excerpts don't cover this." Never guess.
- Be concise and direct. Reply with the final answer only: no preamble, no restating the question, no exploratory reasoning."""


@dataclass
class Answer:
    query: str
    text: str
    retrieved: list[Retrieved]


@lru_cache(maxsize=1)
def _client() -> anthropic.Anthropic:
    return anthropic.Anthropic()


def _format_context(results: list[Retrieved]) -> str:
    blocks = []
    for r in results:
        c = r.chunk
        pages = f"p. {c.page_number}" if c.page_number == c.page_end else f"pp. {c.page_number}–{c.page_end}"
        blocks.append(f"[Excerpt {c.chunk_id} | {pages}]\n{c.text}")
    return "\n\n".join(blocks)


def answer(
    query: str,
    top_k: int = TOP_K,
    collection: chromadb.Collection | None = None,
) -> Answer:
    results = retrieve(query, top_k=top_k, collection=collection)
    user_message = (
        f"Manual excerpts:\n\n{_format_context(results)}\n\n"
        f"---\n\nQuestion: {query}"
    )

    response = _client().messages.create(
        model=ANSWER_MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )
    text = next((b.text for b in response.content if b.type == "text"), "").strip()
    return Answer(query=query, text=text, retrieved=results)
