from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

from rag.extract import Chunk
from rag.index import EMBED_MODEL, get_collection

load_dotenv(override=True)  # .env is this project's source of truth; beat any stale shell vars

TOP_K = 12


@dataclass
class Retrieved:
    chunk: Chunk
    score: float  # cosine similarity in [-1, 1]; higher is closer


@lru_cache(maxsize=1)
def _openai() -> OpenAI:
    return OpenAI()


def _embed_query(text: str) -> list[float]:
    resp = _openai().embeddings.create(model=EMBED_MODEL, input=[text])
    return resp.data[0].embedding


def retrieve(
    query: str,
    top_k: int = TOP_K,
    collection: chromadb.Collection | None = None,
) -> list[Retrieved]:
    # eval.py passes a shared collection to avoid reopening the client per query.
    if collection is None:
        try:
            collection = get_collection()
        except Exception:
            raise SystemExit("No index found. Run:  python -m rag.index")
    coll = collection
    res = coll.query(
        query_embeddings=[_embed_query(query)],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    # chroma returns one list-per-query; we only sent one query, so take index 0.
    ids = res["ids"][0]
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0]

    out: list[Retrieved] = []
    for cid, doc, md, dist in zip(ids, docs, metas, dists):
        chunk = Chunk(
            chunk_id=cid,
            text=doc,
            page_number=md["page_number"],
            page_end=md["page_end"],
            section=md.get("section"),
            parent_section=md.get("parent_section"),
        )
        out.append(Retrieved(chunk=chunk, score=1.0 - dist))  # cosine distance -> similarity
    return out


def format_retrieved(results: list[Retrieved], preview: int = 400) -> str:
    """Human-readable rendering of retrieved chunks for --show-chunks and eval."""
    lines = []
    for rank, r in enumerate(results, 1):
        c = r.chunk
        pages = f"p.{c.page_number}" if c.page_number == c.page_end else f"p.{c.page_number}–{c.page_end}"
        section = f"  §{c.section}" if c.section else ""
        lines.append(f"\n[{rank}] {c.chunk_id}  {pages}  (score {r.score:.3f}){section}")
        text = c.text if preview <= 0 else c.text[:preview] + ("…" if len(c.text) > preview else "")
        lines.append(text.strip())
    return "\n".join(lines)
