from __future__ import annotations

from pathlib import Path

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

from rag.extract import Chunk, load_chunks

load_dotenv(override=True)  # .env is this project's source of truth; beat any stale shell vars

CHROMA_PATH = Path("data/chroma")
COLLECTION_NAME = "manual"
EMBED_MODEL = "text-embedding-3-small"
EMBED_BATCH = 100  # well under OpenAI's 2048-input / 300k-token-per-request limits


def _embed_texts(client: OpenAI, texts: list[str]) -> list[list[float]]:
    """Embed texts via OpenAI, batching to keep each request small."""
    vectors: list[list[float]] = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = texts[i : i + EMBED_BATCH]
        resp = client.embeddings.create(model=EMBED_MODEL, input=batch)
        vectors.extend(d.embedding for d in resp.data)
        print(f"  embedded {min(i + EMBED_BATCH, len(texts))}/{len(texts)}")
    return vectors


def _metadata(chunk: Chunk) -> dict:
    # chromadb metadata values must be str/int/float/bool — never None — so we
    # only include section fields when populated (they're None until v2's
    # section-aware chunking).
    md: dict = {"page_number": chunk.page_number, "page_end": chunk.page_end}
    if chunk.section is not None:
        md["section"] = chunk.section
    if chunk.parent_section is not None:
        md["parent_section"] = chunk.parent_section
    return md


def get_collection() -> chromadb.Collection:
    """Open the persisted collection for querying (used by retrieve.py)."""
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    return client.get_collection(COLLECTION_NAME)


def index(force: bool = False) -> chromadb.Collection:
    chunks = load_chunks()
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))

    # Rerunnable: skip if already fully indexed, otherwise rebuild from scratch.
    try:
        existing = client.get_collection(COLLECTION_NAME)
        if not force and existing.count() == len(chunks):
            print(f"Already indexed ({existing.count()} chunks) at {CHROMA_PATH}")
            print("Use force=True (or --force) to rebuild.")
            return existing
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass  # collection doesn't exist yet — first run

    # Cosine is the conventional metric for OpenAI embeddings and makes scores
    # interpretable; the vectors are unit-normalized so ranking matches L2 anyway.
    coll = client.create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

    print(f"Embedding {len(chunks)} chunks with {EMBED_MODEL} ...")
    embeddings = _embed_texts(OpenAI(), [c.text for c in chunks])

    print(f"Adding to collection '{COLLECTION_NAME}' at {CHROMA_PATH} ...")
    coll.add(
        ids=[c.chunk_id for c in chunks],
        documents=[c.text for c in chunks],
        embeddings=embeddings,
        metadatas=[_metadata(c) for c in chunks],
    )
    print(f"  Indexed {coll.count()} chunks (dim={len(embeddings[0])})")
    return coll


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="rebuild even if already indexed")
    args = parser.parse_args()

    index(force=args.force)
