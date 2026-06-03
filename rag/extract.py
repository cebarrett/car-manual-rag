from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import pymupdf4llm
import tiktoken

PDF_PATH = Path("data/manual.pdf")
CHUNKS_PATH = Path("data/chunks.json")
CHUNK_SIZE = 800
OVERLAP = 100
ENCODING = "cl100k_base"  # matches text-embedding-3-small

# Print-production watermarks baked into every page of this PDF.
_WATERMARKS = re.compile(
    r"Black plate \(\d+,\d+\)"           # e.g. "Black plate (42,1)"
    r"|(?:北米|南米)?Model \"[^\"]*\" EDITED: \d{4}/\s*\d+/\s*\d+"  # e.g. "北米Model "A8220BE-B" EDITED: 2016/ 7/27"
)


@dataclass
class Chunk:
    chunk_id: str          # globally sequential, zero-indexed: "c0000"
    text: str
    page_number: int       # page where this chunk starts
    page_end: int          # page where this chunk ends (== page_number if it fits on one page)
    section: Optional[str]
    parent_section: Optional[str]


def _clean(text: str) -> str:
    text = _WATERMARKS.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    # pymupdf4llm is column/reading-order aware and emits Markdown: it fixes the
    # multi-column interleaving and hyphenation that plain text extraction (pdfplumber)
    # produced, and renders tables as Markdown tables instead of character soup.
    # page_chunks=True returns one dict per page with text + page_number metadata.
    page_dicts = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True, show_progress=False)
    pages = []
    for pd in page_dicts:
        text = _clean(pd["text"])
        if text:
            pages.append((pd["metadata"]["page_number"], text))
    return pages


def _chunk_pages(
    pages: list[tuple[int, str]],
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
) -> list[Chunk]:
    if overlap >= chunk_size:
        raise ValueError(f"overlap ({overlap}) must be smaller than chunk_size ({chunk_size})")

    enc = tiktoken.get_encoding(ENCODING)
    separator = enc.encode("\n")  # keep page boundaries from gluing text together

    # Flatten all pages into a single token stream, tracking source page per token.
    tokens: list[int] = []
    token_pages: list[int] = []
    for i, (page_num, text) in enumerate(pages):
        if i > 0:
            tokens.extend(separator)
            token_pages.extend([page_num] * len(separator))
        page_tokens = enc.encode(text)
        tokens.extend(page_tokens)
        token_pages.extend([page_num] * len(page_tokens))

    chunks: list[Chunk] = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        # token_pages is monotonically non-decreasing, so the slice's last entry is its max page.
        chunks.append(Chunk(
            chunk_id=f"c{len(chunks):04d}",
            text=enc.decode(tokens[start:end]),
            page_number=token_pages[start],
            page_end=token_pages[end - 1],
            section=None,
            parent_section=None,
        ))
        if end == len(tokens):
            break
        start += chunk_size - overlap

    return chunks


def save_chunks(chunks: list[Chunk], path: Path = CHUNKS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([asdict(c) for c in chunks], f, indent=2, ensure_ascii=False)


def load_chunks(path: Path = CHUNKS_PATH) -> list[Chunk]:
    with open(path, encoding="utf-8") as f:
        return [Chunk(**d) for d in json.load(f)]


def extract(force: bool = False) -> list[Chunk]:
    if not force and CHUNKS_PATH.exists():
        print(f"Loading chunks from cache ({CHUNKS_PATH})")
        return load_chunks()

    print(f"Extracting text from {PDF_PATH} ...")
    pages = _extract_pages(PDF_PATH)
    print(f"  {len(pages)} non-empty pages")

    chunks = _chunk_pages(pages)
    print(f"  {len(chunks)} chunks  ({CHUNK_SIZE}-token window, {OVERLAP}-token overlap)")

    save_chunks(chunks)
    print(f"  Cached to {CHUNKS_PATH}")
    return chunks


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="ignore cache and re-extract")
    parser.add_argument("--sample", type=int, default=3, help="chunks to print for inspection")
    args = parser.parse_args()

    chunks = extract(force=args.force)

    print(f"\nTotal: {len(chunks)} chunks")
    print(f"\n--- {args.sample} sample chunks ---")
    for c in chunks[: args.sample]:
        preview = c.text[:300] + ("…" if len(c.text) > 300 else "")
        pages = f"page {c.page_number}" if c.page_number == c.page_end else f"pages {c.page_number}–{c.page_end}"
        print(f"\n[{c.chunk_id}]  {pages}")
        print(preview)
