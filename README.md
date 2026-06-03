# car-manual-rag

A small retrieval-augmented chatbot I built for personal use to answer questions
about my car by reading its 626-page owner's manual. Ask it a question in the
terminal; it retrieves the relevant passages from the manual and has Claude write
a grounded answer with page citations.

It only answers from the manual — if the manual doesn't cover something, it says so
rather than guessing.

100% written by Claude but 100% reviewed by me.

## How it works

A four-stage pipeline, each stage cached to disk so you can rerun any stage alone:

```
manual.pdf → extract → chunks.json → index → chroma/ → retrieve → answer
```

- **Extraction** — [pymupdf4llm](https://pymupdf.readthedocs.io/) parses the PDF to Markdown (column- and table-aware), split into ~800-token chunks.
- **Indexing** — OpenAI `text-embedding-3-small` embeds each chunk into a local [chromadb](https://www.trychroma.com/) store.
- **Retrieval** — a question is embedded and the top 12 chunks are pulled by cosine similarity.
- **Answer** — the chunks + question go to Claude (`claude-sonnet-4-6`), which answers using only that context.

## Setup

Requires Python 3.11+, an OpenAI API key (embeddings), and an Anthropic API key (answers).

```bash
# 1. Create and activate a virtualenv
python3 -m venv env
source env/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your API keys
cp .env.example .env
#    then edit .env and fill in OPENAI_API_KEY and ANTHROPIC_API_KEY

# 4. Put the manual where the pipeline expects it
#    (the PDF is gitignored — supply your own)
cp /path/to/your/manual.pdf data/manual.pdf
```

## Usage

Run all commands from the project root with the virtualenv active.

```bash
# 1. Extract the PDF into cached chunks (data/chunks.json)
python rag/extract.py                 # add --force to re-extract, --sample N to preview chunks

# 2. Embed and index the chunks into chromadb (data/chroma/)
python -m rag.index                   # add --force to rebuild; skips if already indexed

# 3. Ask a question
python -m cli.query "how do I set the cruise control?"

#    --show-chunks  print the retrieved passages (with pages) before the answer
#    --top-k N      retrieve N chunks instead of the default 12
#    --full         with --show-chunks, print full chunk text instead of a preview
python -m cli.query "what type of engine oil should I use?" --show-chunks
```

Steps 1 and 2 are one-time setup (they cache to disk); after that you only run step 3.

### Eval

A fixed set of questions for eyeballing retrieval and answer quality after a change:

```bash
python eval.py
```

It runs each question through the full pipeline and prints the retrieved chunks
(with page numbers and scores) followed by the generated answer.

## Project layout

```
rag/
  extract.py   PDF → chunks (Chunk dataclass, caching)
  index.py     chunks → embeddings → chromadb
  retrieve.py  question → top-k chunks
  answer.py    chunks + question → cited answer (Claude)
cli/
  query.py     thin CLI over the pipeline
eval.py        fixed-question eval harness
data/          manual.pdf, chunks.json, chroma/  (all gitignored)
```

All logic lives in `rag/` so it can later be imported by other front-ends (e.g. an
MCP server) without copy-paste.
