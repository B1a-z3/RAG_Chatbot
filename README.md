# RAG Product Docs Assistant

A retrieval-augmented generation (RAG) app that answers questions over a product or company documentation set (handbooks, API docs, internal wikis, etc.) using local embeddings, ChromaDB, and a local Ollama model.

## Why this project

Generic chatbots hallucinate on company-specific questions. This app grounds every answer in your actual docs, shows which chunks it retrieved, and reports retrieval quality so you can trust and debug the answers.

## Architecture

```text
PDFs / Markdown docs
        │
        ▼
   Chunking (recursive, configurable size/overlap)
        │
        ▼
   Embeddings (sentence-transformers, local — no API cost)
        │
        ▼
   ChromaDB (local vector store, persisted to disk)
        │
        ▼
   Query ──► Retrieve top-k chunks ──► Ollama (local LLM, with retrieved context) ──► Answer
        │
        ▼
   Streamlit UI (chat + source citations + latency/cost per query)
```

## Setup

```bash
# 0. Install Ollama (https://ollama.com/download), then pull the model:
ollama pull llama3.1

# Ollama runs as a background service after install — make sure it's running
# before starting the app (check with: ollama list)

pip install -r requirements.txt

# 1. Drop your docs (PDF or .md) into ./data
# 2. Build the vector index
python src/ingest.py

# 3. Run the app
streamlit run src/app.py

# 4. (Optional) Evaluate retrieval quality
python eval/evaluate.py
```

## What's inside

| File | Purpose |
|---|---|
| `src/ingest.py` | Loads docs, chunks them, embeds, stores in ChromaDB |
| `src/rag.py` | Core retrieval + generation logic, cost/latency tracking |
| `src/app.py` | Streamlit chat UI with source citations |
| `eval/qa_testset.json` | Hand-labeled Q&A pairs for retrieval evaluation |
| `eval/evaluate.py` | Measures retrieval precision/recall + answer faithfulness |
| `PROMPT_NOTES.md` | Prompt iteration log — what changed and why |

## Key design decisions

- **Chunk size 500 tokens / 50 overlap**: tested 200/500/1000 — 500 balances context completeness and retrieval precision (see `eval/evaluate.py` results).
- **Local embeddings (sentence-transformers)** instead of an embedding API: zero cost, no rate limits, and good enough quality for a docs corpus — tradeoff noted in `PROMPT_NOTES.md`.
- **Explicit "I don't know" guardrail**: the prompt instructs the model to say so when retrieved context does not answer the question, instead of hallucinating.
- **Per-query metrics**: every answer logs retrieved chunk scores, token count, and latency — surfaced in the UI so cost/performance tradeoffs are visible, not hidden.

## Results

Evaluated on 24 hand-written questions across 4 documents, running locally.

| Metric | Value |
|---|---|
| Retrieval hit rate@3 | 91.67% (22/24) |
| Answer keyword accuracy | 100% (24/24) |
| Avg answer latency | 125.23s (local, laptop hardware) |
| Avg cost per query | $0.00 (local inference) |
