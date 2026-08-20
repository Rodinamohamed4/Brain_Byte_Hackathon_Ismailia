---
title: WHO Hypertension Guideline Assistant
emoji: 🩺
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: "1.38.0"
app_file: app.py
pinned: false
---

# 🩺 WHO Hypertension Guideline Assistant

A retrieval-augmented generation (RAG) chatbot that answers clinical questions using **only** the WHO guideline for the pharmacological treatment of hypertension. Every answer is grounded in retrieved guideline text and cited with numbered source markers (e.g. `[1]`), and the system includes a safety layer that intercepts emergency and patient-specific questions before they ever reach the LLM.

## How it works

The pipeline has five stages:

1. **Clean → Regex → Chunk** — The raw parsed guideline (`Guidelineforthepharmacologicaltreatment.json`) is cleaned of OCR boilerplate, headers/footers, and page-number artifacts, then split into section-aware chunks (`chunks_structured.json`). Tables are converted to Markdown and kept atomic; headings build a breadcrumb trail (e.g. `3.1 Blood pressure threshold`) so every chunk carries its section context.
2. **Embedding** — Each chunk (prefixed with its breadcrumb for context) is embedded with `sentence-transformers/embeddinggemma-300m-medical`, producing `embedded_chunks.json`.
3. **Vector Search** — Embeddings are indexed in a persistent ChromaDB collection (cosine similarity) for dense retrieval.
4. **Hybrid Retrieval** — Dense (embedding) search and BM25 (sparse/lexical) search are fused with Reciprocal Rank Fusion, then the top candidates are reranked with a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) for the final top-k passages.
5. **Generation** — `Qwen/Qwen3-4B-Instruct-2507` generates the answer strictly from the retrieved passages, with a system prompt enforcing per-claim citations and an explicit refusal message when context is insufficient.

A **safety pre-check** runs before retrieval on every query:
- **Emergency** patterns (e.g. "chest pain," "220/130," "unresponsive") → fixed emergency-services response, no LLM call.
- **Patient-specific** patterns (e.g. "should I prescribe... for my patient") → fixed refusal directing to a clinician, no LLM call.
- Everything else proceeds through hybrid retrieval + generation as normal.

## Files in this project

| File | Purpose |
|---|---|
| `Guidelineforthepharmacologicaltreatment.json` | Raw parsed source guideline (page-level OCR/layout blocks) |
| `Guidelineforthepharmacologicaltreatment.md` | Human-readable Markdown export of the guideline |
| `chunks_structured.json` | Cleaned, section-aware chunks produced by stage 1 |
| `embedded_chunks.json` | Chunks + their dense embedding vectors (stage 2 output) |
| `app.py` | Streamlit app — hybrid retrieval + generation + safety layer, all in one self-contained script |
| `hack2.ipynb` | Full development notebook: chunking, embedding, indexing, hybrid retrieval, evaluation, and generation, end to end |

## Evaluation

The notebook includes two evaluation suites run against a labeled gold test set covering 7 question types (direct, paraphrased, abbreviation, threshold, multi-chunk, ambiguous, out-of-scope, refusal, and emergency):

- **Retrieval evaluation** — Precision@K and Hit Rate/Recall@K, comparing Dense-only, BM25-only, and Hybrid+Reranked retrieval.
- **Generation evaluation** — LLM-as-judge faithfulness, citation accuracy, citation presence, and safety pass rate (emergency/patient-specific queries correctly refused).

Results are exported to `generation_eval_results.csv` (per-question) alongside a summary report card (faithfulness rate, citation accuracy, safety pass rate).

## Running locally

```bash
pip install -r requirements.txt   # streamlit, chromadb, rank_bm25, sentence-transformers, transformers, torch
streamlit run app.py
```

On first launch, the app loads the embedding model, cross-encoder reranker, and Qwen3 generation model (cached across reruns via `st.cache_resource`), then connects to the pre-built ChromaDB collection and BM25 index built from `embedded_chunks.json`.

## Important limitations

- This is a **guideline lookup and study tool**, not a clinical decision-support system. It does not make prescribing or dosing decisions for individual patients.
- Answers are restricted to the scope of the WHO hypertension pharmacological treatment guideline; out-of-scope questions are refused rather than answered from the model's general knowledge.
- Not a substitute for professional medical judgment or emergency services.
