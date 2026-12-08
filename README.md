# SynthAI Studio — Hybrid RAG Research & Synthesis Workspace

A full-stack AI research assistant built from scratch with **Next.js**, **FastAPI**, **Qdrant**, and **Google Gemini**.

## Key AI Engineering Features
- **Multi-Source Ingestion:** Parses PDFs (`pypdf`), live web articles (`BeautifulSoup`), and raw notes using overlapping sentence-aware chunking (`800` chars, `150` overlap).
- **Hybrid Search + Reciprocal Rank Fusion (RRF):** Combines dense semantic embeddings (`gemini-embedding-001` in Qdrant) with lexical keyword search (`BM25Okapi`) for both conceptual and exact-code retrieval.
- **Grounded Chat & Evidence Inspector:** Inline `[1]`, `[2]` citations linked to exact page numbers, cosine similarity scores, and BM25 scores.
- **LLM-as-a-Judge Faithfulness Evals:** Automated second-pass Gemini evaluator (`temperature=0.0`) that verifies every response against retrieved context and renders a live trust score badge.
- **Structured Synthesis:** Generates interactive Concept Maps and Active Recall Quizzes via strict Pydantic JSON schemas.