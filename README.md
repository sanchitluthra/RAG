---
title: My Rag App
emoji: 🤖
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: "5.29.0"
app_file: app.py
pinned: false
---

# Enterprise Agentic RAG

A production RAG system where a LangGraph agent decides whether to retrieve documents from a Qdrant vector database or answer from conversation memory, passes every query through a 4-gate guardrail layer, and routes all LLM calls through a Portkey gateway with caching, fallback, and retry — deployed as a Gradio chat UI on Hugging Face Spaces.

🔗 **Live Demo:** [huggingface.co/spaces/sanchit1/my-rag-app](https://huggingface.co/spaces/sanchit1/my-rag-app)

---

## Tech Stack

| Layer | Technology |
|---|---|
| Agent | LangGraph (Planner → Retriever → Responder) |
| LLM | Groq `llama-3.3-70b` via Portkey Gateway |
| Embeddings | Google Gemini `embedding-2-preview` (3072-dim) |
| Vector DB | Qdrant Cloud (Cosine similarity) |
| Reranker | FlashRank `ms-marco-MiniLM-L-6-v2` (cross-encoder) |
| Guardrails | Custom 4-gate + `llama-prompt-guard-2-86m` |
| Gateway | Portkey (fallback, semantic cache, retry) |
| Observability | Logfire |
| API | FastAPI |
| UI | Gradio → Hugging Face Spaces |

---

## Architecture

```
User Query
    │
    ▼
🛡️ Guardrails (4 Gates)
  Gate 1 → Dialog keywords (greetings, farewells)
  Gate 2 → Off-topic keyword list
  Gate 3 → LlamaPromptGuard jailbreak detection
  Gate 4 → Cosine similarity vs domain (threshold 0.55)
    │
    ▼ (passes)
🧠 Planner Node — intent: Technical or Conversational?
    │
    ├── Technical ──► 🔍 Retriever (Qdrant top-15 → FlashRank top-5)
    │                        │
    └── Conversational        └──► ✍️ Responder (Portkey LLM + memory)
                                        │
                                        ▼
                                   Final Answer
```

---

## Project Structure

```
├── main.py                  # FastAPI entry point (/query, /health, /graph)
├── app.py                   # Gradio UI entry point (HF Spaces)
├── agents/
│   ├── graph.py             # LangGraph StateGraph + MemorySaver
│   ├── state.py             # AgentState TypedDict
│   └── nodes/
│       ├── planner.py       # Intent detection (fast-path + LLM)
│       ├── retriever.py     # Qdrant search + FlashRank reranking
│       └── responder.py     # LLM synthesis via Portkey
├── ingestion/
│   ├── processor.py         # Parse → Chunk → Embed → Index pipeline
│   ├── chunking/            # 1500-char chunks, 200-char overlap
│   └── loaders/             # PDF, HTML, TXT, DOCX, PPTX
├── service/
│   ├── config.py            # Environment variables and settings
│   └── retrieval/
│       ├── embedding.py     # Gemini embeddings with batch retry
│       ├── qdrant.py        # Vector search client
│       └── reranking.py     # FlashRank cross-encoder reranker
├── guardrails/              # 4-gate guard() system
│   ├── colang_rules.py      # Triggers, responses, domain description
│   └── rails.py             # Gate logic (dialog, keywords, jailbreak, similarity)
├── gateway/                 # Portkey client (fallback, cache, retry)
├── evaluate_rag.py          # Evaluation benchmark (real computed metrics)
└── tests/                   # Unit tests for guardrails, chunking, planner
```

---

## Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/your-username/production_RAG.git
cd production_RAG

# 2. Create virtual environment
python -m venv .venv && source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
# Fill in your API keys in .env

# 5. Ingest documents into Qdrant
python -m ingestion.processor DATA --wipe

# 6. Run the FastAPI server
uvicorn main:app --reload

# 7. Or run the Gradio UI
python app.py
```

---

## Evaluation

The evaluation benchmark (`evaluate_rag.py`) runs golden questions through the full pipeline and computes real metrics:

| Metric | What it measures |
|---|---|
| **Retrieval Hit Rate** | Fraction of ground-truth keywords found in retrieved chunks |
| **Answer Coverage** | Fraction of ground-truth keywords present in the generated answer |
| **Context Density** | Ratio of keyword-bearing chunks to total retrieved chunks |

Run it with:
```bash
python evaluate_rag.py
```

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Health message |
| `GET` | `/health` | Structured health check |
| `GET` | `/graph` | Mermaid PNG of the agent workflow |
| `POST` | `/query` | Run the RAG pipeline (`{"q": "...", "thread_id": "..."}`) |
