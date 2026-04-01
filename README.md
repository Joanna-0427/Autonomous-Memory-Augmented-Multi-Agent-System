# Capstone Project — Autonomous Memory-Augmented Agent

LangGraph-based agent with RAG (Pinecone), planning, execution, and self-evaluation.

## Project layout

| File | Description |
|------|-------------|
| `final_agent.py` | Main agent: tools (document search, Python runner, time), planner/executor/evaluator graph |
| `final_evaluation.py` | 50-task batch evaluation (interactive success prompts per task) |
| `example_report.md` | Sample written report |
| `requirements.txt` | Python dependencies |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env: set OPENAI_API_KEY and PINECONE_API_KEY
```

Pinecone index name is set in `final_agent.py` as `INDEX_NAME` (default `rag-day43-index`). Adjust if your index differs.

## Run

```bash
python final_agent.py
```

Evaluation (long-running, interactive):

```bash
python final_evaluation.py
```

## Requirements

- Python 3.10+
- Valid OpenAI and Pinecone credentials
- A Pinecone index with embeddings compatible with `text-embedding-3-small` and metadata fields `text` and `source`
