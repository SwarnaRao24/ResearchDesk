# Research Desk

> A multi-agent AI research system for financial and business intelligence — powered by LangGraph, Tavily search, and Pydantic-validated agent contracts.

![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat-square)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2+-purple?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-green?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)

---

## What it does

Research Desk is a four-agent pipeline that answers financial and business questions by combining live web research (via Tavily) with uploaded document analysis (PDFs, CSVs, Excel files). Every agent handoff is validated by a Pydantic schema. A Critic agent fact-checks the final report against the original research findings before delivery, with an automatic revision loop if issues are found.

---

## Agent pipeline

```
Researcher → Analyst → Writer → Critic
                                   │
                        ┌──────────┘
                        │  revise (max 2×)
                        └──────────→ Writer
                                   │
                              approve → Final Report
```

| Agent | Model | Responsibility |
|---|---|---|
| Researcher | Kimi K2.6 (OpenRouter) | Determines query type, runs Tavily search, parses uploaded files |
| Analyst | Kimi K2.6 (OpenRouter) | Extracts financial metrics, trends, risks, and opportunities |
| Writer | Gemini 2.0 Flash | Produces a polished markdown report with citations |
| Critic | Gemini 2.0 Flash | Fact-checks every claim against ground-truth research findings |

> **Design note:** Writer and Critic deliberately use different invocations of Gemini — the Critic receives the Researcher and Analyst outputs as ground truth, not the Writer's draft as context. This eliminates self-evaluation bias.

---

## Key design decisions

**Pydantic-validated agent contracts**
Every node in the LangGraph pipeline consumes and produces a typed Pydantic model:
- `ResearchFindings` — sources, raw findings, confidence score, query type
- `AnalystInsight` — key metrics, trends, risks, opportunities, data gaps
- `DraftReport` — title, executive summary, body, citations, word count
- `CriticReview` — verdict (approve/revise), hallucination flags, quality issues, revision instructions

**Conditional revision loop**
After the Critic runs, a routing function checks the verdict and revision count. If `verdict == revise` and `revision_count < max_revision_attempts`, the graph routes back to the Writer with specific revision instructions. A hard cap prevents infinite loops.

**Hybrid query routing**
The Researcher classifies each query as `web_research`, `file_analysis`, or `hybrid` before fetching any data. This avoids unnecessary Tavily API calls for file-only questions and ensures both sources are combined when relevant.

---

## Project structure

```
research-desk/
├── agents/
│   ├── researcher.py       # Tavily search + file routing
│   ├── analyst.py          # Structured financial extraction
│   ├── writer.py           # Markdown report generation
│   └── critic.py           # Fact-checking + revision verdict
├── schemas/
│   └── models.py           # All Pydantic I/O contracts + AgentState
├── tools/
│   ├── tavily_search.py    # Tavily client wrapper
│   └── file_parser.py      # PDF, CSV, Excel, TXT parser
├── graph/
│   └── pipeline.py         # LangGraph graph definition + runner
├── api/
│   └── main.py             # FastAPI endpoints + file upload
├── config/
│   └── settings.py         # Pydantic settings from .env
├── uploads/                # Temp storage for uploaded files
├── requirements.txt
└── README.md
```

---

## Tech stack

| Layer | Choice |
|---|---|
| Orchestration | LangGraph |
| Schemas / validation | Pydantic v2 |
| LLM — Researcher + Analyst | Kimi K2.6 via OpenRouter (free tier) |
| LLM — Writer + Critic | Gemini 2.0 Flash |
| Live search | Tavily API |
| File parsing | pdfplumber, pandas, openpyxl |
| API | FastAPI + uvicorn |
| Deployment | Render |

---

## Supported file types

- PDF (text extraction + table extraction via pdfplumber)
- CSV (preview + numeric summary)
- Excel (.xlsx / .xls, multi-sheet support)
- Plain text (.txt)

---

## Getting started

**1. Clone and create environment**
```bash
git clone https://github.com/your-username/research-desk.git
cd research-desk
conda create -n research-desk python=3.11 -y
conda activate research-desk
pip install -r requirements.txt
```

**2. Set up environment variables**
```bash
cp .env.example .env
# Add your keys:
# GEMINI_API_KEY=
# OPENROUTER_API_KEY=
# TAVILY_API_KEY=
```

**3. Run the API**
```bash
uvicorn api.main:app --reload
```

**4. Try it**
```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the key risks facing the S&P 500 in 2026?"}'
```

---

## API endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/research` | Run pipeline with a text query |
| `POST` | `/research/upload` | Run pipeline with a file + optional query |
| `GET` | `/health` | Health check |

---

## License

MIT — see [LICENSE](LICENSE)

---

**Developer:** Swarna Rao  

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/swarnamukhirchintalapudi)

**Focus:** Applied AI/Agentic Engineering | LangGraph | LLMOps | Multi-Agent | LLMs

---