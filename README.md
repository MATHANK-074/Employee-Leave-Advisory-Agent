# HCL Enterprise Employee Leave Advisory Agent

An enterprise-grade AI Agent system for employee leave advisory, policy RAG, deterministic eligibility validation, manager approval workflows, and compliance observability.

## Architecture

```mermaid
flowchart LR
    UI["Enterprise Dashboard (Employee + Manager/HR + Audit UI)"] --> API["FastAPI Backend"]
    API --> Agent["LeaveAdvisoryAgent (Intent + Entity + Memory + Guardrails)"]
    Agent --> RAG["PolicyRAG (SentenceTransformers + FAISS / TF-IDF Fallback)"]
    Agent --> Tools["Deterministic Python Tools (Balance, Holidays, Working Days, Eligibility, Approval)"]
    API --> Audit["SQLite Audit & Telemetry Store"]
    Tools --> Data["CSV Stores (employees, holidays, leave_requests)"]
```

## Key Enterprise Capabilities
- **RAG Knowledge Base (`app/rag.py`)**: Section-aware policy retrieval with relevance grading and up to 2 query rewrites; triggers HR clarification for out-of-scope queries.
- **Deterministic Tool Calling (`app/tools.py`)**: Excludes weekends and location-specific holidays, enforces notice periods and tenure rules, prevents over-booking via pending reservations, and blocks duplicate/overlapping requests.
- **Manager & HR Approval Workflow**: Submissions are saved as `Pending Approval` without deducting balance; managers can atomically approve (deducting balance) or reject via the Manager Inbox.
- **Compliance & Observability (`app/audit.py`)**: SQLite-backed immutable audit trail and latency/tool-trace telemetry exposed via `/api/audit/logs` and `/api/metrics`.

## Quickstart

```powershell
# Run automated test suite (26 tests)
python -m unittest discover -s tests -v

# Start the unified FastAPI backend + Frontend UI
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/ for the dashboard or http://127.0.0.1:8000/docs for the OpenAPI specification.
