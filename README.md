# LeaveSphere · HCL HR Advisory

**Employee Leave Advisory Agent (HCL Internship Project 16)** — an enterprise HR self-service workspace powered by a policy-grounded Agentic AI orchestrator, Retrieval-Augmented Generation (RAG), deterministic calendar/eligibility tooling, and an audit-logged FastAPI backend.

---

## Key Capabilities

- **Conversational Agentic AI Workspace (`AI Assistant`)**
  - Multi-turn intent classification (`leave_application`, `leave_calculation`, `balance_question`, `policy_question`, `insufficient_balance`, `confirm_submission`, `cancel_request`, and clarification flows).
  - Natural date & duration extraction supporting `DD.MM.YYYY`, `DD/MM/YYYY`, `DD-MM-YYYY`, `YYYY-MM-DD`, natural ranges (`7 December to 12 December`), relative dates (`today`, `tomorrow`, `next week`), month queries (`this month`, `December`, `January 2027`), and durations (`4 working days`, `next 5 consecutive days`, `one week`).
  - Session memory preserves employee context, leave type, dates, and duration across turns, and automatically invalidates stale calculations or pending confirmations when dates, duration, or leave type change.
- **Policy-Grounded RAG (`PolicyRAG`)**
  - Indexes `data/policies/leave_policy.md` using `sentence-transformers` (`all-MiniLM-L6-v2`) + `faiss-cpu` (`IndexFlatIP`), with an automatic `tfidf-fallback` backend when running offline without embeddings.
  - Relevance grading and source citations (`document_name`, `section_name`, `source_reference`, and score) prevent fabricated policy rules.
- **Deterministic Calendar & Eligibility Engine**
  - Excludes weekends (Saturday/Sunday) and location-specific public holidays (`data/holidays.csv`) without double-counting holidays that fall on weekends.
  - Validates employee identity, supported leave types (`Annual`, `Sick`, `Casual`, `Parental`, `Unpaid`), advance-notice rules, consecutive-day limits, duplicate/overlapping requests, and available balances (`data/employees.csv`).
  - Provides policy-supported alternatives when balance is insufficient (Unpaid Leave / LWP, split requests, Casual Leave eligibility, or rescheduling).
- **Explicit Confirmation & Agentic Approval**
  - Never saves or approves a leave request without explicit employee confirmation (`confirmation=True`).
  - Once confirmed by the employee, eligible requests are immediately recorded as **`Approved`** in `data/leave_requests.csv` and balances are updated atomically. Cancelling an `Approved` request refunds the deducted days.
- **Enterprise SaaS Frontend**
  - **AI Assistant** with structured confirmation cards, clickable policy source chips, and an expandable **Agent Activity** drawer showing real backend `execution_trace`, `tool_results`, and retrieved policy sources.
  - **Overview** dashboard with live balances, recent requests, and monthly working-day/holiday summary.
  - **Request Leave** guided form with live working-day and eligibility preview before confirmation.
  - **My Requests** table with search, status filters, request details modal, and self-service cancellation.
  - **Policy Centre** displaying all indexed handbook sections and live semantic/keyword search.

---

## Architecture

```mermaid
flowchart LR
    UI["LeaveSphere Web UI (HTML / CSS / JS)"] --> API["FastAPI Backend (app/main.py)"]
    API --> Agent["LeaveAdvisoryAgent (app/agent.py)"]
    Agent --> Mem["SessionMemory (app/utils/memory.py)"]
    Agent --> RAG["PolicyRAG (app/rag.py)\nMiniLM-L6-v2 + FAISS / TF-IDF"]
    Agent --> Tools["Deterministic Tools (app/tools.py)\nBalances · Holidays · Eligibility · CSV Store"]
    API --> Audit["AuditStore (app/audit.py)\nSQLite Telemetry & Audit Logs"]
```

---

## Project Structure

```text
employee leave agent/
├── app/
│   ├── agent.py              # Multi-step intent, entity, memory & tool orchestrator
│   ├── audit.py              # SQLite audit & API latency/telemetry logger
│   ├── main.py               # FastAPI server, REST endpoints & static frontend hosting
│   ├── rag.py                # PolicyRAG (FAISS + SentenceTransformer / TF-IDF fallback)
│   ├── schemas.py            # Pydantic request & response models
│   ├── tools.py              # Deterministic leave calculations, eligibility & CSV persistence
│   └── utils/
│       └── memory.py         # Per-session conversational state & invalidation logic
├── data/
│   ├── employees.csv         # Employee directory & leave balances
│   ├── holidays.csv          # Location-specific public holidays
│   ├── leave_requests.csv    # Persisted leave request records
│   └── policies/
│       └── leave_policy.md   # Company Leave Policy Handbook
├── frontend/
│   ├── index.html            # LeaveSphere workspace shell & views
│   ├── styles.css            # Enterprise light-theme design system
│   └── app.js                # State management, API client & dynamic UI components
├── tests/
│   ├── test_agent.py                      # Core agent, tools, FastAPI routes & audit tests
│   ├── test_conversation_context.py       # Context overrides, monthly calc & follow-up tests
│   ├── test_leave_types_and_workflows.py  # End-to-end workflows across all leave types
│   ├── test_multiturn_and_dates.py        # Multi-turn duration extraction & date parsing
│   └── test_safety_and_rag.py             # Safety guardrails, RAG grounding & duplicate checks
├── demo.py                   # CLI demonstration script
├── Dockerfile                # Container build configuration
├── requirements.txt          # Python dependencies
└── .env.example              # Environment variable template
```

---

## Quick Start

### 1. Create Virtual Environment & Install Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run the Application (Backend + Frontend)

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open **`http://127.0.0.1:8000/`** in your browser.  
Interactive OpenAPI docs are available at **`http://127.0.0.1:8000/docs`**.

*(Optional offline mode if Hugging Face Hub is unreachable and the model is cached locally: set `$env:HF_HUB_OFFLINE="1"` before starting.)*

### 3. Run the CLI Demo (Optional)

```powershell
.\.venv\Scripts\python.exe demo.py
```

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health and active provider mode |
| `POST` | `/api/chat` | Conversational agent endpoint with `execution_trace` and `tool_results` |
| `POST` | `/api/leave/check` | Calculate working days, holiday exclusions, and eligibility |
| `POST` | `/api/leave/confirm` | Record an explicitly confirmed eligible request (`Approved`) |
| `POST` | `/api/leave/cancel/{request_id}` | Cancel an employee's leave request (refunds balance if `Approved`) |
| `GET` | `/api/leave/balance/{employee_id}` | Retrieve verified employee leave balances |
| `GET` | `/api/leave/requests/{employee_id}` | Retrieve leave request history for an employee |
| `GET` | `/api/employees` | List employees from the directory |
| `GET` | `/api/policy/sections` | Return all indexed sections from `leave_policy.md` |
| `GET` | `/api/policy/search?q=...` | Semantic/keyword search across indexed policy chunks |
| `GET` | `/api/audit/logs` | Recent audit log events |
| `GET` | `/api/metrics` | Request status breakdown and API telemetry summary |

---

## Running Automated Tests

Run the full automated test suite (58 test methods across 5 modules):

```powershell
$env:HF_HUB_OFFLINE="1"; .\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```
