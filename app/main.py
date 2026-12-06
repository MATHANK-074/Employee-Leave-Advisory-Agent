"""FastAPI application for the Employee Leave Advisory Agent."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from app.agent import LeaveAdvisoryAgent
from app.audit import get_audit_store
from app.schemas import (
    AgentAPIResponse,
    BalanceAPIResponse,
    ChatRequest,
    LeaveCancelRequest,
    LeaveCheckRequest,
    LeaveConfirmRequest,
    LeaveReviewRequest,
    PolicySearchAPIResponse,
    RequestsAPIResponse,
)
from app.tools import (
    approve_leave_request,
    cancel_leave_request,
    check_leave_eligibility,
    get_all_requests,
    get_employee_requests,
    get_leave_balance,
    list_employees,
    reject_leave_request,
    save_leave_request,
    search_leave_policy,
)
from app.utils.memory import get_memory_store

app = FastAPI(
    title="Employee Leave Advisory Agent API",
    version="1.0.0",
    description="AI-powered Employee Leave Advisory Agent with RAG, deterministic tool calling, memory, and safety guardrails.",
)

_agent = LeaveAdvisoryAgent()
_frontend_dir = Path(__file__).resolve().parent.parent / "frontend"

if _frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=_frontend_dir), name="static")


@app.get("/", include_in_schema=False)
def frontend() -> FileResponse:
    """Serve the employee self-service dashboard from the same FastAPI app."""
    return FileResponse(_frontend_dir / "index.html")


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "provider_mode": _agent.provider.mode_name}


@app.post("/api/chat", response_model=AgentAPIResponse)
def chat_endpoint(payload: ChatRequest) -> AgentAPIResponse:
    if payload.employee_id:
        mem = get_memory_store().get_or_create(payload.session_id)
        if not mem.employee_id:
            mem.update_employee(payload.employee_id)
    t0 = time.perf_counter()
    result = _agent.handle_message(message=payload.message, session_id=payload.session_id)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    audit = get_audit_store()
    audit.log_telemetry(
        endpoint="/api/chat",
        latency_ms=latency_ms,
        intent=result["intent"],
        rag_backend=_agent.rag.backend,
        tools_used=result["actions_taken"],
    )
    emp_id = result.get("memory", {}).get("employee_id") or "anonymous"
    audit.log_audit(
        actor_id=emp_id,
        actor_role="Employee",
        action=f"agent_chat:{result['intent']}",
        target_id=result.get("tool_results", {}).get("save_leave_request", {}).get("request_id"),
        status=result.get("request_status") or "completed",
        details={"session_id": result["session_id"], "tools": result["actions_taken"], "latency_ms": latency_ms},
    )

    return AgentAPIResponse(
        session_id=result["session_id"],
        message=result["message"],
        intent=result["intent"],
        tool_results=result["tool_results"],
        policy_references=result["policy_references"],
        eligibility=result["eligibility"],
        requires_confirmation=result["requires_confirmation"],
        request_status=result["request_status"],
        actions_taken=result["actions_taken"],
        execution_trace=result.get("execution_trace", []),
        provider_mode=result["provider_mode"],
        latency_ms=latency_ms,
    )


@app.post("/api/leave/check", response_model=AgentAPIResponse)
def check_leave_endpoint(payload: LeaveCheckRequest) -> AgentAPIResponse:
    elig = check_leave_eligibility(
        employee_id=payload.employee_id,
        leave_type=payload.leave_type,
        start_date=payload.start_date,
        end_date=payload.end_date,
        rag=_agent.rag,
    )
    policy = search_leave_policy(
        f"{payload.leave_type} leave policy rules",
        context=payload.leave_type,
        rag=_agent.rag,
    )

    if payload.session_id and elig["ok"]:
        mem = get_memory_store().get_or_create(payload.session_id)
        mem.update_employee(
            payload.employee_id,
            employee_name=elig.get("employee_name"),
            location=elig.get("location"),
        )
        mem.update_leave_type(elig.get("leave_type") or payload.leave_type)
        mem.update_dates(payload.start_date, payload.end_date)
        mem.last_calculation = elig.get("calculation")
        mem.last_eligibility = elig
        mem.confirmation_status = "pending" if elig.get("eligible") else "none"

    if not elig["ok"]:
        return AgentAPIResponse(
            session_id=payload.session_id,
            message=elig["error"],
            intent="invalid_request",
            tool_results={"check_leave_eligibility": elig, "search_leave_policy": policy},
            policy_references=policy.get("results", []),
            eligibility=elig,
            requires_confirmation=False,
            request_status="Rejected",
            actions_taken=["search_leave_policy", "check_leave_eligibility"],
        )

    is_eligible = bool(elig.get("eligible"))
    return AgentAPIResponse(
        session_id=payload.session_id,
        message=elig.get("reason", ""),
        intent="leave_application" if is_eligible else elig.get("reason_code", "invalid_request"),
        tool_results={"check_leave_eligibility": elig, "search_leave_policy": policy},
        policy_references=policy.get("results", []),
        eligibility=elig,
        requires_confirmation=is_eligible,
        request_status="Awaiting Confirmation" if is_eligible else "Ineligible",
        actions_taken=["search_leave_policy", "check_leave_eligibility"],
    )


@app.post("/api/leave/confirm", response_model=AgentAPIResponse)
def confirm_leave_endpoint(payload: LeaveConfirmRequest) -> AgentAPIResponse:
    emp_id = payload.employee_id
    leave_type = payload.leave_type
    start_date = payload.start_date
    end_date = payload.end_date
    reason = payload.reason

    if payload.session_id:
        mem = get_memory_store().get_or_create(payload.session_id)
        emp_id = emp_id or mem.employee_id
        leave_type = leave_type or mem.leave_type
        start_date = start_date or mem.start_date
        end_date = end_date or mem.end_date
        if reason == "Employee leave request" and mem.reason:
            reason = mem.reason

    if not all([emp_id, leave_type, start_date, end_date]):
        raise HTTPException(
            status_code=400,
            detail="employee_id, leave_type, start_date, and end_date are required (or must exist in session).",
        )

    save_res = save_leave_request(
        employee_id=emp_id,  # type: ignore[arg-type]
        leave_type=leave_type,  # type: ignore[arg-type]
        start_date=start_date,  # type: ignore[arg-type]
        end_date=end_date,  # type: ignore[arg-type]
        reason=reason,
        confirmation=payload.confirmation,
        rag=_agent.rag,
    )

    if not save_res["ok"]:
        return AgentAPIResponse(
            session_id=payload.session_id,
            message=save_res["error"],
            intent="confirm_submission",
            tool_results={"save_leave_request": save_res},
            requires_confirmation=(not payload.confirmation),
            request_status=save_res.get("status", "Rejected"),
            actions_taken=["save_leave_request"],
        )

    if payload.session_id:
        mem = get_memory_store().get_or_create(payload.session_id)
        mem.confirmation_status = "submitted"

    get_audit_store().log_audit(
        actor_id=str(emp_id),
        actor_role="Employee",
        action="submit_leave_request",
        target_id=save_res["request_id"],
        status=save_res["status"],
        details={"leave_type": leave_type, "start_date": start_date, "end_date": end_date},
    )

    return AgentAPIResponse(
        session_id=payload.session_id,
        message=f"Leave request {save_res['request_id']} saved with status {save_res['status']}.",
        intent="confirm_submission",
        tool_results={"save_leave_request": save_res},
        requires_confirmation=False,
        request_status=save_res["status"],
        actions_taken=["save_leave_request"],
    )


@app.get("/api/leave/balance/{employee_id}", response_model=BalanceAPIResponse)
def balance_endpoint(employee_id: str) -> BalanceAPIResponse:
    res = get_leave_balance(employee_id=employee_id)
    if not res["ok"]:
        raise HTTPException(status_code=404, detail=res["error"])
    return BalanceAPIResponse(
        employee_id=res["employee_id"],
        employee_name=res["employee_name"],
        location=res["location"],
        department=res["department"],
        balances=res["balances"],
    )


@app.get("/api/leave/requests/{employee_id}", response_model=RequestsAPIResponse)
def requests_endpoint(employee_id: str) -> RequestsAPIResponse:
    res = get_employee_requests(employee_id=employee_id)
    if not res["ok"]:
        raise HTTPException(status_code=404, detail=res["error"])
    return RequestsAPIResponse(
        employee_id=res["employee_id"],
        employee_name=res["employee_name"],
        requests=res["requests"],
    )


@app.get("/api/policy/search", response_model=PolicySearchAPIResponse)
def policy_search_endpoint(
    q: str = Query(..., min_length=1, max_length=500),
    top_k: int = Query(default=3, ge=1, le=10),
) -> PolicySearchAPIResponse:
    res = search_leave_policy(query=q, top_k=top_k, rag=_agent.rag)
    return PolicySearchAPIResponse(
        query=q,
        found=res["found"],
        needs_hr_clarification=res["needs_hr_clarification"],
        backend=res["backend"],
        results=res["results"],
        message=res.get("message"),
    )


@app.get("/api/policy/sections")
def policy_sections_endpoint() -> dict[str, Any]:
    """Return all actual policy sections indexed in PolicyRAG without duplicating policy data."""
    sections = [
        {
            "document_name": c.document_name,
            "section_name": c.section_name,
            "source_reference": c.source_reference,
            "content": c.content,
        }
        for c in _agent.rag.chunks
    ]
    return {
        "count": len(sections),
        "backend": _agent.rag.backend,
        "sections": sections,
    }


@app.get("/api/employees")
def employees_endpoint() -> dict[str, Any]:
    return {"employees": list_employees()}


@app.get("/api/leave/pending")
def pending_requests_endpoint() -> dict[str, Any]:
    pending = get_all_requests(status_filter="Pending Approval")
    return {"count": len(pending), "requests": pending}


@app.post("/api/leave/approve/{request_id}")
def approve_endpoint(request_id: str, payload: LeaveReviewRequest) -> dict[str, Any]:
    res = approve_leave_request(
        request_id=request_id,
        approver_id=payload.approver_id,
        comment=payload.comment,
    )
    if not res["ok"]:
        raise HTTPException(status_code=400, detail=res["error"])
    get_audit_store().log_audit(
        actor_id=payload.approver_id,
        actor_role="Manager",
        action="approve_leave_request",
        target_id=res["request_id"],
        status="Approved",
        details={"employee_id": res["employee_id"], "working_days": res["working_days"], "comment": payload.comment},
    )
    return res


@app.post("/api/leave/reject/{request_id}")
def reject_endpoint(request_id: str, payload: LeaveReviewRequest) -> dict[str, Any]:
    res = reject_leave_request(
        request_id=request_id,
        approver_id=payload.approver_id,
        comment=payload.comment,
    )
    if not res["ok"]:
        raise HTTPException(status_code=400, detail=res["error"])
    get_audit_store().log_audit(
        actor_id=payload.approver_id,
        actor_role="Manager",
        action="reject_leave_request",
        target_id=res["request_id"],
        status="Rejected",
        details={"employee_id": res["employee_id"], "comment": payload.comment},
    )
    return res


@app.post("/api/leave/cancel/{request_id}")
def cancel_endpoint(request_id: str, payload: LeaveCancelRequest) -> dict[str, Any]:
    res = cancel_leave_request(request_id=request_id, employee_id=payload.employee_id)
    if not res["ok"]:
        raise HTTPException(status_code=400, detail=res["error"])
    get_audit_store().log_audit(
        actor_id=payload.employee_id,
        actor_role="Employee",
        action="cancel_leave_request",
        target_id=res["request_id"],
        status="Cancelled",
        details={},
    )
    return res


@app.get("/api/audit/logs")
def audit_logs_endpoint(limit: int = Query(default=40, ge=1, le=200)) -> dict[str, Any]:
    logs = get_audit_store().get_recent_audits(limit=limit)
    return {"count": len(logs), "logs": logs}


@app.get("/api/metrics")
def metrics_endpoint() -> dict[str, Any]:
    all_reqs = get_all_requests()
    telemetry = get_audit_store().get_telemetry_summary()
    status_counts = {"Pending Approval": 0, "Approved": 0, "Rejected": 0, "Cancelled": 0}
    for r in all_reqs:
        st = r["status"]
        status_counts[st] = status_counts.get(st, 0) + 1
    return {
        "total_requests": len(all_reqs),
        "status_breakdown": status_counts,
        "rag_backend": _agent.rag.backend,
        "provider_mode": _agent.provider.mode_name,
        "telemetry": telemetry,
    }
