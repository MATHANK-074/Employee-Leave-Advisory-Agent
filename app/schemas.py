"""Pydantic request and response schemas for the Employee Leave Advisory API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    session_id: str = Field(default="default", min_length=1, max_length=100)
    message: str = Field(..., min_length=1, max_length=2000)
    employee_id: str | None = Field(default=None, max_length=20)


class LeaveCheckRequest(BaseModel):
    session_id: str | None = Field(default=None, max_length=100)
    employee_id: str = Field(..., min_length=1, max_length=20)
    leave_type: str = Field(..., min_length=1, max_length=40)
    start_date: str = Field(..., min_length=8, max_length=20)
    end_date: str = Field(..., min_length=8, max_length=20)


class LeaveConfirmRequest(BaseModel):
    session_id: str | None = Field(default=None, max_length=100)
    employee_id: str | None = Field(default=None, max_length=20)
    leave_type: str | None = Field(default=None, max_length=40)
    start_date: str | None = Field(default=None, max_length=20)
    end_date: str | None = Field(default=None, max_length=20)
    reason: str = Field(default="Employee leave request", max_length=300)
    confirmation: bool = Field(...)


class LeaveReviewRequest(BaseModel):
    approver_id: str = Field(default="MGR-01", min_length=1, max_length=30)
    comment: str = Field(default="", max_length=300)


class LeaveCancelRequest(BaseModel):
    employee_id: str = Field(..., min_length=1, max_length=20)


class AgentAPIResponse(BaseModel):
    session_id: str | None = None
    message: str
    intent: str
    tool_results: dict[str, Any] = Field(default_factory=dict)
    policy_references: list[dict[str, Any]] = Field(default_factory=list)
    eligibility: dict[str, Any] | None = None
    requires_confirmation: bool = False
    request_status: str | None = None
    actions_taken: list[str] = Field(default_factory=list)
    execution_trace: list[dict[str, str]] = Field(default_factory=list)
    provider_mode: str = "local-deterministic-fallback"
    latency_ms: float = 0.0


class BalanceAPIResponse(BaseModel):
    employee_id: str
    employee_name: str
    location: str
    department: str
    balances: dict[str, int]


class RequestsAPIResponse(BaseModel):
    employee_id: str
    employee_name: str
    requests: list[dict[str, Any]]


class PolicySearchAPIResponse(BaseModel):
    query: str
    found: bool
    needs_hr_clarification: bool
    backend: str
    results: list[dict[str, Any]]
    message: str | None = None
