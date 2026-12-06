"""Comprehensive automated tests for the Employee Leave Advisory Agent."""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from app.agent import LeaveAdvisoryAgent
from app.audit import AuditStore
from app.main import (
    app as fastapi_app,
    balance_endpoint,
    chat_endpoint,
    check_leave_endpoint,
    confirm_leave_endpoint,
    policy_search_endpoint,
    requests_endpoint,
)
from app.rag import PolicyRAG
from app.schemas import ChatRequest, LeaveCheckRequest, LeaveConfirmRequest
from app.tools import (
    approve_leave_request,
    calculate_leave_days,
    cancel_leave_request,
    check_leave_eligibility,
    get_holidays,
    get_leave_balance,
    reject_leave_request,
    save_leave_request,
    search_leave_policy,
)
from app.utils.memory import MemoryStore

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class TestEmployeeLeaveAgent(unittest.TestCase):
    """Tests covering all 20 required scenarios and FastAPI endpoints."""

    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp())
        self.employees_csv = self.tmp_dir / "employees.csv"
        self.holidays_csv = self.tmp_dir / "holidays.csv"
        self.requests_csv = self.tmp_dir / "leave_requests.csv"

        shutil.copy(DATA_DIR / "employees.csv", self.employees_csv)
        shutil.copy(DATA_DIR / "holidays.csv", self.holidays_csv)
        shutil.copy(DATA_DIR / "leave_requests.csv", self.requests_csv)

        self.memory_store = MemoryStore()
        self.rag = PolicyRAG()
        self.ref_date = date(2026, 12, 6)
        self.agent = LeaveAdvisoryAgent(
            memory_store=self.memory_store,
            rag=self.rag,
            reference_date=self.ref_date,
            employees_path=self.employees_csv,
            holidays_path=self.holidays_csv,
            requests_path=self.requests_csv,
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    # 1. Policy question routing
    def test_01_policy_question_routing(self) -> None:
        res = self.agent.handle_message("What is the annual leave policy?", session_id="s1")
        self.assertEqual(res["intent"], "policy_question")
        self.assertIn("search_leave_policy", res["actions_taken"])
        self.assertIn("18 working days", res["message"])

    # 2. RAG retrieval
    def test_02_rag_retrieval(self) -> None:
        out = search_leave_policy("carry forward unused annual leave", rag=self.rag)
        self.assertTrue(out["ok"])
        self.assertTrue(out["found"])
        self.assertGreater(len(out["results"]), 0)
        self.assertIn("Annual Leave", out["results"][0]["section_name"])

    # 3. RAG source references
    def test_03_rag_source_references(self) -> None:
        res = self.agent.handle_message("What is the sick leave policy?", session_id="s3")
        self.assertGreater(len(res["policy_references"]), 0)
        ref = res["policy_references"][0]
        self.assertEqual(ref["document_name"], "leave_policy.md")
        self.assertIn("Sick Leave Policy", ref["section_name"])
        self.assertIn(ref["source_reference"], res["message"])

    # 4. Balance tool calling
    def test_04_balance_tool_calling(self) -> None:
        res = self.agent.handle_message(
            "How many sick leave days do I have? My employee ID is E1042.",
            session_id="s4",
        )
        self.assertEqual(res["intent"], "balance_question")
        self.assertIn("get_leave_balance", res["tool_results"])
        self.assertEqual(res["tool_results"]["get_leave_balance"]["available_balance"], 8)
        self.assertIn("8", res["message"])

    # 5. Date calculation tool calling
    def test_05_date_calculation_tool_calling(self) -> None:
        res = self.agent.handle_message(
            "How many working days from Monday to Friday?",
            session_id="s5",
        )
        self.assertEqual(res["intent"], "leave_calculation")
        self.assertIn("calculate_leave_days", res["tool_results"])
        calc = res["tool_results"]["calculate_leave_days"]
        self.assertEqual(calc["total_calendar_days"], 5)
        self.assertEqual(calc["working_days"], 5)

    # 6. Holiday tool calling
    def test_06_holiday_tool_calling(self) -> None:
        hol = get_holidays("Bangalore", holidays_path=self.holidays_csv)
        self.assertTrue(hol["ok"])
        dates = {h["date"] for h in hol["holidays"]}
        self.assertIn("2026-12-16", dates)
        self.assertIn("2026-12-25", dates)

        # Verify holiday exclusion in calculate_leave_days
        calc = calculate_leave_days("2026-12-14", "2026-12-18", holidays=hol["holidays"])
        self.assertEqual(calc["total_calendar_days"], 5)
        self.assertEqual(calc["working_days"], 4)
        self.assertEqual(len(calc["excluded_holidays"]), 1)

    # 7. Eligibility tool calling
    def test_07_eligibility_tool_calling(self) -> None:
        res = self.agent.handle_message(
            "I want annual leave from 14 December to 18 December. My employee ID is E1042.",
            session_id="s7",
        )
        self.assertEqual(res["intent"], "leave_application")
        self.assertIn("search_leave_policy", res["actions_taken"])
        self.assertIn("get_leave_balance", res["actions_taken"])
        self.assertIn("get_holidays", res["actions_taken"])
        self.assertIn("calculate_leave_days", res["actions_taken"])
        self.assertIn("check_leave_eligibility", res["actions_taken"])
        self.assertTrue(res["eligibility"]["eligible"])
        self.assertEqual(res["eligibility"]["requested_working_days"], 4)

    # 8. Insufficient balance routing
    def test_08_insufficient_balance_routing(self) -> None:
        # E1043 has only 2 Annual days; 2026-12-14 to 2026-12-18 in Bangalore is 4 working days
        res = self.agent.handle_message(
            "I want annual leave from 14 December to 18 December. My employee ID is E1043.",
            session_id="s8",
        )
        self.assertEqual(res["intent"], "insufficient_balance")
        self.assertFalse(res["eligibility"]["eligible"])
        self.assertEqual(res["eligibility"]["shortfall"], 2)
        self.assertFalse(res["requires_confirmation"])

    # 9. Alternative suggestions
    def test_09_alternative_suggestions(self) -> None:
        res = self.agent.handle_message(
            "I have only 2 days available but need 5 days.",
            session_id="s9",
        )
        self.assertEqual(res["intent"], "insufficient_balance")
        self.assertIn("shortfall of **3 day(s)**", res["message"])
        self.assertIn("Unpaid Leave", res["message"])
        self.assertGreater(len(res["policy_references"]), 0)

    # 10. Missing information
    def test_10_missing_information(self) -> None:
        res = self.agent.handle_message("How many sick leave days do I have?", session_id="s10")
        self.assertEqual(res["intent"], "missing_information")
        self.assertIn("Employee ID", res["message"])

    # 11. Invalid dates
    def test_11_invalid_dates(self) -> None:
        res = self.agent.handle_message(
            "I want annual leave from 18 December to 14 December. My employee ID is E1042.",
            session_id="s11",
        )
        self.assertEqual(res["intent"], "invalid_request")
        self.assertEqual(res["request_status"], "Rejected")

        res2 = self.agent.handle_message(
            "I want annual leave on 31 February. My employee ID is E1042.",
            session_id="s11b",
        )
        self.assertEqual(res2["intent"], "invalid_request")

    # 12. Unknown employee
    def test_12_unknown_employee(self) -> None:
        res = self.agent.handle_message(
            "Check my annual leave balance. My ID is E9999.",
            session_id="s12",
        )
        self.assertEqual(res["intent"], "invalid_request")
        self.assertIn("not found", res["message"].lower())

    # 13. Confirmation required
    def test_13_confirmation_required(self) -> None:
        res = self.agent.handle_message(
            "I want annual leave from 14 December to 18 December. My employee ID is E1042.",
            session_id="s13",
        )
        self.assertTrue(res["requires_confirmation"])
        self.assertEqual(res["request_status"], "Awaiting Confirmation")
        self.assertNotIn("save_leave_request", res["tool_results"])

        # Direct tool call without confirmation=True must also reject
        direct = save_leave_request(
            employee_id="E1042",
            leave_type="Annual",
            start_date="2026-12-14",
            end_date="2026-12-18",
            reason="Holiday",
            confirmation=False,
            reference_date=self.ref_date,
            employees_path=self.employees_csv,
            holidays_path=self.holidays_csv,
            requests_path=self.requests_csv,
        )
        self.assertFalse(direct["ok"])
        self.assertFalse(direct["saved"])

    # 14. Submission after confirmation
    def test_14_submission_after_confirmation(self) -> None:
        self.agent.handle_message(
            "I want annual leave from 14 December to 18 December. My employee ID is E1042.",
            session_id="s14",
        )
        confirm_res = self.agent.handle_message("Yes, confirm", session_id="s14")
        self.assertEqual(confirm_res["intent"], "confirm_submission")
        self.assertEqual(confirm_res["request_status"], "Pending Approval")
        self.assertTrue(confirm_res["tool_results"]["save_leave_request"]["saved"])

    # 15. Duplicate submission prevention
    def test_15_duplicate_submission_prevention(self) -> None:
        self.agent.handle_message(
            "I want annual leave from 14 December to 18 December. My employee ID is E1042.",
            session_id="s15",
        )
        first = self.agent.handle_message("Confirm", session_id="s15")
        self.assertEqual(first["request_status"], "Pending Approval")

        # Try submitting overlapping/same dates again in a new session
        self.agent.handle_message(
            "I want annual leave from 14 December to 18 December. My employee ID is E1042.",
            session_id="s15b",
        )
        second = self.agent.handle_message("Confirm", session_id="s15b")
        self.assertEqual(second["intent"], "invalid_request")
        self.assertIn("Duplicate or overlapping", second["message"])

    # 16. Memory preservation
    def test_16_memory_preservation(self) -> None:
        self.agent.handle_message("Check my annual leave balance. My ID is E1042.", session_id="s16")
        res2 = self.agent.handle_message(
            "I want annual leave from 14 December to 18 December.",
            session_id="s16",
        )
        # Should remember E1042 without asking again
        self.assertEqual(res2["intent"], "leave_application")
        self.assertEqual(res2["memory"]["employee_id"], "E1042")
        self.assertTrue(res2["requires_confirmation"])

    # 17. Recalculation after date changes
    def test_17_recalculation_after_date_changes(self) -> None:
        r1 = self.agent.handle_message(
            "I want annual leave from 14 December to 18 December. My employee ID is E1042.",
            session_id="s17",
        )
        self.assertEqual(r1["eligibility"]["requested_working_days"], 4)

        r2 = self.agent.handle_message(
            "Actually change my dates to 21 December to 23 December.",
            session_id="s17",
        )
        self.assertEqual(r2["eligibility"]["requested_working_days"], 3)
        self.assertEqual(r2["memory"]["requested_dates"]["start_date"], "2026-12-21")
        self.assertEqual(r2["memory"]["requested_dates"]["end_date"], "2026-12-23")

    # 18. Unsupported policy question
    def test_18_unsupported_policy_question(self) -> None:
        res = self.agent.handle_message(
            "What is the company cryptocurrency investment policy?",
            session_id="s18",
        )
        self.assertEqual(res["intent"], "policy_question")
        self.assertTrue(res["tool_results"]["search_leave_policy"]["needs_hr_clarification"])
        self.assertIn("HR", res["message"])

    # 19. Tool execution failures
    def test_19_tool_execution_failures(self) -> None:
        bad_bal = get_leave_balance("E1042", leave_type="Sabbatical", employees_path=self.employees_csv)
        self.assertFalse(bad_bal["ok"])
        bad_calc = calculate_leave_days("not-a-date", "2026-12-18")
        self.assertFalse(bad_calc["ok"])
        bad_elig = check_leave_eligibility(
            "E1042", "Annual", "2026-12-18", "2026-12-14",
            reference_date=self.ref_date,
            employees_path=self.employees_csv,
            holidays_path=self.holidays_csv,
        )
        self.assertFalse(bad_elig["ok"])

    # 20. No balance deduction on submission
    def test_20_no_balance_deduction(self) -> None:
        before = get_leave_balance("E1042", "Annual", employees_path=self.employees_csv)["available_balance"]
        save_res = save_leave_request(
            employee_id="E1042",
            leave_type="Annual",
            start_date="2026-12-14",
            end_date="2026-12-18",
            reason="Year end break",
            confirmation=True,
            reference_date=self.ref_date,
            employees_path=self.employees_csv,
            holidays_path=self.holidays_csv,
            requests_path=self.requests_csv,
        )
        self.assertTrue(save_res["saved"])
        self.assertFalse(save_res["balance_deducted"])
        after = get_leave_balance("E1042", "Annual", employees_path=self.employees_csv)["available_balance"]
        self.assertEqual(before, after)

    # FastAPI endpoint integration checks
    def test_21_fastapi_endpoints(self) -> None:
        bal = balance_endpoint("E1042")
        self.assertEqual(bal.employee_id, "E1042")
        self.assertIn("Annual", bal.balances)

        reqs = requests_endpoint("E1044")
        self.assertEqual(reqs.employee_id, "E1044")
        self.assertGreaterEqual(len(reqs.requests), 1)

        pol = policy_search_endpoint(q="annual leave policy", top_k=2)
        self.assertTrue(pol.found)

        # Compute next future Monday -> Wednesday (at least 7 days ahead) so test stays valid over time
        today = date.today()
        days_to_mon = (7 - today.weekday()) % 7 or 7
        future_mon = today + timedelta(days=days_to_mon + 7)
        future_wed = future_mon + timedelta(days=2)

        chk = check_leave_endpoint(
            LeaveCheckRequest(
                session_id="api_s1",
                employee_id="E1042",
                leave_type="Annual",
                start_date=future_mon.isoformat(),
                end_date=future_wed.isoformat(),
            )
        )
        self.assertTrue(chk.requires_confirmation)
        self.assertEqual(chk.request_status, "Awaiting Confirmation")

        # Confirm with confirmation=False must reject
        unconfirmed = confirm_leave_endpoint(
            LeaveConfirmRequest(session_id="api_s1", confirmation=False)
        )
        self.assertEqual(unconfirmed.request_status, "Confirmation Required")

        chat_res = chat_endpoint(ChatRequest(session_id="api_chat", message="What is the annual leave policy?"))
        self.assertEqual(chat_res.intent, "policy_question")

    def test_22_fastapi_asgi_http_routes(self) -> None:
        """Verify FastAPI HTTP routing, status codes, and JSON serialization over ASGI."""

        async def _call_asgi(method: str, path: str, body: dict | None = None, query: str = "") -> tuple[int, dict]:
            raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
            headers = [(b"content-type", b"application/json")] if body is not None else []
            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": method,
                "scheme": "http",
                "path": path,
                "raw_path": path.encode("utf-8"),
                "query_string": query.encode("utf-8"),
                "headers": headers,
                "client": ("127.0.0.1", 50000),
                "server": ("testserver", 80),
            }
            sent = False
            messages: list[dict] = []

            async def receive() -> dict:
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": raw_body, "more_body": False}
                return {"type": "http.disconnect"}

            async def send(message: dict) -> None:
                messages.append(message)

            await asyncio.wait_for(fastapi_app(scope, receive, send), timeout=5.0)
            status_code = next(m["status"] for m in messages if m["type"] == "http.response.start")
            resp_bytes = b"".join(m.get("body", b"") for m in messages if m["type"] == "http.response.body")
            return status_code, json.loads(resp_bytes.decode("utf-8"))

        status, health = asyncio.run(_call_asgi("GET", "/health"))
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")

        status, bal = asyncio.run(_call_asgi("GET", "/api/leave/balance/E1042"))
        self.assertEqual(status, 200)
        self.assertEqual(bal["employee_id"], "E1042")

        status, missing_emp = asyncio.run(_call_asgi("GET", "/api/leave/balance/E9999"))
        self.assertEqual(status, 404)
        self.assertIn("not found", missing_emp["detail"].lower())

        status, chat_json = asyncio.run(
            _call_asgi("POST", "/api/chat", {"session_id": "asgi_1", "message": "What is the annual leave policy?"})
        )
        self.assertEqual(status, 200)
        self.assertEqual(chat_json["intent"], "policy_question")
        self.assertGreater(len(chat_json["policy_references"]), 0)

        status, pol_json = asyncio.run(_call_asgi("GET", "/api/policy/search", query="q=sick+leave+policy&top_k=2"))
        self.assertEqual(status, 200)
        self.assertTrue(pol_json["found"])

    def test_23_memory_invalidation_on_employee_and_type_change(self) -> None:
        r1 = self.agent.handle_message(
            "I want annual leave from 14 December to 18 December. My employee ID is E1042.",
            session_id="s23",
        )
        self.assertTrue(r1["requires_confirmation"])
        self.assertEqual(r1["memory"]["confirmation_status"], "pending")

        # Changing leave type to Casual (4 working days > 3 max consecutive) must recalculate
        r2 = self.agent.handle_message("Switch to casual leave instead.", session_id="s23")
        self.assertEqual(r2["intent"], "invalid_request")
        self.assertFalse(r2["requires_confirmation"])
        self.assertEqual(r2["memory"]["confirmation_status"], "none")

        # Changing employee ID to E1043 (2 annual days) must recalculate
        r3 = self.agent.handle_message(
            "Check annual leave from 14 December to 18 December for E1043.",
            session_id="s23",
        )
        self.assertEqual(r3["intent"], "insufficient_balance")
        self.assertEqual(r3["eligibility"]["shortfall"], 2)

    def test_24_pending_reservation_prevents_overbooking(self) -> None:
        # E1043 has 2 Annual days. Submit 2 working days (Dec 14-15, Mon-Tue)
        first = save_leave_request(
            employee_id="E1043",
            leave_type="Annual",
            start_date="2026-12-14",
            end_date="2026-12-15",
            reason="Trip 1",
            confirmation=True,
            reference_date=self.ref_date,
            employees_path=self.employees_csv,
            holidays_path=self.holidays_csv,
            requests_path=self.requests_csv,
        )
        self.assertTrue(first["saved"])

        # Now try a non-overlapping 1-day request (Dec 21): available_to_request must be 2 - 2 = 0
        second = save_leave_request(
            employee_id="E1043",
            leave_type="Annual",
            start_date="2026-12-21",
            end_date="2026-12-21",
            reason="Trip 2",
            confirmation=True,
            reference_date=self.ref_date,
            employees_path=self.employees_csv,
            holidays_path=self.holidays_csv,
            requests_path=self.requests_csv,
        )
        self.assertFalse(second["saved"])
        self.assertEqual(second["eligibility"]["reserved_days"], 2)
        self.assertEqual(second["eligibility"]["available_to_request"], 0)

    def test_25_manager_approval_rejection_and_cancel(self) -> None:
        # Submit 2-day Annual leave for E1042 (initial balance 15)
        sub = save_leave_request(
            employee_id="E1042",
            leave_type="Annual",
            start_date="2026-12-14",
            end_date="2026-12-15",
            reason="Family event",
            confirmation=True,
            reference_date=self.ref_date,
            employees_path=self.employees_csv,
            holidays_path=self.holidays_csv,
            requests_path=self.requests_csv,
        )
        self.assertTrue(sub["saved"])
        req_id = sub["request_id"]

        # Balance must NOT be deducted before approval
        bal_before = get_leave_balance("E1042", "Annual", employees_path=self.employees_csv)["available_balance"]
        self.assertEqual(bal_before, 15)

        # Approve -> balance deducted atomically (15 - 2 = 13)
        app_res = approve_leave_request(
            request_id=req_id,
            approver_id="MGR-01",
            comment="Approved",
            employees_path=self.employees_csv,
            requests_path=self.requests_csv,
        )
        self.assertTrue(app_res["ok"])
        self.assertTrue(app_res["balance_deducted"])
        bal_after = get_leave_balance("E1042", "Annual", employees_path=self.employees_csv)["available_balance"]
        self.assertEqual(bal_after, 13)

        # Submit another request and cancel it -> balance unchanged
        sub2 = save_leave_request(
            employee_id="E1042",
            leave_type="Annual",
            start_date="2026-12-21",
            end_date="2026-12-22",
            reason="Errand",
            confirmation=True,
            reference_date=self.ref_date,
            employees_path=self.employees_csv,
            holidays_path=self.holidays_csv,
            requests_path=self.requests_csv,
        )
        can_res = cancel_leave_request(sub2["request_id"], "E1042", requests_path=self.requests_csv)
        self.assertTrue(can_res["ok"])
        self.assertEqual(can_res["status"], "Cancelled")

        # Submit a third request and reject it -> balance unchanged
        sub3 = save_leave_request(
            employee_id="E1042",
            leave_type="Annual",
            start_date="2026-12-28",
            end_date="2026-12-29",
            reason="Year end",
            confirmation=True,
            reference_date=self.ref_date,
            employees_path=self.employees_csv,
            holidays_path=self.holidays_csv,
            requests_path=self.requests_csv,
        )
        rej_res = reject_leave_request(sub3["request_id"], "MGR-01", "Team freeze", requests_path=self.requests_csv)
        self.assertTrue(rej_res["ok"])
        self.assertFalse(rej_res["balance_deducted"])
        self.assertEqual(get_leave_balance("E1042", "Annual", employees_path=self.employees_csv)["available_balance"], 13)

    def test_26_audit_and_telemetry_store(self) -> None:
        audit_db = self.tmp_dir / "audit_test.db"
        store = AuditStore(db_path=audit_db)
        store.log_audit("E1042", "Employee", "submit_leave_request", target_id="REQ-1002", status="Pending Approval")
        store.log_telemetry("/api/chat", latency_ms=12.4, intent="policy_question", rag_backend="tfidf-fallback", tools_used=["search_leave_policy"])

        audits = store.get_recent_audits(limit=10)
        self.assertEqual(len(audits), 1)
        self.assertEqual(audits[0]["actor_id"], "E1042")

        summary = store.get_telemetry_summary()
        self.assertEqual(summary["total_api_calls"], 1)
        self.assertEqual(summary["total_audit_events"], 1)
        self.assertAlmostEqual(summary["avg_latency_ms"], 12.4, places=1)

    def test_27_agent_execution_trace_and_weekend_only(self) -> None:
        # Weekend-only request (Sat-Sun 2026-12-12 to 2026-12-13) -> 0 working days
        wknd = self.agent.handle_message(
            "I want annual leave from 2026-12-12 to 2026-12-13. My employee ID is E1042.",
            session_id="s27_wknd",
        )
        self.assertEqual(wknd["intent"], "invalid_request")
        self.assertIn("0 working days", wknd["message"])

        # Full eligible application -> trace includes TriageAgent, PolicyRAGAgent, EligibilityAgent, AdvisoryAgent
        app_res = self.agent.handle_message(
            "I want annual leave from 14 December to 18 December. My employee ID is E1042.",
            session_id="s27_trace",
        )
        nodes = [step["node"] for step in app_res["execution_trace"]]
        self.assertEqual(nodes, ["TriageAgent", "PolicyRAGAgent", "EligibilityAgent", "AdvisoryAgent"])

        conf_res = self.agent.handle_message("Yes, confirm", session_id="s27_trace")
        conf_nodes = [step["node"] for step in conf_res["execution_trace"]]
        self.assertEqual(conf_nodes, ["TriageAgent", "SubmissionGuardAgent"])


if __name__ == "__main__":
    unittest.main()
