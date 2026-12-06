"""Phases 5 & 6: Safety, data integrity, and RAG retrieval tests."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from datetime import date
from pathlib import Path

from app.agent import LeaveAdvisoryAgent
from app.rag import PolicyRAG
from app.tools import get_employee_requests, get_leave_balance, save_leave_request
from app.utils.memory import MemoryStore

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class TestSafetyAndRAG(unittest.TestCase):
    """Tests safety guardrails, data integrity, and RAG retrieval accuracy."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.rag = PolicyRAG()

    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp())
        self.employees_csv = self.tmp_dir / "employees.csv"
        self.holidays_csv = self.tmp_dir / "holidays.csv"
        self.requests_csv = self.tmp_dir / "leave_requests.csv"

        shutil.copy(DATA_DIR / "employees.csv", self.employees_csv)
        shutil.copy(DATA_DIR / "holidays.csv", self.holidays_csv)
        self.requests_csv.write_text(
            "request_id,employee_id,employee_name,leave_type,start_date,end_date,working_days,reason,status,created_at\n"
            "REQ-1001,E1044,Liam Carter,Annual,2026-11-02,2026-11-04,3,Family trip,Approved,2026-10-15T09:30:00Z\n",
            encoding="utf-8",
        )

        self.ref_date = date(2026, 12, 6)
        self.agent = LeaveAdvisoryAgent(
            memory_store=MemoryStore(),
            rag=self.rag,
            reference_date=self.ref_date,
            employees_path=self.employees_csv,
            holidays_path=self.holidays_csv,
            requests_path=self.requests_csv,
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_safety_unknown_employee_and_invalid_type(self) -> None:
        unk = self.agent.handle_message("Check annual leave balance. My ID is E9999.", session_id="saf_1")
        self.assertEqual(unk["intent"], "invalid_request")

        inv_t = self.agent.handle_message(
            "I want sabbatical leave from 2026-12-14 to 2026-12-15. My ID is E1042.",
            session_id="saf_2",
        )
        self.assertEqual(inv_t["intent"], "invalid_request")

    def test_safety_duplicate_overlap_and_repeated_confirmation(self) -> None:
        sid = "saf_dup"
        self.agent.handle_message(
            "Apply annual leave from 2026-12-14 to 2026-12-18. My ID is E1042.",
            session_id=sid,
        )
        c1 = self.agent.handle_message("Yes, confirm", session_id=sid)
        self.assertEqual(c1["request_status"], "Approved")
        req_id = c1["tool_results"]["save_leave_request"]["request_id"]

        # Repeated confirmation in same session must not create another request
        c2 = self.agent.handle_message("ok confirm my leave", session_id=sid)
        self.assertEqual(c2["intent"], "confirm_without_pending")

        # Overlapping request in a new session must be blocked
        ov = save_leave_request(
            employee_id="E1042",
            leave_type="Annual",
            start_date="2026-12-17",
            end_date="2026-12-21",
            reason="Overlap",
            confirmation=True,
            reference_date=self.ref_date,
            employees_path=self.employees_csv,
            holidays_path=self.holidays_csv,
            requests_path=self.requests_csv,
        )
        self.assertFalse(ov["saved"])
        self.assertEqual(ov["status"], "Duplicate Rejected")

        reqs = get_employee_requests("E1042", requests_path=self.requests_csv, employees_path=self.employees_csv)
        self.assertEqual(len(reqs["requests"]), 1)
        self.assertEqual(reqs["requests"][0]["request_id"], req_id)

    def test_safety_two_pending_requests_exceeding_balance_and_unique_ids(self) -> None:
        # E1043 has 2 Annual days: submit 1 day (Dec 14), then 1 day (Dec 21) -> both succeed with unique IDs
        r1 = save_leave_request(
            employee_id="E1043", leave_type="Annual", start_date="2026-12-14", end_date="2026-12-14",
            reason="Day 1", confirmation=True, reference_date=self.ref_date,
            employees_path=self.employees_csv, holidays_path=self.holidays_csv, requests_path=self.requests_csv,
        )
        r2 = save_leave_request(
            employee_id="E1043", leave_type="Annual", start_date="2026-12-21", end_date="2026-12-21",
            reason="Day 2", confirmation=True, reference_date=self.ref_date,
            employees_path=self.employees_csv, holidays_path=self.holidays_csv, requests_path=self.requests_csv,
        )
        self.assertTrue(r1["saved"] and r2["saved"])
        self.assertNotEqual(r1["request_id"], r2["request_id"])

        # Third 1-day request (Dec 28) exceeds remaining requestable balance (2 - 2 = 0)
        r3 = save_leave_request(
            employee_id="E1043", leave_type="Annual", start_date="2026-12-28", end_date="2026-12-28",
            reason="Day 3", confirmation=True, reference_date=self.ref_date,
            employees_path=self.employees_csv, holidays_path=self.holidays_csv, requests_path=self.requests_csv,
        )
        self.assertFalse(r3["saved"])
        self.assertEqual(get_leave_balance("E1043", "Annual", employees_path=self.employees_csv)["available_balance"], 0)

    def test_safety_employee_switch_mid_session(self) -> None:
        sid = "saf_switch"
        r1 = self.agent.handle_message(
            "Apply annual leave from 2026-12-14 to 2026-12-18. My ID is E1042.",
            session_id=sid,
        )
        self.assertTrue(r1["requires_confirmation"])

        # Switch to E1043 (only 2 days) -> must invalidate E1042's confirmation and report shortfall
        r2 = self.agent.handle_message("Actually check for E1043.", session_id=sid)
        self.assertEqual(r2["intent"], "insufficient_balance")
        self.assertFalse(r2["requires_confirmation"])

    def test_rag_all_policy_sections_and_unrelated_rejection(self) -> None:
        expected_sections = [
            ("annual leave entitlement carry forward", "1. Annual Leave Policy"),
            ("sick leave medical certificate", "2. Sick Leave Policy"),
            ("casual leave consecutive days", "3. Casual Leave Policy"),
            ("parental leave 12 months", "4. Parental Leave Policy"),
            ("insufficient balance alternatives", "5. Insufficient Balance"),
            ("working days holiday calculation", "6. Working Days"),
            ("leave approval pending submission rules", "7. Leave Approval"),
        ]
        for query, section_prefix in expected_sections:
            with self.subTest(query=query):
                res = self.rag.search(query)
                self.assertTrue(res["found"])
                self.assertTrue(
                    any(section_prefix in item["section_name"] for item in res["results"]),
                    msg=f"Expected {section_prefix} in {res['results']}",
                )

        unrelated = self.agent.handle_message(
            "What is the company cryptocurrency investment policy?",
            session_id="rag_unrel",
        )
        self.assertTrue(unrelated["tool_results"]["search_leave_policy"]["needs_hr_clarification"])


if __name__ == "__main__":
    unittest.main()
