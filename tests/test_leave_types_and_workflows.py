"""Phase 2: Automated leave application tests across all supported leave types."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from datetime import date
from pathlib import Path

from app.agent import LeaveAdvisoryAgent
from app.rag import PolicyRAG
from app.tools import get_leave_balance
from app.utils.memory import MemoryStore

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class TestAllSupportedLeaveTypes(unittest.TestCase):
    """Tests all 5 supported leave types (Annual, Sick, Casual, Parental, Unpaid)."""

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

    def test_01_all_types_complete_dates_and_confirm(self) -> None:
        cases = [
            # (leave_type, employee_id, start, end, expected_working_days)
            ("Annual", "E1042", "2026-12-14", "2026-12-18", 4),   # Dec 16 Bangalore holiday excluded
            ("Sick", "E1042", "2026-12-07", "2026-12-08", 2),
            ("Casual", "E1042", "2026-12-10", "2026-12-11", 2),
            ("Parental", "E1045", "2026-12-22", "2026-12-24", 3), # E1045 has 12 parental, 18mo tenure, >=15d notice
            ("Unpaid", "E1042", "2026-12-21", "2026-12-22", 2),
        ]
        for idx, (ltype, emp_id, start_d, end_d, exp_days) in enumerate(cases):
            sid = f"lt_complete_{idx}"
            with self.subTest(leave_type=ltype):
                res = self.agent.handle_message(
                    f"I want {ltype.lower()} leave from {start_d} to {end_d}. My employee ID is {emp_id}.",
                    session_id=sid,
                )
                self.assertTrue(res["requires_confirmation"], msg=res["message"])
                self.assertEqual(res["eligibility"]["requested_working_days"], exp_days)

                conf = self.agent.handle_message("Yes, confirm", session_id=sid)
                self.assertEqual(conf["request_status"], "Approved")
                self.assertTrue(conf["tool_results"]["save_leave_request"]["saved"])
                if ltype == "Unpaid":
                    self.assertFalse(conf["tool_results"]["save_leave_request"]["balance_deducted"])
                else:
                    self.assertTrue(conf["tool_results"]["save_leave_request"]["balance_deducted"])

    def test_02_all_types_without_dates_asks_for_dates(self) -> None:
        for ltype in ("Annual", "Sick", "Casual", "Parental", "Unpaid"):
            with self.subTest(leave_type=ltype):
                res = self.agent.handle_message(
                    f"I want to apply for {ltype.lower()} leave. My ID is E1042.",
                    session_id=f"lt_nodate_{ltype}",
                )
                self.assertEqual(res["intent"], "missing_information")
                self.assertFalse(res["requires_confirmation"])
                self.assertNotIn("search_leave_policy", res["actions_taken"])

    def test_03_all_types_with_duration_and_start_date(self) -> None:
        # 3 working days starting Dec 14 for E1042 (Dec 16 is Bangalore holiday -> ends Dec 17)
        res = self.agent.handle_message(
            "I want annual leave for 3 working days starting 2026-12-14. My ID is E1042.",
            session_id="lt_dur_annual",
        )
        self.assertTrue(res["requires_confirmation"])
        self.assertEqual(res["eligibility"]["calculation"]["end_date"], "2026-12-17")
        self.assertEqual(res["eligibility"]["requested_working_days"], 3)

    def test_04_all_types_policy_questions(self) -> None:
        queries = [
            ("What is the annual leave policy?", "1. Annual Leave Policy"),
            ("Explain the sick leave policy", "2. Sick Leave Policy"),
            ("What is the casual leave policy?", "3. Casual Leave Policy"),
            ("What is the parental leave policy?", "4. Parental Leave Policy"),
            ("What are the alternatives for insufficient balance and unpaid leave?", "5. Insufficient Balance"),
        ]
        for idx, (q, expected_section) in enumerate(queries):
            with self.subTest(query=q):
                res = self.agent.handle_message(q, session_id=f"lt_pol_{idx}")
                self.assertIn(res["intent"], {"policy_question", "insufficient_balance"})
                self.assertGreater(len(res["policy_references"]), 0)
                self.assertIn(expected_section, res["policy_references"][0]["section_name"])

    def test_05_all_types_balance_checks(self) -> None:
        expected = [("Annual", 15), ("Sick", 8), ("Casual", 6), ("Parental", 0), ("Unpaid", 0)]
        for ltype, exp_bal in expected:
            with self.subTest(leave_type=ltype):
                res = self.agent.handle_message(
                    f"How much {ltype.lower()} leave balance do I have? My ID is E1042.",
                    session_id=f"lt_bal_{ltype}",
                )
                self.assertEqual(res["intent"], "balance_question")
                self.assertEqual(res["tool_results"]["get_leave_balance"]["available_balance"], exp_bal)

    def test_06_insufficient_balance_across_paid_types(self) -> None:
        # E1046 has Annual=1, Sick=2, Casual=0, Parental=0 (tenure 4mo)
        cases = [
            ("Annual", "E1046", "2026-12-14", "2026-12-15", 1), # 2 working days vs 1 bal -> shortfall 1
            ("Sick", "E1046", "2026-12-07", "2026-12-09", 1),   # 3 working days vs 2 bal -> shortfall 1
            ("Casual", "E1046", "2026-12-07", "2026-12-08", 2), # 2 working days vs 0 bal -> shortfall 2
        ]
        for ltype, emp_id, sd, ed, shortfall in cases:
            with self.subTest(leave_type=ltype):
                res = self.agent.handle_message(
                    f"I want {ltype.lower()} leave from {sd} to {ed}. My ID is {emp_id}.",
                    session_id=f"lt_insuff_{ltype}",
                )
                self.assertEqual(res["intent"], "insufficient_balance")
                self.assertEqual(res["eligibility"]["shortfall"], shortfall)
                self.assertGreater(len(res["eligibility"]["alternatives"]), 0)

    def test_07_weekend_and_holiday_exclusion_and_changes(self) -> None:
        # Across weekend: Fri 2026-12-11 to Mon 2026-12-14 (Sat 12, Sun 13 excluded -> 2 working days)
        sid = "lt_change_flow"
        r1 = self.agent.handle_message(
            "I want annual leave from 2026-12-11 to 2026-12-14. My ID is E1042.",
            session_id=sid,
        )
        self.assertTrue(r1["requires_confirmation"])
        self.assertEqual(r1["eligibility"]["requested_working_days"], 2)
        self.assertEqual(len(r1["eligibility"]["calculation"]["excluded_weekends"]), 2)

        # Change dates to include Dec 16 Bangalore holiday (Dec 14-18 -> 4 working days)
        r2 = self.agent.handle_message("Change dates to 2026-12-14 to 2026-12-18.", session_id=sid)
        self.assertTrue(r2["requires_confirmation"])
        self.assertEqual(r2["eligibility"]["requested_working_days"], 4)
        self.assertEqual(len(r2["eligibility"]["calculation"]["excluded_holidays"]), 1)

        # Change leave type to Casual (4 working days > 3 max consecutive -> rejected)
        r3 = self.agent.handle_message("Switch to casual leave.", session_id=sid)
        self.assertEqual(r3["intent"], "invalid_request")
        self.assertFalse(r3["requires_confirmation"])

    def test_08_cancel_pending_confirmation(self) -> None:
        sid = "lt_cancel"
        r1 = self.agent.handle_message(
            "I want annual leave from 2026-12-14 to 2026-12-15. My ID is E1042.",
            session_id=sid,
        )
        self.assertTrue(r1["requires_confirmation"])

        r2 = self.agent.handle_message("Cancel", session_id=sid)
        self.assertEqual(r2["intent"], "cancel_submission")
        self.assertEqual(r2["request_status"], "Cancelled")
        self.assertFalse(r2["requires_confirmation"])
        # Confirming after cancel must not save
        r3 = self.agent.handle_message("Yes, confirm", session_id=sid)
        self.assertEqual(r3["intent"], "confirm_without_pending")


if __name__ == "__main__":
    unittest.main()
