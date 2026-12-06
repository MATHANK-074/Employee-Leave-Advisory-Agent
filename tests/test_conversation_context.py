"""Focused tests for conversation understanding, context management, and monthly calculations."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from datetime import date
from pathlib import Path

from app.agent import LeaveAdvisoryAgent
from app.rag import PolicyRAG
from app.utils.memory import MemoryStore

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class TestConversationContextAndMonthlyCalc(unittest.TestCase):
    """Covers all 10 required context, duration, and monthly calculation scenarios."""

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

    def test_01_new_five_day_request_while_old_confirmation_pending(self) -> None:
        sid = "ctx_1"
        r1 = self.agent.handle_message(
            "I want sick leave tomorrow. My ID is E1042.",
            session_id=sid,
        )
        self.assertTrue(r1["requires_confirmation"])
        self.assertEqual(r1["eligibility"]["requested_working_days"], 1)

        # Now request next 5 consecutive days while 1-day confirmation is pending
        r2 = self.agent.handle_message(
            "I want to take leave for the next 5 consecutive days.",
            session_id=sid,
        )
        self.assertFalse(r2["requires_confirmation"])
        self.assertEqual(r2["intent"], "missing_information")
        self.assertEqual(r2["memory"]["requested_duration"], 5)
        self.assertEqual(r2["memory"]["confirmation_status"], "none")

    def test_02_calendar_days_vs_working_days(self) -> None:
        # Dec 10 (Thu) + 4 calendar days = Dec 10..13 (2 working days)
        r_cal = self.agent.handle_message(
            "I want annual leave for 4 calendar days starting 2026-12-10. My ID is E1042.",
            session_id="ctx_2a",
        )
        self.assertEqual(r_cal["eligibility"]["calculation"]["end_date"], "2026-12-13")
        self.assertEqual(r_cal["eligibility"]["requested_working_days"], 2)

        # Dec 10 (Thu) + 4 working days = Thu 10, Fri 11, Mon 14, Tue 15 (ends Dec 15, 4 working days)
        r_wrk = self.agent.handle_message(
            "I want annual leave for 4 working days starting 2026-12-10. My ID is E1042.",
            session_id="ctx_2b",
        )
        self.assertEqual(r_wrk["eligibility"]["calculation"]["end_date"], "2026-12-15")
        self.assertEqual(r_wrk["eligibility"]["requested_working_days"], 4)

    def test_03_duration_only_followup(self) -> None:
        sid = "ctx_3"
        self.agent.memory_store.get_or_create(sid).update_employee("E1042")
        t1 = self.agent.handle_message("I want sick leave.", session_id=sid)
        self.assertEqual(t1["intent"], "missing_information")

        t2 = self.agent.handle_message("Five days", session_id=sid)
        self.assertEqual(t2["intent"], "missing_information")
        self.assertEqual(t2["memory"]["requested_duration"], 5)

    def test_04_monthly_working_day_query(self) -> None:
        sid = "ctx_4"
        self.agent.memory_store.get_or_create(sid).update_employee("E1042", "Aarav Sharma", "Bangalore")
        res = self.agent.handle_message("How many working days in this month?", session_id=sid)
        self.assertEqual(res["intent"], "leave_calculation")
        calc = res["tool_results"]["calculate_leave_days"]
        self.assertEqual(calc["start_date"], "2026-12-01")
        self.assertEqual(calc["end_date"], "2026-12-31")
        self.assertEqual(calc["total_calendar_days"], 31)
        # Dec 2026 has 23 weekdays; Bangalore has Dec 16 (Wed) & Dec 25 (Fri) = 21 working days
        self.assertEqual(calc["working_days"], 21)

    def test_05_month_name_followup(self) -> None:
        sid = "ctx_5"
        self.agent.memory_store.get_or_create(sid).update_employee("E1042", "Aarav Sharma", "Bangalore")
        res = self.agent.handle_message("December", session_id=sid)
        self.assertEqual(res["intent"], "leave_calculation")
        self.assertNotIn("search_leave_policy", res["actions_taken"])
        self.assertEqual(res["tool_results"]["calculate_leave_days"]["working_days"], 21)

    def test_06_monthly_holiday_lookup(self) -> None:
        sid = "ctx_6"
        self.agent.memory_store.get_or_create(sid).update_employee("E1042", "Aarav Sharma", "Bangalore")
        res = self.agent.handle_message("Show December holidays.", session_id=sid)
        self.assertEqual(res["intent"], "leave_calculation")
        hols = res["tool_results"]["calculate_leave_days"]["excluded_holidays"]
        hol_dates = {h["date"] for h in hols}
        self.assertEqual(hol_dates, {"2026-12-16", "2026-12-25"})

    def test_07_holiday_falling_on_weekend_not_double_counted(self) -> None:
        # 2026-12-26 (Boxing Day in London) is a Saturday!
        # Dec 2026 in London: 31 days, 8 weekend days (23 weekdays), Dec 25 (Fri) excluded, Dec 26 (Sat) NOT double-counted -> 22 working days
        sid = "ctx_7"
        self.agent.memory_store.get_or_create(sid).update_employee("E1044", "Liam Carter", "London")
        res = self.agent.handle_message("How many working days in December?", session_id=sid)
        calc = res["tool_results"]["calculate_leave_days"]
        self.assertEqual(len(calc["excluded_weekends"]), 8)
        self.assertEqual(len(calc["excluded_holidays"]), 1)
        self.assertEqual(calc["working_days"], 22)
        self.assertIn("not double-counted", res["message"])

    def test_08_old_confirmation_invalidation_and_09_recalculated_confirm(self) -> None:
        sid = "ctx_89"
        r1 = self.agent.handle_message("I want sick leave tomorrow. My ID is E1042.", session_id=sid)
        self.assertTrue(r1["requires_confirmation"])

        # Switch to 2026-12-14 to 2026-12-15 -> old confirmation invalidated, new eligibility calculated
        r2 = self.agent.handle_message("Change dates to 2026-12-14 to 2026-12-15.", session_id=sid)
        self.assertTrue(r2["requires_confirmation"])
        self.assertEqual(r2["eligibility"]["requested_working_days"], 2)

        r3 = self.agent.handle_message("Yes", session_id=sid)
        self.assertEqual(r3["request_status"], "Approved")
        self.assertEqual(r3["tool_results"]["save_leave_request"]["working_days"], 2)

    def test_10_balance_vs_working_day_intent(self) -> None:
        sid = "ctx_10"
        self.agent.memory_store.get_or_create(sid).update_employee("E1042", "Aarav Sharma", "Bangalore")
        self.agent.handle_message("I want annual leave from 2026-12-14 to 2026-12-18.", session_id=sid)

        r_wd = self.agent.handle_message("In this how many working days leave and holidays?", session_id=sid)
        self.assertEqual(r_wd["intent"], "leave_calculation")
        self.assertEqual(r_wd["tool_results"]["calculate_leave_days"]["working_days"], 4)

        r_bal = self.agent.handle_message("How many annual leave days do I have?", session_id=sid)
        self.assertEqual(r_bal["intent"], "balance_question")


if __name__ == "__main__":
    unittest.main()
