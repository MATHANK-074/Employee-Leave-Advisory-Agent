"""Phases 3 & 4: Multi-turn conversation scenarios and date/duration calculation tests."""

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


class TestMultiTurnAndDates(unittest.TestCase):
    """Tests multi-turn Scenarios A-G and all date/duration formats."""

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

    def test_scenario_a_fever_doctor_4_days_apply_sick_leave(self) -> None:
        sid = "scen_a"
        self.agent.memory_store.get_or_create(sid).update_employee("E1042")

        t1 = self.agent.handle_message("I have fever today.", session_id=sid)
        self.assertEqual(t1["memory"]["leave_type"], "Sick")

        t2 = self.agent.handle_message("My doctor advised me to take 4 days.", session_id=sid)
        self.assertEqual(t2["memory"]["requested_duration"], 4)

        t3 = self.agent.handle_message("Apply sick leave.", session_id=sid)
        self.assertEqual(t3["intent"], "missing_information")
        self.assertFalse(t3["requires_confirmation"])
        self.assertIn("4-day", t3["message"])

        # Provide start date -> must ask working vs calendar days (never collapse to 1 day)
        t4 = self.agent.handle_message("Start from 2026-12-07", session_id=sid)
        self.assertEqual(t4["intent"], "missing_information")
        self.assertIn("working days", t4["message"].lower())

        t5 = self.agent.handle_message("working days", session_id=sid)
        self.assertTrue(t5["requires_confirmation"])
        self.assertEqual(t5["eligibility"]["requested_working_days"], 4)
        self.assertEqual(t5["eligibility"]["calculation"]["end_date"], "2026-12-10")

    def test_scenario_b_annual_leave_two_turns(self) -> None:
        sid = "scen_b"
        self.agent.memory_store.get_or_create(sid).update_employee("E1042")

        t1 = self.agent.handle_message("I need annual leave.", session_id=sid)
        self.assertEqual(t1["intent"], "missing_information")

        t2 = self.agent.handle_message("From 14 December to 18 December.", session_id=sid)
        self.assertEqual(t2["intent"], "leave_application")
        self.assertTrue(t2["requires_confirmation"])
        self.assertEqual(t2["eligibility"]["requested_working_days"], 4)

    def test_scenario_c_casual_leave_policy_then_apply_tomorrow(self) -> None:
        sid = "scen_c"
        self.agent.memory_store.get_or_create(sid).update_employee("E1042")

        t1 = self.agent.handle_message("What is casual leave?", session_id=sid)
        self.assertEqual(t1["intent"], "policy_question")
        self.assertIn("Casual Leave", t1["policy_references"][0]["section_name"])

        t2 = self.agent.handle_message("I want to apply for it tomorrow.", session_id=sid)
        self.assertEqual(t2["intent"], "leave_application")
        self.assertTrue(t2["requires_confirmation"])
        self.assertEqual(t2["eligibility"]["leave_type"], "Casual")
        self.assertEqual(t2["eligibility"]["calculation"]["start_date"], "2026-12-07")

    def test_scenario_d_shortfall_10_days_annual_leave(self) -> None:
        sid = "scen_d"
        # E1043 has 2 Annual days
        t1 = self.agent.handle_message(
            "I need 10 days of annual leave starting 2026-12-14. My ID is E1043.",
            session_id=sid,
        )
        t2 = self.agent.handle_message("working days", session_id=sid)
        self.assertEqual(t2["intent"], "insufficient_balance")
        self.assertEqual(t2["eligibility"]["shortfall"], 8)
        self.assertFalse(t2["requires_confirmation"])

    def test_scenario_e_confirm_only_when_pending(self) -> None:
        sid = "scen_e"
        no_pend = self.agent.handle_message("Yes, confirm.", session_id=sid)
        self.assertEqual(no_pend["intent"], "confirm_without_pending")
        self.assertFalse(no_pend["requires_confirmation"])

    def test_scenario_f_change_dates_invalidates_and_recalculates(self) -> None:
        sid = "scen_f"
        r1 = self.agent.handle_message(
            "Apply annual leave from 14 December to 18 December. My ID is E1042.",
            session_id=sid,
        )
        self.assertEqual(r1["eligibility"]["requested_working_days"], 4)

        r2 = self.agent.handle_message("Change my leave dates to 2026-12-21 to 2026-12-23.", session_id=sid)
        self.assertTrue(r2["requires_confirmation"])
        self.assertEqual(r2["eligibility"]["requested_working_days"], 3)

    def test_scenario_g_max_continuous_annual_leave(self) -> None:
        res = self.agent.handle_message(
            "What is the maximum continuous annual leave?",
            session_id="scen_g",
        )
        self.assertEqual(res["intent"], "policy_question")
        self.assertIn("does not specify a maximum consecutive-day limit", res["message"])

    def test_date_formats_and_edge_cases(self) -> None:
        # DD.MM.YYYY
        r_dot = self.agent.handle_message("7.12.2026 to 11.12.2026", session_id="df_dot")
        self.assertEqual(r_dot["intent"], "leave_calculation")
        self.assertEqual(r_dot["tool_results"]["calculate_leave_days"]["working_days"], 5)

        # DD/MM/YYYY
        r_slash = self.agent.handle_message("14/12/2026 to 18/12/2026", session_id="df_slash")
        self.assertEqual(r_slash["intent"], "leave_calculation")
        self.assertEqual(r_slash["tool_results"]["calculate_leave_days"]["total_calendar_days"], 5)

        # DD-MM-YYYY
        r_dash = self.agent.handle_message("14-12-2026 to 15-12-2026", session_id="df_dash")
        self.assertEqual(r_dash["intent"], "leave_calculation")
        self.assertEqual(r_dash["tool_results"]["calculate_leave_days"]["working_days"], 2)

        # Weekend-only
        r_wknd = self.agent.handle_message(
            "I want annual leave from 2026-12-12 to 2026-12-13. My ID is E1042.",
            session_id="df_wknd",
        )
        self.assertEqual(r_wknd["intent"], "invalid_request")
        self.assertIn("0 working days", r_wknd["message"])

        # Past dates
        r_past = self.agent.handle_message(
            "I want annual leave from 2026-11-10 to 2026-11-12. My ID is E1042.",
            session_id="df_past",
        )
        self.assertEqual(r_past["intent"], "invalid_request")
        self.assertIn("past", r_past["message"].lower())

        # Invalid range (end before start)
        r_rev = self.agent.handle_message("18.12.2026 to 14.12.2026", session_id="df_rev")
        self.assertEqual(r_rev["intent"], "invalid_request")

    def test_four_working_days_vs_four_calendar_days_across_weekend_and_holiday(self) -> None:
        # Starting Thu 2026-12-10 for E1042 (Bangalore):
        # 4 calendar days = Dec 10 (Thu), 11 (Fri), 12 (Sat), 13 (Sun) -> ends Dec 13, 2 working days
        cal_res = self.agent.handle_message(
            "I want annual leave for 4 calendar days starting 2026-12-10. My ID is E1042.",
            session_id="dur_cal",
        )
        self.assertTrue(cal_res["requires_confirmation"])
        self.assertEqual(cal_res["eligibility"]["calculation"]["end_date"], "2026-12-13")
        self.assertEqual(cal_res["eligibility"]["requested_working_days"], 2)

        # 4 working days starting Mon 2026-12-14 for E1042 (Dec 16 is Bangalore holiday):
        # Mon 14 (1), Tue 15 (2), Wed 16 (holiday), Thu 17 (3), Fri 18 (4) -> ends Dec 18, 4 working days
        wrk_res = self.agent.handle_message(
            "I want annual leave for 4 working days starting 2026-12-14. My ID is E1042.",
            session_id="dur_wrk",
        )
        self.assertTrue(wrk_res["requires_confirmation"])
        self.assertEqual(wrk_res["eligibility"]["calculation"]["end_date"], "2026-12-18")
        self.assertEqual(wrk_res["eligibility"]["requested_working_days"], 4)


if __name__ == "__main__":
    unittest.main()
