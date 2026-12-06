"""Demonstration script for the 5 required Employee Leave Advisory Agent conversations."""

from __future__ import annotations

import shutil
import tempfile
from datetime import date
from pathlib import Path

from app.agent import LeaveAdvisoryAgent
from app.utils.memory import MemoryStore

DATA_DIR = Path(__file__).resolve().parent / "data"


def run_demos() -> None:
    tmp_dir = Path(tempfile.mkdtemp())
    try:
        emp_csv = tmp_dir / "employees.csv"
        hol_csv = tmp_dir / "holidays.csv"
        req_csv = tmp_dir / "leave_requests.csv"
        shutil.copy(DATA_DIR / "employees.csv", emp_csv)
        shutil.copy(DATA_DIR / "holidays.csv", hol_csv)
        shutil.copy(DATA_DIR / "leave_requests.csv", req_csv)

        agent = LeaveAdvisoryAgent(
            memory_store=MemoryStore(),
            reference_date=date(2026, 12, 6),
            employees_path=emp_csv,
            holidays_path=hol_csv,
            requests_path=req_csv,
        )

        demos = [
            ("DEMO 1", "demo1", "What is the annual leave policy?"),
            ("DEMO 2", "demo_flow", "Check my annual leave balance. My ID is E1042."),
            ("DEMO 3", "demo_flow", "I want annual leave from 14 December to 18 December."),
            ("DEMO 4", "demo4", "I have only 2 days available but need 5 days."),
            ("DEMO 5 (Attempt Submit)", "demo_flow", "Submit my leave request."),
            ("DEMO 5 (Explicit Confirm)", "demo_flow", "Yes, confirm"),
        ]

        for label, session_id, user_msg in demos:
            print("=" * 70)
            print(f"{label} | Session: {session_id}")
            print(f"User: {user_msg}")
            res = agent.handle_message(user_msg, session_id=session_id)
            print(f"Intent: {res['intent']} | Provider: {res['provider_mode']}")
            print(f"Tool Execution Sequence: {res['actions_taken']}")
            print(f"Requires Confirmation: {res['requires_confirmation']} | Request Status: {res['request_status']}")
            print("Agent Response:")
            print(res["message"])
            print()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    run_demos()
