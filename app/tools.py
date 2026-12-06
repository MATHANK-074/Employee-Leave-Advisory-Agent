"""Specialized deterministic Python tools for the Employee Leave Advisory Agent."""

from __future__ import annotations

import csv
import threading
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from app.rag import PolicyRAG, get_rag_instance

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
EMPLOYEES_CSV = DATA_DIR / "employees.csv"
HOLIDAYS_CSV = DATA_DIR / "holidays.csv"
LEAVE_REQUESTS_CSV = DATA_DIR / "leave_requests.csv"

SUPPORTED_LEAVE_TYPES = {
    "annual": "Annual",
    "sick": "Sick",
    "casual": "Casual",
    "parental": "Parental",
    "unpaid": "Unpaid",
    "lwp": "Unpaid",
}

_BALANCE_COLUMNS = {
    "Annual": "annual_balance",
    "Sick": "sick_balance",
    "Casual": "casual_balance",
    "Parental": "parental_balance",
}

_CSV_LOCK = threading.Lock()


def normalize_leave_type(leave_type: str | None) -> str | None:
    """Normalize a leave type string to its canonical form, or return None if unsupported."""
    if not leave_type:
        return None
    cleaned = leave_type.strip().lower()
    if cleaned.endswith(" leave"):
        cleaned = cleaned[: -len(" leave")].strip()
    return SUPPORTED_LEAVE_TYPES.get(cleaned)


def _parse_iso_date(value: str) -> date:
    return date.fromisoformat(value.strip())


def _load_employees(employees_path: Path | None = None) -> dict[str, dict[str, Any]]:
    path = employees_path or EMPLOYEES_CSV
    if not path.exists():
        return {}
    records: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            emp_id = row["employee_id"].strip().upper()
            records[emp_id] = {
                "employee_id": emp_id,
                "employee_name": row["employee_name"].strip(),
                "location": row["location"].strip(),
                "department": row["department"].strip(),
                "annual_balance": int(row["annual_balance"]),
                "sick_balance": int(row["sick_balance"]),
                "casual_balance": int(row["casual_balance"]),
                "parental_balance": int(row["parental_balance"]),
                "unpaid_taken": int(row["unpaid_taken"]),
                "tenure_months": int(row["tenure_months"]),
            }
    return records


def search_leave_policy(
    query: str,
    context: str | None = None,
    top_k: int = 3,
    rag: PolicyRAG | None = None,
) -> dict[str, Any]:
    """Search the RAG knowledge base for relevant leave policy rules."""
    retriever = rag or get_rag_instance()
    search_output = retriever.search(query=query, top_k=top_k, context=context)
    return {
        "tool": "search_leave_policy",
        "ok": True,
        "found": search_output["found"],
        "needs_hr_clarification": search_output["needs_hr_clarification"],
        "backend": search_output["backend"],
        "attempts": search_output["attempts"],
        "results": search_output["results"],
        "message": search_output.get("message"),
    }


def get_leave_balance(
    employee_id: str,
    leave_type: str | None = None,
    employees_path: Path | None = None,
) -> dict[str, Any]:
    """Return actual available leave balance(s) for an existing employee."""
    if not employee_id or not employee_id.strip():
        return {
            "tool": "get_leave_balance",
            "ok": False,
            "error": "Employee ID is required.",
        }

    emp_id = employee_id.strip().upper()
    employees = _load_employees(employees_path)
    if emp_id not in employees:
        return {
            "tool": "get_leave_balance",
            "ok": False,
            "error": f"Employee '{emp_id}' was not found in employee records.",
        }

    emp = employees[emp_id]
    balances = {
        "Annual": emp["annual_balance"],
        "Sick": emp["sick_balance"],
        "Casual": emp["casual_balance"],
        "Parental": emp["parental_balance"],
        "Unpaid_Taken": emp["unpaid_taken"],
    }

    if leave_type is not None:
        canonical = normalize_leave_type(leave_type)
        if not canonical:
            return {
                "tool": "get_leave_balance",
                "ok": False,
                "error": f"Unsupported leave type '{leave_type}'. Supported types: Annual, Sick, Casual, Parental, Unpaid.",
            }
        available = balances["Unpaid_Taken"] if canonical == "Unpaid" else balances[canonical]
        return {
            "tool": "get_leave_balance",
            "ok": True,
            "employee_id": emp_id,
            "employee_name": emp["employee_name"],
            "location": emp["location"],
            "department": emp["department"],
            "tenure_months": emp["tenure_months"],
            "leave_type": canonical,
            "available_balance": available,
            "balances": balances,
        }

    return {
        "tool": "get_leave_balance",
        "ok": True,
        "employee_id": emp_id,
        "employee_name": emp["employee_name"],
        "location": emp["location"],
        "department": emp["department"],
        "tenure_months": emp["tenure_months"],
        "balances": balances,
    }


def get_holidays(
    location: str,
    holidays_path: Path | None = None,
) -> dict[str, Any]:
    """Return location-specific holidays (including 'All' global holidays)."""
    if not location or not location.strip():
        return {
            "tool": "get_holidays",
            "ok": False,
            "error": "Location is required to look up holidays.",
        }

    loc_clean = location.strip()
    loc_lower = loc_clean.lower()
    path = holidays_path or HOLIDAYS_CSV
    holidays: list[dict[str, str]] = []

    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                row_loc = row["location"].strip().lower()
                if row_loc == loc_lower or row_loc == "all":
                    holidays.append(
                        {
                            "date": row["date"].strip(),
                            "name": row["name"].strip(),
                            "location": row["location"].strip(),
                        }
                    )

    # Deduplicate dates and prefer a location-specific holiday over an ``All`` entry.
    deduplicated: dict[str, dict[str, str]] = {}
    for holiday in holidays:
        holiday_date = holiday["date"]
        existing = deduplicated.get(holiday_date)
        if existing is None or (
            existing["location"].strip().lower() == "all"
            and holiday["location"].strip().lower() != "all"
        ):
            deduplicated[holiday_date] = holiday

    holidays = sorted(deduplicated.values(), key=lambda item: item["date"])
    return {
        "tool": "get_holidays",
        "ok": True,
        "location": loc_clean,
        "holidays": holidays,
    }


def calculate_leave_days(
    start_date: str,
    end_date: str,
    holidays: list[dict[str, str]] | list[str] | None = None,
) -> dict[str, Any]:
    """Calculate calendar days, working days, excluded weekends, and excluded holidays."""
    try:
        start = _parse_iso_date(start_date)
        end = _parse_iso_date(end_date)
    except (ValueError, AttributeError):
        return {
            "tool": "calculate_leave_days",
            "ok": False,
            "error": "Invalid date format. Use YYYY-MM-DD for start_date and end_date.",
        }

    if start > end:
        return {
            "tool": "calculate_leave_days",
            "ok": False,
            "error": f"Start date ({start.isoformat()}) cannot be after end date ({end.isoformat()}).",
        }

    holiday_map: dict[str, str] = {}
    for item in holidays or []:
        if isinstance(item, dict) and "date" in item:
            holiday_map[item["date"]] = item.get("name", "Public Holiday")
        elif isinstance(item, str):
            holiday_map[item] = "Public Holiday"

    total_calendar_days = 0
    working_days = 0
    excluded_weekends: list[str] = []
    excluded_holidays: list[dict[str, str]] = []

    current = start
    while current <= end:
        total_calendar_days += 1
        iso = current.isoformat()
        if current.weekday() >= 5:
            excluded_weekends.append(iso)
        elif iso in holiday_map:
            excluded_holidays.append({"date": iso, "name": holiday_map[iso]})
        else:
            working_days += 1
        current += timedelta(days=1)

    return {
        "tool": "calculate_leave_days",
        "ok": True,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "total_calendar_days": total_calendar_days,
        "working_days": working_days,
        "excluded_weekends": excluded_weekends,
        "excluded_holidays": excluded_holidays,
    }


def _calculate_pending_reserved_days(
    employee_id: str,
    leave_type: str,
    requests_path: Path | None = None,
) -> int:
    """Sum working days from unique Pending Approval requests for an employee and leave type."""
    path = requests_path or LEAVE_REQUESTS_CSV
    if not path.exists():
        return 0

    emp_id = employee_id.strip().upper()
    canonical_type = normalize_leave_type(leave_type)
    if not canonical_type:
        return 0

    reserved = 0
    seen_request_ids: set[str] = set()
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            req_id = row.get("request_id", "").strip()
            if req_id and req_id in seen_request_ids:
                continue
            if row.get("employee_id", "").strip().upper() != emp_id:
                continue
            if normalize_leave_type(row.get("leave_type")) != canonical_type:
                continue
            if row.get("status", "").strip().lower() != "pending approval":
                continue
            if req_id:
                seen_request_ids.add(req_id)
            reserved += int(row.get("working_days", 0))
    return reserved


def check_leave_eligibility(
    employee_id: str,
    leave_type: str,
    start_date: str,
    end_date: str,
    reference_date: date | None = None,
    employees_path: Path | None = None,
    holidays_path: Path | None = None,
    rag: PolicyRAG | None = None,
    requests_path: Path | None = None,
) -> dict[str, Any]:
    """Validate employee, balance, working days, notice period, and policy conditions."""
    canonical_type = normalize_leave_type(leave_type)
    if not canonical_type:
        return {
            "tool": "check_leave_eligibility",
            "ok": False,
            "eligible": False,
            "error": f"Unsupported leave type '{leave_type}'. Supported types: Annual, Sick, Casual, Parental, Unpaid.",
        }

    balance_res = get_leave_balance(employee_id, canonical_type, employees_path=employees_path)
    if not balance_res["ok"]:
        return {
            "tool": "check_leave_eligibility",
            "ok": False,
            "eligible": False,
            "error": balance_res["error"],
        }

    holidays_res = get_holidays(balance_res["location"], holidays_path=holidays_path)
    calc_res = calculate_leave_days(
        start_date=start_date,
        end_date=end_date,
        holidays=holidays_res.get("holidays", []),
    )
    if not calc_res["ok"]:
        return {
            "tool": "check_leave_eligibility",
            "ok": False,
            "eligible": False,
            "error": calc_res["error"],
        }

    working_days = calc_res["working_days"]
    if working_days <= 0:
        return {
            "tool": "check_leave_eligibility",
            "ok": True,
            "eligible": False,
            "reason_code": "no_working_days",
            "reason": "The selected date range contains 0 working days (only weekends and/or public holidays).",
            "employee_id": balance_res["employee_id"],
            "employee_name": balance_res["employee_name"],
            "location": balance_res["location"],
            "leave_type": canonical_type,
            "calculation": calc_res,
            "available_balance": balance_res["available_balance"],
            "requested_working_days": 0,
            "shortfall": 0,
        }

    today = reference_date or date.today()
    start_dt = _parse_iso_date(calc_res["start_date"])
    notice_days = (start_dt - today).days

    policy_violations: list[str] = []
    if start_dt < today:
        policy_violations.append(
            f"Requested start date ({start_dt.isoformat()}) is in the past relative to {today.isoformat()}."
        )

    if canonical_type == "Annual" and working_days >= 3 and notice_days < 3:
        policy_violations.append(
            "Annual Leave of 3 or more working days requires at least 3 calendar days advance notice."
        )
    elif canonical_type == "Casual" and working_days > 3:
        policy_violations.append(
            "Casual Leave cannot exceed 3 consecutive working days per occurrence."
        )
    elif canonical_type == "Parental":
        if balance_res["tenure_months"] < 12:
            policy_violations.append(
                "Parental Leave requires at least 12 months of continuous service."
            )
        if notice_days < 15:
            policy_violations.append(
                "Parental Leave requests must be submitted at least 15 calendar days in advance."
            )

    if policy_violations:
        return {
            "tool": "check_leave_eligibility",
            "ok": True,
            "eligible": False,
            "reason_code": "policy_condition_unmet",
            "reason": " ".join(policy_violations),
            "employee_id": balance_res["employee_id"],
            "employee_name": balance_res["employee_name"],
            "location": balance_res["location"],
            "leave_type": canonical_type,
            "calculation": calc_res,
            "available_balance": balance_res["available_balance"],
            "requested_working_days": working_days,
            "shortfall": 0,
            "notice_days": notice_days,
        }

    if canonical_type == "Unpaid":
        return {
            "tool": "check_leave_eligibility",
            "ok": True,
            "eligible": True,
            "reason_code": "eligible",
            "reason": "Employee is eligible to submit an Unpaid Leave (LWP) request for manager approval.",
            "employee_id": balance_res["employee_id"],
            "employee_name": balance_res["employee_name"],
            "location": balance_res["location"],
            "leave_type": canonical_type,
            "calculation": calc_res,
            "available_balance": 0,
            "requested_working_days": working_days,
            "shortfall": 0,
            "notice_days": notice_days,
        }

    actual_balance = balance_res["available_balance"]
    reserved_days = _calculate_pending_reserved_days(
        employee_id=balance_res["employee_id"],
        leave_type=canonical_type,
        requests_path=requests_path,
    )
    available_to_request = max(0, actual_balance - reserved_days)

    if available_to_request < working_days:
        shortfall = working_days - available_to_request
        alt_policy = search_leave_policy(
            "insufficient balance alternatives unpaid leave casual leave",
            rag=rag,
        )
        alternatives = [
            f"Apply for {shortfall} day(s) of Unpaid Leave (Leave Without Pay / LWP) subject to manager approval.",
            f"Split the request: use your {available_to_request} available {canonical_type} day(s) and request {shortfall} day(s) as Unpaid Leave (LWP).",
            f"Reschedule or shorten the leave to {available_to_request} working day(s) or fewer to stay within your remaining requestable balance.",
        ]
        if canonical_type == "Annual" and balance_res["balances"]["Casual"] > 0:
            alternatives.append(
                f"Check if short-term urgent days can use your available Casual Leave balance ({balance_res['balances']['Casual']} day(s), max 3 consecutive working days)."
            )

        reservation_note = (
            f" ({actual_balance} actual balance minus {reserved_days} pending reserved day(s))"
            if reserved_days > 0
            else ""
        )
        return {
            "tool": "check_leave_eligibility",
            "ok": True,
            "eligible": False,
            "reason_code": "insufficient_balance",
            "reason": (
                f"Insufficient {canonical_type} Leave balance: {available_to_request} day(s) available to request"
                f"{reservation_note}, {working_days} working day(s) requested (shortfall: {shortfall} day(s))."
            ),
            "employee_id": balance_res["employee_id"],
            "employee_name": balance_res["employee_name"],
            "location": balance_res["location"],
            "leave_type": canonical_type,
            "calculation": calc_res,
            "actual_balance": actual_balance,
            "reserved_days": reserved_days,
            "available_to_request": available_to_request,
            "available_balance": available_to_request,
            "requested_working_days": working_days,
            "shortfall": shortfall,
            "notice_days": notice_days,
            "alternatives": alternatives,
            "alternative_policy_references": alt_policy.get("results", []),
        }

    return {
        "tool": "check_leave_eligibility",
        "ok": True,
        "eligible": True,
        "reason_code": "eligible",
        "reason": (
            f"Eligible for {canonical_type} Leave: {working_days} working day(s) requested, "
            f"{available_to_request} day(s) available to request"
            + (f" ({actual_balance} actual balance minus {reserved_days} pending reserved day(s))." if reserved_days > 0 else ".")
        ),
        "employee_id": balance_res["employee_id"],
        "employee_name": balance_res["employee_name"],
        "location": balance_res["location"],
        "leave_type": canonical_type,
        "calculation": calc_res,
        "actual_balance": actual_balance,
        "reserved_days": reserved_days,
        "available_to_request": available_to_request,
        "available_balance": available_to_request,
        "requested_working_days": working_days,
        "shortfall": 0,
        "notice_days": notice_days,
    }


def get_employee_requests(
    employee_id: str,
    requests_path: Path | None = None,
    employees_path: Path | None = None,
) -> dict[str, Any]:
    """Fetch all leave requests for a given employee ID."""
    emp_id = (employee_id or "").strip().upper()
    if not emp_id:
        return {"ok": False, "error": "Employee ID is required.", "requests": []}

    employees = _load_employees(employees_path)
    if emp_id not in employees:
        return {
            "ok": False,
            "error": f"Employee '{emp_id}' was not found in employee records.",
            "requests": [],
        }

    path = requests_path or LEAVE_REQUESTS_CSV
    rows: list[dict[str, Any]] = []
    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["employee_id"].strip().upper() == emp_id:
                    rows.append(
                        {
                            "request_id": row["request_id"].strip(),
                            "employee_id": emp_id,
                            "employee_name": row["employee_name"].strip(),
                            "leave_type": row["leave_type"].strip(),
                            "start_date": row["start_date"].strip(),
                            "end_date": row["end_date"].strip(),
                            "working_days": int(row["working_days"]),
                            "reason": row["reason"].strip(),
                            "status": row["status"].strip(),
                            "created_at": row["created_at"].strip(),
                        }
                    )

    return {
        "ok": True,
        "employee_id": emp_id,
        "employee_name": employees[emp_id]["employee_name"],
        "requests": rows,
    }


def save_leave_request(
    employee_id: str,
    leave_type: str,
    start_date: str,
    end_date: str,
    reason: str,
    confirmation: bool,
    reference_date: date | None = None,
    employees_path: Path | None = None,
    holidays_path: Path | None = None,
    requests_path: Path | None = None,
    rag: PolicyRAG | None = None,
) -> dict[str, Any]:
    """Save a validated leave request as Approved and update balance after explicit confirmation."""
    if confirmation is not True:
        return {
            "tool": "save_leave_request",
            "ok": False,
            "saved": False,
            "status": "Confirmation Required",
            "error": "Explicit employee confirmation is required before saving a leave request.",
        }

    path = requests_path or LEAVE_REQUESTS_CSV

    with _CSV_LOCK:
        eligibility = check_leave_eligibility(
            employee_id=employee_id,
            leave_type=leave_type,
            start_date=start_date,
            end_date=end_date,
            reference_date=reference_date,
            employees_path=employees_path,
            holidays_path=holidays_path,
            rag=rag,
            requests_path=path,
        )
        if not eligibility["ok"] or not eligibility["eligible"]:
            return {
                "tool": "save_leave_request",
                "ok": False,
                "saved": False,
                "status": "Rejected",
                "error": eligibility.get("error") or eligibility.get("reason") or "Leave request is not eligible.",
                "eligibility": eligibility,
            }

        emp_id = eligibility["employee_id"]
        canonical_type = eligibility["leave_type"]
        norm_start = eligibility["calculation"]["start_date"]
        norm_end = eligibility["calculation"]["end_date"]
        working_days = eligibility["calculation"]["working_days"]
        clean_reason = (reason or "Personal leave").strip()

        req_start = _parse_iso_date(norm_start)
        req_end = _parse_iso_date(norm_end)

        existing_rows: list[dict[str, str]] = []
        if path.exists():
            with path.open("r", encoding="utf-8", newline="") as f:
                existing_rows = list(csv.DictReader(f))

        for row in existing_rows:
            if row["employee_id"].strip().upper() != emp_id:
                continue
            status = row["status"].strip().lower()
            if status not in {"pending approval", "approved"}:
                continue
            ex_start = _parse_iso_date(row["start_date"])
            ex_end = _parse_iso_date(row["end_date"])
            if ex_start <= req_end and req_start <= ex_end:
                return {
                    "tool": "save_leave_request",
                    "ok": False,
                    "saved": False,
                    "status": "Duplicate Rejected",
                    "error": (
                        f"Duplicate or overlapping leave request exists ({row['request_id']}: "
                        f"{row['start_date']} to {row['end_date']}, status: {row['status']})."
                    ),
                }

        emp_path = employees_path or EMPLOYEES_CSV
        if not emp_path.exists():
            return {"ok": False, "error": "Employees store not found."}

        with emp_path.open("r", encoding="utf-8", newline="") as f:
            emp_reader = csv.DictReader(f)
            emp_fieldnames = list(emp_reader.fieldnames or [])
            emp_rows = list(emp_reader)

        emp_row: dict[str, Any] | None = None
        for er in emp_rows:
            if er["employee_id"].strip().upper() == emp_id:
                emp_row = er
                break

        if not emp_row:
            return {"ok": False, "error": f"Employee '{emp_id}' was not found."}

        remaining_balance: int | None = None
        if canonical_type == "Unpaid":
            emp_row["unpaid_taken"] = str(int(emp_row["unpaid_taken"]) + working_days)
            balance_deducted = False
        elif canonical_type in _BALANCE_COLUMNS:
            col = _BALANCE_COLUMNS[canonical_type]
            current_bal = int(emp_row[col])
            if current_bal < working_days:
                return {
                    "ok": False,
                    "saved": False,
                    "status": "Rejected",
                    "error": f"Insufficient {canonical_type} balance ({current_bal} day(s) remaining).",
                }
            remaining_balance = current_bal - working_days
            emp_row[col] = str(remaining_balance)
            balance_deducted = True
        else:
            balance_deducted = False

        next_num = 1001 + len(existing_rows)
        existing_ids = {r.get("request_id", "").strip() for r in existing_rows}
        while f"REQ-{next_num}" in existing_ids:
            next_num += 1
        request_id = f"REQ-{next_num}"
        created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        new_row = {
            "request_id": request_id,
            "employee_id": emp_id,
            "employee_name": eligibility["employee_name"],
            "leave_type": canonical_type,
            "start_date": norm_start,
            "end_date": norm_end,
            "working_days": str(working_days),
            "reason": clean_reason,
            "status": "Approved",
            "created_at": created_at,
        }

        path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not path.exists() or path.stat().st_size == 0
        fieldnames = [
            "request_id",
            "employee_id",
            "employee_name",
            "leave_type",
            "start_date",
            "end_date",
            "working_days",
            "reason",
            "status",
            "created_at",
        ]
        _rewrite_csv(emp_path, emp_fieldnames, emp_rows)
        with path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow(new_row)

    return {
        "tool": "save_leave_request",
        "ok": True,
        "saved": True,
        "request_id": request_id,
        "employee_id": emp_id,
        "employee_name": eligibility["employee_name"],
        "leave_type": canonical_type,
        "start_date": norm_start,
        "end_date": norm_end,
        "working_days": working_days,
        "reason": clean_reason,
        "status": "Approved",
        "balance_deducted": balance_deducted,
        "remaining_balance": remaining_balance,
        "created_at": created_at,
    }


def list_employees(employees_path: Path | None = None) -> list[dict[str, Any]]:
    """Return all employee records sorted by employee_id."""
    employees = _load_employees(employees_path)
    return [employees[k] for k in sorted(employees.keys())]


def get_all_requests(
    status_filter: str | None = None,
    requests_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Return all leave requests, optionally filtered by status."""
    path = requests_path or LEAVE_REQUESTS_CSV
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    target_status = status_filter.strip().lower() if status_filter else None
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            st = row["status"].strip()
            if target_status and st.lower() != target_status:
                continue
            rows.append(
                {
                    "request_id": row["request_id"].strip(),
                    "employee_id": row["employee_id"].strip().upper(),
                    "employee_name": row["employee_name"].strip(),
                    "leave_type": row["leave_type"].strip(),
                    "start_date": row["start_date"].strip(),
                    "end_date": row["end_date"].strip(),
                    "working_days": int(row["working_days"]),
                    "reason": row["reason"].strip(),
                    "status": st,
                    "created_at": row["created_at"].strip(),
                }
            )
    return rows


def _rewrite_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def approve_leave_request(
    request_id: str,
    approver_id: str = "MGR-01",
    comment: str = "",
    employees_path: Path | None = None,
    requests_path: Path | None = None,
) -> dict[str, Any]:
    """Approve a Pending Approval request and atomically deduct employee leave balance."""
    req_path = requests_path or LEAVE_REQUESTS_CSV
    emp_path = employees_path or EMPLOYEES_CSV
    req_id_clean = request_id.strip().upper()

    with _CSV_LOCK:
        if not req_path.exists():
            return {"ok": False, "error": "Leave requests store not found."}

        with req_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            req_fieldnames = list(reader.fieldnames or [])
            req_rows = list(reader)

        target_row: dict[str, Any] | None = None
        for row in req_rows:
            if row["request_id"].strip().upper() == req_id_clean:
                target_row = row
                break

        if not target_row:
            return {"ok": False, "error": f"Leave request '{req_id_clean}' was not found."}
        if target_row["status"].strip().lower() != "pending approval":
            return {
                "ok": False,
                "error": f"Request '{req_id_clean}' cannot be approved because its status is '{target_row['status']}'.",
            }

        emp_id = target_row["employee_id"].strip().upper()
        canonical_type = normalize_leave_type(target_row["leave_type"])
        working_days = int(target_row["working_days"])

        if not emp_path.exists():
            return {"ok": False, "error": "Employees store not found."}

        with emp_path.open("r", encoding="utf-8", newline="") as f:
            emp_reader = csv.DictReader(f)
            emp_fieldnames = list(emp_reader.fieldnames or [])
            emp_rows = list(emp_reader)

        emp_row: dict[str, Any] | None = None
        for er in emp_rows:
            if er["employee_id"].strip().upper() == emp_id:
                emp_row = er
                break

        if not emp_row:
            return {"ok": False, "error": f"Employee '{emp_id}' was not found."}

        if canonical_type == "Unpaid":
            emp_row["unpaid_taken"] = str(int(emp_row["unpaid_taken"]) + working_days)
        elif canonical_type in _BALANCE_COLUMNS:
            col = _BALANCE_COLUMNS[canonical_type]
            current_bal = int(emp_row[col])
            if current_bal < working_days:
                return {
                    "ok": False,
                    "error": f"Cannot approve: employee '{emp_id}' only has {current_bal} {canonical_type} day(s) remaining.",
                }
            emp_row[col] = str(current_bal - working_days)

        target_row["status"] = "Approved"
        _rewrite_csv(emp_path, emp_fieldnames, emp_rows)
        _rewrite_csv(req_path, req_fieldnames, req_rows)

    return {
        "ok": True,
        "request_id": req_id_clean,
        "employee_id": emp_id,
        "leave_type": canonical_type,
        "working_days": working_days,
        "status": "Approved",
        "approved_by": approver_id,
        "comment": comment,
        "balance_deducted": True,
    }


def reject_leave_request(
    request_id: str,
    approver_id: str = "MGR-01",
    comment: str = "",
    requests_path: Path | None = None,
) -> dict[str, Any]:
    """Reject a Pending Approval request without deducting leave balance."""
    req_path = requests_path or LEAVE_REQUESTS_CSV
    req_id_clean = request_id.strip().upper()

    with _CSV_LOCK:
        if not req_path.exists():
            return {"ok": False, "error": "Leave requests store not found."}

        with req_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            req_fieldnames = list(reader.fieldnames or [])
            req_rows = list(reader)

        target_row: dict[str, Any] | None = None
        for row in req_rows:
            if row["request_id"].strip().upper() == req_id_clean:
                target_row = row
                break

        if not target_row:
            return {"ok": False, "error": f"Leave request '{req_id_clean}' was not found."}
        if target_row["status"].strip().lower() != "pending approval":
            return {
                "ok": False,
                "error": f"Request '{req_id_clean}' cannot be rejected because its status is '{target_row['status']}'.",
            }

        target_row["status"] = "Rejected"
        _rewrite_csv(req_path, req_fieldnames, req_rows)

    return {
        "ok": True,
        "request_id": req_id_clean,
        "employee_id": target_row["employee_id"].strip().upper(),
        "status": "Rejected",
        "rejected_by": approver_id,
        "comment": comment,
        "balance_deducted": False,
    }


def cancel_leave_request(
    request_id: str,
    employee_id: str,
    employees_path: Path | None = None,
    requests_path: Path | None = None,
) -> dict[str, Any]:
    """Allow an employee to cancel their own Pending Approval or Approved leave request."""
    req_path = requests_path or LEAVE_REQUESTS_CSV
    emp_path = employees_path or EMPLOYEES_CSV
    req_id_clean = request_id.strip().upper()
    emp_id_clean = employee_id.strip().upper()

    with _CSV_LOCK:
        if not req_path.exists():
            return {"ok": False, "error": "Leave requests store not found."}

        with req_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            req_fieldnames = list(reader.fieldnames or [])
            req_rows = list(reader)

        target_row: dict[str, Any] | None = None
        for row in req_rows:
            if row["request_id"].strip().upper() == req_id_clean:
                target_row = row
                break

        if not target_row:
            return {"ok": False, "error": f"Leave request '{req_id_clean}' was not found."}
        if target_row["employee_id"].strip().upper() != emp_id_clean:
            return {"ok": False, "error": "You can only cancel your own leave requests."}

        prior_status = target_row["status"].strip().lower()
        if prior_status not in {"pending approval", "approved"}:
            return {
                "ok": False,
                "error": f"Only Pending Approval or Approved requests can be cancelled (current status: '{target_row['status']}').",
            }

        balance_refunded = False
        if prior_status == "approved" and emp_path.exists():
            canonical_type = normalize_leave_type(target_row["leave_type"])
            working_days = int(target_row["working_days"])
            with emp_path.open("r", encoding="utf-8", newline="") as f:
                emp_reader = csv.DictReader(f)
                emp_fieldnames = list(emp_reader.fieldnames or [])
                emp_rows = list(emp_reader)
            for er in emp_rows:
                if er["employee_id"].strip().upper() == emp_id_clean:
                    if canonical_type == "Unpaid":
                        er["unpaid_taken"] = str(max(0, int(er["unpaid_taken"]) - working_days))
                    elif canonical_type in _BALANCE_COLUMNS:
                        col = _BALANCE_COLUMNS[canonical_type]
                        er[col] = str(int(er[col]) + working_days)
                        balance_refunded = True
                    _rewrite_csv(emp_path, emp_fieldnames, emp_rows)
                    break

        target_row["status"] = "Cancelled"
        _rewrite_csv(req_path, req_fieldnames, req_rows)

    return {
        "ok": True,
        "request_id": req_id_clean,
        "employee_id": emp_id_clean,
        "status": "Cancelled",
        "balance_deducted": False,
        "balance_refunded": balance_refunded,
    }
