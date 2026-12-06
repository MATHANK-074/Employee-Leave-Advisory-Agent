"""Central orchestrator AI Agent for the Employee Leave Advisory System."""

from __future__ import annotations

import calendar
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable

from app.rag import PolicyRAG, get_rag_instance
from app.tools import (
    calculate_leave_days,
    check_leave_eligibility,
    get_holidays,
    get_leave_balance,
    normalize_leave_type,
    save_leave_request,
    search_leave_policy,
)
from app.utils.memory import MemoryStore, SessionMemory, get_memory_store

_MONTHS = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_WEEKDAYS = {
    "monday": 0, "mon": 0,
    "tuesday": 1, "tue": 1, "tues": 1,
    "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3, "thur": 3, "thurs": 3,
    "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5,
    "sunday": 6, "sun": 6,
}

_WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "fifteen": 15,
}

_CONFIRM_PHRASES = {
    "yes", "y", "confirm", "confirmed", "i confirm", "yes confirm",
    "yes, confirm", "yes please", "proceed", "go ahead", "approve submission",
    "yes submit", "confirm and submit", "yes, submit",
}

_CANCEL_PHRASES = {
    "no", "n", "cancel", "stop", "abort", "nevermind", "never mind", "don't submit", "do not submit",
}

_UNSUPPORTED_LEAVE_KEYWORDS = [
    "sabbatical", "study leave", "bereavement", "marriage leave", "paternity",
    "comp off", "compensatory", "volunteer leave", "floating holiday",
]


class LLMProvider(ABC):
    """Provider-independent interface for optional LLM-backed response phrasing or NLU."""

    @property
    @abstractmethod
    def mode_name(self) -> str:
        """Human-readable identifier of the active provider mode."""

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True if an external LLM provider is configured."""


class LocalFallbackProvider(LLMProvider):
    """Honest deterministic local fallback when no external LLM API is configured."""

    @property
    def mode_name(self) -> str:
        return "local-deterministic-fallback"

    def is_configured(self) -> bool:
        return False


@dataclass
class AgentState:
    """Explicit state object passed across specialist agent nodes in the execution graph."""

    session_id: str
    user_message: str
    intent: str = "unknown"
    entities: dict[str, Any] = field(default_factory=dict)
    tool_results: dict[str, Any] = field(default_factory=dict)
    actions_taken: list[str] = field(default_factory=list)
    policy_references: list[dict[str, Any]] = field(default_factory=list)
    eligibility: dict[str, Any] | None = None
    requires_confirmation: bool = False
    request_status: str | None = None
    execution_trace: list[dict[str, str]] = field(default_factory=list)

    def add_trace(self, node: str, status: str, summary: str) -> None:
        self.execution_trace.append({"node": node, "status": status, "summary": summary})


class OpenAICompatibleProvider(LLMProvider):
    """Optional OpenAI-compatible provider (active only when API key is configured)."""

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        self.api_key = api_key or os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")

    @property
    def mode_name(self) -> str:
        # External LLM inference is not invoked by handle_message(); report actual runtime mode.
        return "local-deterministic-fallback"

    def is_configured(self) -> bool:
        return bool(self.api_key and self.api_key.strip())


class LeaveAdvisoryAgent:
    """Central orchestrator agent with RAG, tool calling, memory, routing, and guardrails."""

    def __init__(
        self,
        memory_store: MemoryStore | None = None,
        rag: PolicyRAG | None = None,
        provider: LLMProvider | None = None,
        reference_date: date | None = None,
        employees_path: Path | None = None,
        holidays_path: Path | None = None,
        requests_path: Path | None = None,
    ) -> None:
        self.memory_store = memory_store or get_memory_store()
        self.rag = rag or get_rag_instance()
        self.provider = provider or self._init_provider()
        self.reference_date = reference_date
        self.employees_path = employees_path
        self.holidays_path = holidays_path
        self.requests_path = requests_path

        self.tools: dict[str, Callable[..., dict[str, Any]]] = {
            "search_leave_policy": self._tool_search_leave_policy,
            "get_leave_balance": self._tool_get_leave_balance,
            "get_holidays": self._tool_get_holidays,
            "calculate_leave_days": self._tool_calculate_leave_days,
            "check_leave_eligibility": self._tool_check_leave_eligibility,
            "save_leave_request": self._tool_save_leave_request,
        }

    @staticmethod
    def _init_provider() -> LLMProvider:
        return LocalFallbackProvider()

    def _today(self) -> date:
        return self.reference_date or date.today()

    # ------------------------------------------------------------------
    # Tool wrappers bound to configured paths / RAG instance
    # ------------------------------------------------------------------
    def _tool_search_leave_policy(self, query: str, context: str | None = None, top_k: int = 3) -> dict[str, Any]:
        return search_leave_policy(query=query, context=context, top_k=top_k, rag=self.rag)

    def _tool_get_leave_balance(self, employee_id: str, leave_type: str | None = None) -> dict[str, Any]:
        return get_leave_balance(employee_id=employee_id, leave_type=leave_type, employees_path=self.employees_path)

    def _tool_get_holidays(self, location: str) -> dict[str, Any]:
        return get_holidays(location=location, holidays_path=self.holidays_path)

    def _tool_calculate_leave_days(
        self, start_date: str, end_date: str, holidays: list[dict[str, str]] | None = None
    ) -> dict[str, Any]:
        return calculate_leave_days(start_date=start_date, end_date=end_date, holidays=holidays)

    def _tool_check_leave_eligibility(
        self, employee_id: str, leave_type: str, start_date: str, end_date: str
    ) -> dict[str, Any]:
        return check_leave_eligibility(
            employee_id=employee_id,
            leave_type=leave_type,
            start_date=start_date,
            end_date=end_date,
            reference_date=self._today(),
            employees_path=self.employees_path,
            holidays_path=self.holidays_path,
            rag=self.rag,
            requests_path=self.requests_path,
        )

    def _tool_save_leave_request(
        self,
        employee_id: str,
        leave_type: str,
        start_date: str,
        end_date: str,
        reason: str,
        confirmation: bool,
    ) -> dict[str, Any]:
        return save_leave_request(
            employee_id=employee_id,
            leave_type=leave_type,
            start_date=start_date,
            end_date=end_date,
            reason=reason,
            confirmation=confirmation,
            reference_date=self._today(),
            employees_path=self.employees_path,
            holidays_path=self.holidays_path,
            requests_path=self.requests_path,
        )

    # ------------------------------------------------------------------
    # Entity extraction & intent classification
    # ------------------------------------------------------------------
    def _extract_entities(self, text: str) -> dict[str, Any]:
        lowered = text.lower().strip()
        entities: dict[str, Any] = {
            "employee_id": None,
            "leave_type": None,
            "unsupported_leave_type": None,
            "start_date": None,
            "end_date": None,
            "invalid_date_error": None,
            "location": None,
            "reason": None,
            "available_days_mentioned": None,
            "needed_days_mentioned": None,
            "requested_duration": None,
            "duration_unit": None,
            "month_label": None,
            "is_month_query": False,
        }

        # Employee ID (e.g., E1042)
        emp_match = re.search(r"\b(E\d{3,6})\b", text, re.IGNORECASE)
        if emp_match:
            entities["employee_id"] = emp_match.group(1).upper()

        # Leave type
        for kw in _UNSUPPORTED_LEAVE_KEYWORDS:
            if re.search(rf"\b{re.escape(kw)}\b", lowered):
                entities["unsupported_leave_type"] = kw.title()
                break

        if not entities["unsupported_leave_type"]:
            type_match = re.search(
                r"\b(annual|sick|casual|parental|unpaid|lwp)\b(?:\s+leave)?",
                lowered,
            )
            if type_match:
                entities["leave_type"] = normalize_leave_type(type_match.group(1))
            elif re.search(r"\b(vacation|pto)\b", lowered):
                entities["leave_type"] = "Annual"
            elif re.search(r"\b(maternity|paternity)\b", lowered):
                entities["leave_type"] = "Parental"
            elif re.search(r"\b(fever|unwell|not\s+feeling\s+well|sick|ill|cold|flu|headache)\b", lowered):
                entities["leave_type"] = "Sick"
            elif re.search(r"\b(doctor|medical|advised|fever|unwell|not\s+feeling\s+well)\b", lowered) and re.search(
                r"\b(days?|weeks?|take)\b", lowered
            ):
                entities["leave_type"] = "Sick"

        # Location (if explicitly stated)
        for loc in ("Bangalore", "London", "New York"):
            if loc.lower() in lowered:
                entities["location"] = loc
                break

        # Shortfall numbers: "have only 2 days available but need 5 days"
        avail_match = re.search(r"(?:have|only|available)\D{0,15}(\d+)\s*day", lowered)
        need_match = re.search(r"(?:need|want|require|request)\D{0,15}(\d+)\s*day", lowered)
        if avail_match and need_match:
            entities["available_days_mentioned"] = int(avail_match.group(1))
            entities["needed_days_mentioned"] = int(need_match.group(1))

        # Duration extraction ("4 days", "four days", "4 working days", "one week", "3 days of sick leave")
        req_dur, dur_unit = self._extract_duration(lowered)
        entities["requested_duration"] = req_dur
        entities["duration_unit"] = dur_unit

        # Dates extraction (explicit dates first, then month-level queries like "this month", "December", "January 2027")
        start_date, end_date, date_err = self._extract_dates(text)
        if not start_date and not date_err:
            m_start, m_end, m_label = self._extract_month_range(text)
            if m_start and m_end:
                start_date, end_date = m_start, m_end
                entities["month_label"] = m_label
                entities["is_month_query"] = True
        if start_date and end_date == start_date and req_dur and req_dur > 1:
            end_date = None
        entities["start_date"] = start_date
        entities["end_date"] = end_date
        entities["invalid_date_error"] = date_err

        # Reason extraction
        reason_match = re.search(r"\b(?:reason|because|for)\s*[:\-]?\s*([A-Za-z0-9 ,.'-]{3,80})$", text.strip(), re.IGNORECASE)
        if reason_match and not any(
            w in reason_match.group(1).lower() for w in ["annual", "sick", "casual", "december", "monday", "friday"]
        ):
            entities["reason"] = reason_match.group(1).strip()

        return entities

    @staticmethod
    def _extract_duration(lowered: str) -> tuple[int | None, str | None]:
        """Extract requested leave duration and optional unit without confusing balance numbers."""
        # Standalone unit clarification reply (e.g. "working days" or "calendar days")
        if re.search(r"\bworking\s+days?\b", lowered) and not re.search(r"\b\d+\b", lowered):
            unit_only = "working_days"
        elif re.search(r"\bcalendar\s+days?\b", lowered) and not re.search(r"\b\d+\b", lowered):
            unit_only = "calendar_days"
        else:
            unit_only = None

        # Ignore numbers describing balance or entitlement ("have only 2 days available", "entitled to 18 days")
        if re.search(r"\b(available|remaining|balance|entitled|entitlement)\b", lowered) and not re.search(
            r"\b(apply|need|take|want|request|for)\b", lowered
        ):
            return None, unit_only

        # Week expressions: "one week", "1 week", "two weeks"
        week_match = re.search(r"\b(\d+|one|two|three|four)\s+weeks?\b", lowered)
        if week_match:
            raw_num = week_match.group(1)
            weeks = int(raw_num) if raw_num.isdigit() else _WORD_NUMBERS.get(raw_num, 1)
            return weeks * 5, "working_days"

        # Day expressions: "4 working days", "5 consecutive days", "next 5 days", "four days", "from tomorrow for 3 days"
        num_pattern = r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen)"
        day_match = re.search(
            rf"\b{num_pattern}\s+(?:(working|business|calendar|consecutive|continuous)\s+)?days?(?:\s+off|\s+of\s+[a-z]+\s+leave)?\b",
            lowered,
        )
        if day_match:
            # Ensure we didn't match an available-balance clause like "have only 2 days available"
            prefix = lowered[: day_match.start()]
            if not re.search(r"\b(only|have|available|balance|entitled)\s*$", prefix.strip()):
                raw_num = day_match.group(1)
                count = int(raw_num) if raw_num.isdigit() else _WORD_NUMBERS.get(raw_num, 0)
                if count > 0:
                    unit_raw = day_match.group(2)
                    if unit_raw in {"working", "business"}:
                        return count, "working_days"
                    if unit_raw == "calendar":
                        return count, "calendar_days"
                    return count, None

        return None, unit_only

    def _extract_month_range(self, text: str) -> tuple[str | None, str | None, str | None]:
        """Extract first and last ISO dates for month-level queries ('this month', 'December', 'January 2027')."""
        today = self._today()
        lowered = text.lower()

        if re.search(r"\b(this|current)\s+month\b", lowered):
            last_day = calendar.monthrange(today.year, today.month)[1]
            return (
                date(today.year, today.month, 1).isoformat(),
                date(today.year, today.month, last_day).isoformat(),
                date(today.year, today.month, 1).strftime("%B %Y"),
            )

        if re.search(r"\bnext\s+month\b", lowered):
            year = today.year + (1 if today.month == 12 else 0)
            month = 1 if today.month == 12 else today.month + 1
            last_day = calendar.monthrange(year, month)[1]
            return (
                date(year, month, 1).isoformat(),
                date(year, month, last_day).isoformat(),
                date(year, month, 1).strftime("%B %Y"),
            )

        # Standalone or "in <Month> [YYYY]" / "<Month> holidays" (only when no day number is attached)
        month_names = "|".join(_MONTHS.keys())
        m_match = re.search(rf"\b({month_names})(?:\s+(\d{{4}}))?\b", lowered)
        if m_match and not re.search(rf"\b\d{{1,2}}\s+(?:{month_names})\b|\b(?:{month_names})\s+\d{{1,2}}\b", lowered):
            month = _MONTHS[m_match.group(1).lower()]
            year = int(m_match.group(2)) if m_match.group(2) else today.year
            last_day = calendar.monthrange(year, month)[1]
            return (
                date(year, month, 1).isoformat(),
                date(year, month, last_day).isoformat(),
                date(year, month, 1).strftime("%B %Y"),
            )

        return None, None, None

    @staticmethod
    def _compute_end_date_from_duration(
        start_date_iso: str,
        duration: int,
        unit: str,
        holidays: list[dict[str, str]] | None = None,
    ) -> str:
        """Compute inclusive end_date from start_date, duration, unit, and holidays."""
        start_dt = date.fromisoformat(start_date_iso)
        if unit == "calendar_days":
            return (start_dt + timedelta(days=duration - 1)).isoformat()

        holiday_dates = {h["date"] for h in (holidays or []) if "date" in h}
        counted = 0
        current = start_dt
        while True:
            if current.weekday() < 5 and current.isoformat() not in holiday_dates:
                counted += 1
                if counted >= duration:
                    return current.isoformat()
            current += timedelta(days=1)

    def _extract_dates(self, text: str) -> tuple[str | None, str | None, str | None]:
        today = self._today()

        # 1. Explicit ISO dates: YYYY-MM-DD
        iso_matches = re.findall(r"\b(\d{4}-\d{2}-\d{2})\b", text)
        if iso_matches:
            parsed: list[date] = []
            for raw in iso_matches[:2]:
                try:
                    parsed.append(date.fromisoformat(raw))
                except ValueError:
                    return None, None, f"Invalid calendar date '{raw}'."
            if len(parsed) == 1:
                return parsed[0].isoformat(), parsed[0].isoformat(), None
            if parsed[0] > parsed[1]:
                return None, None, f"Start date ({parsed[0].isoformat()}) cannot be after end date ({parsed[1].isoformat()})."
            return parsed[0].isoformat(), parsed[1].isoformat(), None

        # 1b. Numeric DD.MM.YYYY, DD-MM-YYYY, or DD/MM/YYYY dates: "7.12.2026 to 12.12.2026"
        dmy_num_matches = re.findall(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{4})\b", text)
        if dmy_num_matches:
            parsed_num: list[date] = []
            for d_str, m_str, y_str in dmy_num_matches[:2]:
                first, second, year = int(d_str), int(m_str), int(y_str)
                if second > 12 and first <= 12:
                    return (
                        None,
                        None,
                        f"Date '{d_str}.{m_str}.{y_str}' looks like MM/DD/YYYY. Please use DD.MM.YYYY, DD-MM-YYYY, YYYY-MM-DD, or a month name (e.g., 7 December 2026).",
                    )
                try:
                    parsed_num.append(date(year, second, first))
                except ValueError:
                    return None, None, f"Invalid calendar date '{d_str}.{m_str}.{y_str}'."
            if len(parsed_num) == 1:
                return parsed_num[0].isoformat(), parsed_num[0].isoformat(), None
            if parsed_num[0] > parsed_num[1]:
                return (
                    None,
                    None,
                    f"Start date ({parsed_num[0].isoformat()}) cannot be after end date ({parsed_num[1].isoformat()}).",
                )
            return parsed_num[0].isoformat(), parsed_num[1].isoformat(), None

        # 2. Natural month/day dates: "14 December to 18 December", "December 14 to December 18", "31 February"
        month_names = "|".join(_MONTHS.keys())
        pattern_dmy = rf"\b(\d{{1,2}})\s+({month_names})(?:\s+(\d{{4}}))?\b"
        pattern_mdy = rf"\b({month_names})\s+(\d{{1,2}})(?:,?\s+(\d{{4}}))?\b"

        matches_dmy = list(re.finditer(pattern_dmy, text, re.IGNORECASE))
        matches_mdy = list(re.finditer(pattern_mdy, text, re.IGNORECASE))

        extracted_dates: list[date] = []
        if matches_dmy:
            for m in matches_dmy[:2]:
                day = int(m.group(1))
                month = _MONTHS[m.group(2).lower()]
                year = int(m.group(3)) if m.group(3) else today.year
                if day < 1 or day > calendar.monthrange(year, month)[1]:
                    return None, None, f"Invalid calendar date: {day} {m.group(2)} {year}."
                extracted_dates.append(date(year, month, day))
        elif matches_mdy:
            for m in matches_mdy[:2]:
                month = _MONTHS[m.group(1).lower()]
                day = int(m.group(2))
                year = int(m.group(3)) if m.group(3) else today.year
                if day < 1 or day > calendar.monthrange(year, month)[1]:
                    return None, None, f"Invalid calendar date: {m.group(1)} {day} {year}."
                extracted_dates.append(date(year, month, day))

        if extracted_dates:
            if len(extracted_dates) == 1:
                return extracted_dates[0].isoformat(), extracted_dates[0].isoformat(), None
            if extracted_dates[0] > extracted_dates[1]:
                return (
                    None,
                    None,
                    f"Start date ({extracted_dates[0].isoformat()}) cannot be after end date ({extracted_dates[1].isoformat()}).",
                )
            return extracted_dates[0].isoformat(), extracted_dates[1].isoformat(), None

        # 3. Weekday range: "Monday to Friday"
        wd_names = "|".join(_WEEKDAYS.keys())
        wd_match = re.search(rf"\b({wd_names})\s+(?:to|through|-)\s+({wd_names})\b", text, re.IGNORECASE)
        if wd_match:
            start_wd = _WEEKDAYS[wd_match.group(1).lower()]
            end_wd = _WEEKDAYS[wd_match.group(2).lower()]
            days_ahead = (start_wd - today.weekday()) % 7
            if days_ahead == 0:
                days_ahead = 7
            start_dt = today + timedelta(days=days_ahead)
            span = (end_wd - start_wd) % 7
            end_dt = start_dt + timedelta(days=span)
            return start_dt.isoformat(), end_dt.isoformat(), None

        # 4. Relative phrases: "next week", "this week", "tomorrow"
        lowered_text = text.lower()
        if re.search(r"\bnext\s+week\b", lowered_text):
            days_to_next_mon = (7 - today.weekday()) % 7 or 7
            start_dt = today + timedelta(days=days_to_next_mon)
            end_dt = start_dt + timedelta(days=4)
            return start_dt.isoformat(), end_dt.isoformat(), None
        if re.search(r"\bthis\s+week\b", lowered_text):
            start_dt = today
            days_to_fri = max(0, 4 - today.weekday())
            end_dt = today + timedelta(days=days_to_fri)
            return start_dt.isoformat(), end_dt.isoformat(), None
        if re.search(r"\btomorrow\b", lowered_text):
            tmr = today + timedelta(days=1)
            return tmr.isoformat(), tmr.isoformat(), None

        # 5. Incomplete numeric range without month/year (e.g., "from 7 to 12")
        if re.search(r"\bfrom\s+\d{1,2}\s+to\s+\d{1,2}\b", lowered_text):
            return (
                None,
                None,
                "Please include the month and year for your dates (for example, '7 December 2026 to 12 December 2026' or '07.12.2026 to 12.12.2026').",
            )

        return None, None, None

    def _classify_intent(self, text: str, entities: dict[str, Any], memory: SessionMemory) -> str:
        lowered = text.lower().strip()
        cleaned = re.sub(r"[.!?,]+$", "", lowered).strip()

        if entities["invalid_date_error"] or entities["unsupported_leave_type"]:
            return "invalid_request"

        has_new_request_details = any(
            entities.get(key) is not None
            for key in ("employee_id", "leave_type", "start_date", "end_date", "location", "requested_duration", "duration_unit")
        )
        has_valid_pending_confirmation = (
            memory.confirmation_status == "pending"
            and bool(memory.employee_id)
            and bool(memory.leave_type)
            and bool(memory.start_date)
            and bool(memory.end_date)
            and memory.last_calculation is not None
            and memory.last_eligibility is not None
            and bool(memory.last_eligibility.get("eligible"))
        )

        # 1. Explicit confirmation / cancellation
        has_negation = bool(
            re.search(r"\b(not|no|never|cancel|stop|abort|don't|do not)\b", cleaned)
        )
        has_confirm_word = bool(
            re.search(r"\b(yes|confirm|confirmed|proceed)\b", cleaned)
        )
        is_explicit_confirm_phrase = (
            cleaned in _CONFIRM_PHRASES
            or (has_confirm_word and not has_negation and not any(w in lowered for w in ["policy", "rule", "how", "what"]))
        )
        if not has_new_request_details:
            if has_valid_pending_confirmation and is_explicit_confirm_phrase:
                return "confirm_submission"
            if memory.confirmation_status == "pending" and (cleaned in _CANCEL_PHRASES or has_negation):
                return "cancel_submission"
            if (
                re.search(r"\bconfirm\b", cleaned)
                and not has_negation
                and not any(w in lowered for w in ["policy", "rule", "how", "what"])
            ):
                return "confirm_without_pending"

        # Explicit submit command (e.g., "Submit my leave request.")
        if any(p in lowered for p in ["submit my leave", "submit leave", "submit the request", "submit request"]):
            return "confirm_submission" if has_valid_pending_confirmation else "confirm_without_pending"

        # Insufficient balance scenario stated directly
        if (
            entities["available_days_mentioned"] is not None
            and entities["needed_days_mentioned"] is not None
            and entities["available_days_mentioned"] < entities["needed_days_mentioned"]
        ) or ("insufficient" in lowered or "not enough" in lowered or "shortfall" in lowered):
            return "insufficient_balance"

        # 2. Explicit leave application intent (natural phrases + imperfect grammar)
        is_leave_app_phrase = bool(
            re.search(
                r"\b("
                r"i\s+(?:am|m)\s+(?:on\s+)?leave|"
                r"need\s+(?:a\s+|some\s+)?leave|"
                r"want\s+(?:to\s+(?:take|apply|book|request)\s+)?(?:a\s+)?(?:[a-z]+\s+)?leave|"
                r"apply\s+(?:for\s+)?(?:a\s+)?(?:[a-z]+\s+)?leave|"
                r"request\s+(?:a\s+)?(?:[a-z]+\s+)?leave|"
                r"book\s+(?:a\s+)?(?:[a-z]+\s+)?leave|"
                r"take\s+(?:a\s+)?(?:[a-z]+\s+)?leave|"
                r"apply\s+for\s+(?:it|this|that)|"
                r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+days?\s+off|"
                r"days?\s+off"
                r")\b",
                lowered,
            )
        )
        is_policy_question_words = any(
            p in lowered
            for p in [
                "policy",
                "rule",
                "entitled",
                "entitlement",
                "carry forward",
                "notice period",
                "allowed",
                "what is",
                "explain",
                "at once",
                "at a time",
                "maximum",
                "max days",
                "duration limit",
                "how many days can i take",
            ]
        ) or (
            any(w in lowered for w in ["continuous", "continuously", "consecutive"])
            and not is_leave_app_phrase
        )
        if not is_policy_question_words and (
            is_leave_app_phrase
            or (entities["leave_type"] and entities["requested_duration"] is not None)
            or (entities["leave_type"] and re.search(r"\bfor\s+(?:\d+|one|two|three|four|five)\s+day", lowered))
            or (entities["start_date"] and entities["end_date"] and (entities["leave_type"] or memory.pending_intent == "leave_application"))
        ):
            return "leave_application"

        # 3. Explicit policy questions (including continuous / consecutive duration questions)
        if is_policy_question_words:
            return "policy_question"

        # 4. Working days / holiday / monthly calculation questions (must run BEFORE balance_question)
        is_unit_reply = (
            lowered.strip(" .!?") in {"working days", "working day", "calendar days", "calendar day"}
            and memory.pending_intent == "leave_application"
        )
        is_holiday_or_workday_q = bool(
            not is_unit_reply
            and re.search(r"\b(working\s+days?|holidays?|weekdays?)\b", lowered)
            and not any(w in lowered for w in ["balance", "remaining", "days left", "entitled", "policy"])
        )
        if (
            is_holiday_or_workday_q
            or any(
                p in lowered
                for p in [
                    "how many working days",
                    "working days from",
                    "calculate working days",
                    "how many days from",
                    "working days between",
                ]
            )
            or (
                entities["start_date"]
                and entities["end_date"]
                and not entities["leave_type"]
                and not is_leave_app_phrase
                and memory.pending_intent != "leave_application"
                and memory.confirmation_status != "pending"
                and not any(w in lowered for w in ["change", "switch", "instead", "update"])
            )
        ):
            return "leave_calculation"

        # 5. Balance question ("How many leaves do I have?", "How much annual leave is remaining?")
        if any(
            p in lowered
            for p in [
                "balance",
                "how many",
                "how much",
                "remaining",
                "days do i have",
                "leaves do i have",
                "days left",
            ]
        ) and not (entities["start_date"] and entities["end_date"]):
            return "balance_question"

        # 6. Follow-up providing only missing info (e.g., "My ID is E1042", "7-12-2026 to 10-12-2026", "working days", or "Annual leave")
        if memory.pending_intent and (
            entities["employee_id"]
            or entities["leave_type"]
            or entities["start_date"]
            or entities["location"]
            or entities["requested_duration"]
            or entities["duration_unit"]
        ):
            return memory.pending_intent

        if memory.employee_id or memory.leave_type or memory.start_date:
            if entities["employee_id"] or entities["leave_type"] or entities["start_date"]:
                if memory.leave_type or entities["leave_type"] or memory.start_date or entities["start_date"]:
                    return "leave_application"
                return "balance_question"

        return "policy_question"

    # ------------------------------------------------------------------
    # Specialist Agent Nodes (Request -> Triage -> Retrieve -> Grade -> Tools -> Route -> Recommend)
    # ------------------------------------------------------------------
    def _node_triage(self, state: AgentState, memory: SessionMemory) -> None:
        """Triage & Slot-Filling Agent: extract entities, classify intent, and sync memory."""
        entities = self._extract_entities(state.user_message)
        intent = self._classify_intent(state.user_message, entities, memory)
        state.entities = entities
        state.intent = intent

        if entities["employee_id"]:
            memory.update_employee(entities["employee_id"])
        if entities["leave_type"]:
            memory.update_leave_type(entities["leave_type"])
        if memory.confirmation_status == "submitted" and intent == "leave_application" and not entities["start_date"]:
            memory.start_date = None
            memory.end_date = None
            memory.invalidate_calculations()
        if entities["requested_duration"] is not None or entities["duration_unit"] is not None:
            memory.update_duration(entities["requested_duration"], entities["duration_unit"])
            if entities["requested_duration"] and entities["requested_duration"] > 1 and not entities["end_date"]:
                memory.end_date = None
                memory.invalidate_calculations()
        if entities["start_date"] or entities["end_date"]:
            s_date = entities["start_date"]
            e_date = entities["end_date"]
            if s_date and e_date == s_date and memory.requested_duration and memory.requested_duration > 1:
                e_date = None
            memory.update_dates(s_date, e_date)
        elif intent == "leave_application" and memory.confirmation_status == "pending" and (
            entities["requested_duration"] is not None or entities["leave_type"] is not None
        ):
            memory.invalidate_calculations()
        if entities["location"]:
            if intent == "leave_calculation" or (intent != "balance_question" and not memory.location):
                memory.location = entities["location"]
        if entities["reason"]:
            memory.reason = entities["reason"]

        state.add_trace("TriageAgent", "ok", f"intent={intent}")

    def _node_retrieve_and_grade(
        self, state: AgentState, query: str, context: str | None = None
    ) -> dict[str, Any]:
        """Policy RAG & Grader Agent: retrieve policy chunks, grade relevance, and rewrite if needed."""
        rag_res = self.tools["search_leave_policy"](query=query, context=context)
        state.tool_results["search_leave_policy"] = rag_res
        state.actions_taken.append("search_leave_policy")
        attempts = len(rag_res.get("attempts", []))
        if rag_res.get("found"):
            state.policy_references = rag_res.get("results", [])
            state.add_trace("PolicyRAGAgent", "ok", f"relevant in {attempts} attempt(s) ({rag_res.get('backend')})")
        else:
            state.add_trace("PolicyRAGAgent", "hr_clarification", f"irrelevant after {attempts} attempt(s)")
        return rag_res

    def _node_submission_guard(self, state: AgentState, memory: SessionMemory) -> dict[str, Any]:
        """Submission Guard Agent: enforce explicit confirmation and idempotent duplicate-safe saving."""
        elig = memory.last_eligibility or {}
        matches_checked = (
            memory.confirmation_status == "pending"
            and elig.get("eligible") is True
            and elig.get("employee_id") == memory.employee_id
            and elig.get("leave_type") == memory.leave_type
            and (elig.get("calculation") or {}).get("start_date") == memory.start_date
            and (elig.get("calculation") or {}).get("end_date") == memory.end_date
        )
        if not matches_checked:
            res = {
                "tool": "save_leave_request",
                "ok": False,
                "saved": False,
                "status": "Confirmation Required",
                "error": "I don't have a leave request awaiting confirmation yet. Please provide your leave dates so I can check eligibility first.",
            }
            state.tool_results["save_leave_request"] = res
            state.add_trace("SubmissionGuardAgent", "blocked", "no valid pending confirmation")
            return res

        save_res = self.tools["save_leave_request"](
            employee_id=memory.employee_id,
            leave_type=memory.leave_type,
            start_date=memory.start_date,
            end_date=memory.end_date,
            reason=memory.reason or "Employee leave request",
            confirmation=True,
        )
        state.tool_results["save_leave_request"] = save_res
        state.actions_taken.append("save_leave_request")
        state.add_trace(
            "SubmissionGuardAgent",
            "ok" if save_res.get("ok") else "blocked",
            save_res.get("status", "processed"),
        )
        return save_res

    # ------------------------------------------------------------------
    # Main orchestration entry point
    # ------------------------------------------------------------------
    def handle_message(self, message: str, session_id: str = "default") -> dict[str, Any]:
        """Process an employee message through the state-graph agent pipeline."""
        memory = self.memory_store.get_or_create(session_id)
        memory.add_turn("user", message)

        state = AgentState(session_id=memory.session_id, user_message=message)
        self._node_triage(state, memory)
        entities = state.entities
        intent = state.intent

        tool_results = state.tool_results
        actions_taken = state.actions_taken
        policy_references = state.policy_references
        eligibility_result: dict[str, Any] | None = None
        requires_confirmation = False
        request_status: str | None = None

        # BRANCH G: Invalid Request
        if intent == "invalid_request":
            error_msg = entities["invalid_date_error"] or (
                f"Unsupported leave type '{entities['unsupported_leave_type']}'. "
                "Supported leave types are: Annual, Sick, Casual, Parental, and Unpaid."
            )
            response = self._build_response(
                message=error_msg,
                intent="invalid_request",
                tool_results=tool_results,
                policy_references=policy_references,
                eligibility=None,
                requires_confirmation=False,
                request_status="Rejected",
                actions_taken=["Validated input and rejected invalid request"],
                memory=memory,
            )
            memory.add_turn("assistant", response["message"])
            return response

        # BRANCH A: Policy Question
        if intent == "policy_question":
            explicit_leave_type = entities.get("leave_type")
            is_followup_question = bool(
                memory.leave_type
                and re.search(
                    r"\b(it|that|this|same|carry forward|notice period|notice|eligibility|rules for it)\b",
                    message.lower(),
                )
            )
            ctx_leave_type = explicit_leave_type or (memory.leave_type if is_followup_question else None)
            ctx = f"{ctx_leave_type} leave policy" if ctx_leave_type else None
            rag_res = self._node_retrieve_and_grade(state, query=message, context=ctx)
            policy_references = state.policy_references

            if not rag_res["found"] or rag_res["needs_hr_clarification"]:
                msg = (
                    "I could not find a relevant company leave policy for your question after retrying retrieval. "
                    "Please contact HR for clarification so we do not guess or fabricate policy rules."
                )
            else:
                policy_references = rag_res["results"]
                top = policy_references[0]
                is_continuous_q = any(
                    w in message.lower()
                    for w in ["continuous", "continuously", "consecutive", "at once", "at a time", "maximum", "max days", "duration limit"]
                )
                if is_continuous_q and "annual" in top["section_name"].lower():
                    msg = (
                        f"According to **{top['document_name']}** ({top['section_name']}):\n\n"
                        f"- **Annual entitlement:** 18 working days per calendar year (accrued at 1.5 days/month).\n"
                        f"- **Advance notice:** Requests of 3 or more working days require at least 3 calendar days' notice.\n"
                        f"- **Maximum consecutive duration:** The Annual Leave Policy **does not specify a maximum consecutive-day limit**. "
                        f"Please check with HR or your manager if you plan an extended continuous absence.\n\n"
                        f"Source: `{top['source_reference']}` (relevance: {top['relevance_score']})."
                    )
                else:
                    msg = (
                        f"According to **{top['document_name']}** ({top['section_name']}):\n\n"
                        f"{top['content']}\n\n"
                        f"Source: `{top['source_reference']}` (relevance: {top['relevance_score']})."
                    )

            response = self._build_response(
                message=msg,
                intent="policy_question",
                tool_results=tool_results,
                policy_references=policy_references,
                eligibility=None,
                requires_confirmation=False,
                request_status=None,
                actions_taken=actions_taken,
                memory=memory,
                execution_trace=state.execution_trace,
            )
            memory.add_turn("assistant", response["message"])
            return response

        # BRANCH B: Balance Question
        if intent == "balance_question":
            if not memory.employee_id:
                msg = "To check your leave balance, please provide your Employee ID (for example, `E1042`)."
                return self._finish_missing(msg, "balance_question", memory, tool_results, actions_taken)

            bal_res = self.tools["get_leave_balance"](
                employee_id=memory.employee_id,
                leave_type=memory.leave_type,
            )
            tool_results["get_leave_balance"] = bal_res
            actions_taken.append("get_leave_balance")

            if not bal_res["ok"]:
                return self._finish_invalid(bal_res["error"], memory, tool_results, actions_taken)

            memory.update_employee(
                bal_res["employee_id"],
                employee_name=bal_res["employee_name"],
                location=bal_res["location"],
            )

            if memory.leave_type:
                avail = bal_res["available_balance"]
                msg = (
                    f"Hello {bal_res['employee_name']} (`{bal_res['employee_id']}`, {bal_res['location']}): "
                    f"you currently have **{avail} working day(s)** of **{memory.leave_type} Leave** available."
                )
            else:
                b = bal_res["balances"]
                msg = (
                    f"Leave balances for {bal_res['employee_name']} (`{bal_res['employee_id']}`, {bal_res['location']}):\n"
                    f"- Annual: {b['Annual']} day(s)\n"
                    f"- Sick: {b['Sick']} day(s)\n"
                    f"- Casual: {b['Casual']} day(s)\n"
                    f"- Parental: {b['Parental']} day(s)\n"
                    f"- Unpaid Taken: {b['Unpaid_Taken']} day(s)"
                )

            response = self._build_response(
                message=msg,
                intent="balance_question",
                tool_results=tool_results,
                policy_references=policy_references,
                eligibility=None,
                requires_confirmation=False,
                request_status=None,
                actions_taken=actions_taken,
                memory=memory,
                execution_trace=state.execution_trace,
            )
            memory.add_turn("assistant", response["message"])
            return response

        # BRANCH C: Leave Calculation
        if intent == "leave_calculation":
            if not memory.start_date or not memory.end_date:
                msg = "Please provide the start and end dates (for example, `Monday to Friday` or `2026-12-14 to 2026-12-18`)."
                return self._finish_missing(msg, "leave_calculation", memory, tool_results, actions_taken)

            location = memory.location
            if not location and memory.employee_id:
                bal_res = self.tools["get_leave_balance"](employee_id=memory.employee_id)
                tool_results["get_leave_balance"] = bal_res
                actions_taken.append("get_leave_balance")
                if bal_res["ok"]:
                    location = bal_res["location"]
                    memory.update_employee(bal_res["employee_id"], bal_res["employee_name"], location)

            hol_res = self.tools["get_holidays"](location=location or "All")
            tool_results["get_holidays"] = hol_res
            actions_taken.append("get_holidays")

            calc_res = self.tools["calculate_leave_days"](
                start_date=memory.start_date,
                end_date=memory.end_date,
                holidays=hol_res.get("holidays", []),
            )
            tool_results["calculate_leave_days"] = calc_res
            actions_taken.append("calculate_leave_days")

            if not calc_res["ok"]:
                return self._finish_invalid(calc_res["error"], memory, tool_results, actions_taken)

            memory.last_calculation = calc_res
            total_weekdays = calc_res["total_calendar_days"] - len(calc_res["excluded_weekends"])
            excluded_wknd_count = len(calc_res["excluded_weekends"])
            excluded_hols = (
                ", ".join(f"{h['date']} ({h['name']})" for h in calc_res["excluded_holidays"])
                or "None"
            )
            # Check if any location holiday in this range fell on a weekend (not double-counted)
            weekend_set = set(calc_res["excluded_weekends"])
            weekend_hols = [
                f"{h['date']} ({h['name']})"
                for h in hol_res.get("holidays", [])
                if calc_res["start_date"] <= h["date"] <= calc_res["end_date"] and h["date"] in weekend_set
            ]
            weekend_hol_note = (
                f"\n- Holidays falling on a weekend (already excluded, not double-counted): {', '.join(weekend_hols)}"
                if weekend_hols
                else ""
            )
            period_label = entities.get("month_label") or f"{calc_res['start_date']} to {calc_res['end_date']}"
            msg = (
                f"Working-day & holiday breakdown for **{period_label}** "
                f"({calc_res['start_date']} to {calc_res['end_date']}, location: {location or 'All'}):\n"
                f"- Total calendar days: **{calc_res['total_calendar_days']}**\n"
                f"- Total weekdays (Mon–Fri): **{total_weekdays}**\n"
                f"- Excluded weekends: **{excluded_wknd_count}**\n"
                f"- Location-specific holidays (on weekdays): {excluded_hols}{weekend_hol_note}\n"
                f"- Actual working days: **{calc_res['working_days']}**"
            )

            response = self._build_response(
                message=msg,
                intent="leave_calculation",
                tool_results=tool_results,
                policy_references=policy_references,
                eligibility=None,
                requires_confirmation=False,
                request_status=None,
                actions_taken=actions_taken,
                memory=memory,
                execution_trace=state.execution_trace,
            )
            memory.add_turn("assistant", response["message"])
            return response

        # BRANCH E: Insufficient Balance Inquiry (direct shortfall question)
        if intent == "insufficient_balance":
            avail = entities["available_days_mentioned"]
            needed = entities["needed_days_mentioned"]
            rag_res = self.tools["search_leave_policy"](
                query="insufficient balance alternatives unpaid leave casual leave",
                context="insufficient balance",
            )
            tool_results["search_leave_policy"] = rag_res
            actions_taken.append("search_leave_policy")
            policy_references = rag_res.get("results", [])

            if avail is not None and needed is not None:
                shortfall = needed - avail
                msg = (
                    f"You have **{avail} day(s)** available and need **{needed} day(s)**, "
                    f"which leaves a shortfall of **{shortfall} day(s)**.\n\n"
                    f"Policy-supported alternatives (without inventing any extra leave entitlement):\n"
                    f"1. Apply for **{shortfall} day(s)** of Unpaid Leave (Leave Without Pay / LWP), subject to manager approval.\n"
                    f"2. Split your request: use your **{avail} available paid day(s)** first and cover the remaining **{shortfall} day(s)** with Unpaid Leave (LWP).\n"
                    f"3. Check if Casual Leave applies for short-term urgent days (up to 3 consecutive working days, if balance is available).\n"
                    f"4. Reschedule or shorten your leave to **{avail} working day(s)**."
                )
            else:
                msg = (
                    "If your leave balance is insufficient, you can apply for Unpaid Leave (LWP) for the shortfall, "
                    "split paid and unpaid leave, or adjust your dates to fit your available balance."
                )

            if policy_references:
                msg += f"\n\nPolicy Reference: `{policy_references[0]['source_reference']}`."

            response = self._build_response(
                message=msg,
                intent="insufficient_balance",
                tool_results=tool_results,
                policy_references=policy_references,
                eligibility=None,
                requires_confirmation=False,
                request_status=None,
                actions_taken=actions_taken,
                memory=memory,
                execution_trace=state.execution_trace,
            )
            memory.add_turn("assistant", response["message"])
            return response

        # Cancel pending confirmation
        if intent == "cancel_submission":
            memory.confirmation_status = "none"
            response = self._build_response(
                message="Understood — your leave request was not submitted. Let me know if you would like to change the dates or leave type.",
                intent="cancel_submission",
                tool_results=tool_results,
                policy_references=policy_references,
                eligibility=memory.last_eligibility,
                requires_confirmation=False,
                request_status="Cancelled",
                actions_taken=["Cancelled pending confirmation"],
                memory=memory,
            )
            memory.add_turn("assistant", response["message"])
            return response

        # Confirmation attempted without a valid checked pending request
        if intent == "confirm_without_pending":
            if memory.confirmation_status == "submitted":
                msg = (
                    "Your leave request has already been confirmed and **Approved**. "
                    "Let me know if you would like to start a new leave request."
                )
            else:
                msg = (
                    "I don't have a leave request awaiting confirmation yet. "
                    "Please provide your leave dates so I can check eligibility first."
                )
            state.add_trace("GuardrailAgent", "blocked", "no pending confirmation")
            response = self._build_response(
                message=msg,
                intent="confirm_without_pending",
                tool_results=tool_results,
                policy_references=[],
                eligibility=None,
                requires_confirmation=False,
                request_status=memory.confirmation_status if memory.confirmation_status == "submitted" else None,
                actions_taken=actions_taken,
                memory=memory,
                execution_trace=state.execution_trace,
            )
            memory.add_turn("assistant", response["message"])
            return response

        # Confirmation received -> save_leave_request(confirmation=True)
        if intent == "confirm_submission":
            if not (memory.employee_id and memory.leave_type and memory.start_date and memory.end_date):
                return self._finish_missing(
                    "I do not have a complete leave request in this session to submit. Please provide your Employee ID, leave type, and dates.",
                    "confirm_submission",
                    memory,
                    tool_results,
                    actions_taken,
                )

            save_res = self._node_submission_guard(state, memory)

            if not save_res["ok"]:
                return self._finish_invalid(save_res["error"], memory, tool_results, actions_taken)

            memory.confirmation_status = "submitted"
            bal_note = (
                f" Remaining {save_res['leave_type']} balance: **{save_res['remaining_balance']} day(s)**."
                if save_res.get("balance_deducted") and save_res.get("remaining_balance") is not None
                else " Your paid leave balance was not deducted."
            )
            msg = (
                f"Your **{save_res['leave_type']} Leave** request (`{save_res['request_id']}`) "
                f"from **{save_res['start_date']}** to **{save_res['end_date']}** "
                f"({save_res['working_days']} working day(s)) has been **Approved** by Leave AI.{bal_note}"
            )
            response = self._build_response(
                message=msg,
                intent="confirm_submission",
                tool_results=tool_results,
                policy_references=policy_references,
                eligibility=memory.last_eligibility,
                requires_confirmation=False,
                request_status=save_res.get("status", "Approved"),
                actions_taken=actions_taken,
                memory=memory,
                execution_trace=state.execution_trace,
            )
            memory.add_turn("assistant", response["message"])
            return response

        # BRANCH D / F / E: Leave Application or Submit Request
        # Check for missing information first (never re-ask what is already in memory)
        missing: list[str] = []
        if not memory.employee_id:
            missing.append("Employee ID (e.g., E1042)")
        if not memory.leave_type:
            missing.append("leave type (Annual, Sick, Casual, Parental, or Unpaid)")
        if not memory.start_date:
            missing.append("start date")
        elif not memory.end_date:
            if memory.requested_duration and memory.requested_duration > 1:
                if not memory.duration_unit:
                    clarify_msg = (
                        f"You requested **{memory.requested_duration} days** of **{memory.leave_type} Leave** "
                        f"starting **{memory.start_date}**. Should those {memory.requested_duration} days be counted as "
                        "**working days** (excluding weekends and holidays) or **calendar days**?"
                    )
                    return self._finish_missing(
                        clarify_msg, intent, memory, tool_results, actions_taken, execution_trace=state.execution_trace
                    )
                # Compute end_date deterministically using employee location holidays
                bal_lookup = self.tools["get_leave_balance"](employee_id=memory.employee_id, leave_type=memory.leave_type)
                if not bal_lookup["ok"]:
                    return self._finish_invalid(bal_lookup["error"], memory, tool_results, actions_taken)
                hol_lookup = self.tools["get_holidays"](location=bal_lookup["location"])
                computed_end = self._compute_end_date_from_duration(
                    start_date_iso=memory.start_date,
                    duration=memory.requested_duration,
                    unit=memory.duration_unit,
                    holidays=hol_lookup.get("holidays", []),
                )
                memory.update_dates(memory.start_date, computed_end)
            else:
                missing.append("end date")

        if missing:
            if missing == ["start date"] and memory.leave_type and memory.requested_duration:
                lt_lower = memory.leave_type.lower()
                msg = (
                    f"I can help you with your **{memory.requested_duration}-day {lt_lower} leave** request. "
                    "What date would you like your leave to start?"
                )
            elif set(missing) <= {"start date", "end date"} and memory.leave_type:
                lt_lower = memory.leave_type.lower()
                msg = (
                    f"I can help you with a {lt_lower} leave request. "
                    "What date would you like your leave to start, and when do you expect to return?"
                )
            else:
                msg = "To process your leave request, please provide: " + ", ".join(missing) + "."
            return self._finish_missing(msg, intent, memory, tool_results, actions_taken, execution_trace=state.execution_trace)

        # Full workflow: RAG policy -> Balance -> Holidays -> Date Calc -> Eligibility
        policy_query = f"{memory.leave_type} leave policy rules notice period"
        rag_res = self._node_retrieve_and_grade(state, query=policy_query, context=memory.leave_type)
        policy_references = state.policy_references

        bal_res = self.tools["get_leave_balance"](
            employee_id=memory.employee_id,
            leave_type=memory.leave_type,
        )
        tool_results["get_leave_balance"] = bal_res
        actions_taken.append("get_leave_balance")
        if not bal_res["ok"]:
            return self._finish_invalid(bal_res["error"], memory, tool_results, actions_taken)

        memory.update_employee(
            bal_res["employee_id"],
            employee_name=bal_res["employee_name"],
            location=bal_res["location"],
        )

        hol_res = self.tools["get_holidays"](location=bal_res["location"])
        tool_results["get_holidays"] = hol_res
        actions_taken.append("get_holidays")

        calc_res = self.tools["calculate_leave_days"](
            start_date=memory.start_date,
            end_date=memory.end_date,
            holidays=hol_res.get("holidays", []),
        )
        tool_results["calculate_leave_days"] = calc_res
        actions_taken.append("calculate_leave_days")
        if not calc_res["ok"]:
            return self._finish_invalid(calc_res["error"], memory, tool_results, actions_taken)

        memory.last_calculation = calc_res

        elig_res = self.tools["check_leave_eligibility"](
            employee_id=memory.employee_id,
            leave_type=memory.leave_type,
            start_date=memory.start_date,
            end_date=memory.end_date,
        )
        tool_results["check_leave_eligibility"] = elig_res
        actions_taken.append("check_leave_eligibility")
        memory.last_eligibility = elig_res
        eligibility_result = elig_res
        state.add_trace(
            "EligibilityAgent",
            "eligible" if elig_res["eligible"] else elig_res.get("reason_code", "ineligible"),
            f"working_days={elig_res.get('requested_working_days', 0)}",
        )

        # Insufficient balance branch
        if not elig_res["eligible"] and elig_res.get("reason_code") == "insufficient_balance":
            state.add_trace("AdvisoryAgent", "alternatives", f"shortfall={elig_res.get('shortfall', 0)} day(s)")
            memory.confirmation_status = "none"
            alts = "\n".join(f"- {a}" for a in elig_res.get("alternatives", []))
            ref_str = (
                f"`{policy_references[0]['source_reference']}`"
                if policy_references
                else "`leave_policy.md > 5. Insufficient Balance and Leave Alternatives`"
            )
            msg = (
                f"{elig_res['reason']}\n\n"
                f"Policy-supported alternatives:\n{alts}\n\n"
                f"Policy Reference: {ref_str}"
            )
            response = self._build_response(
                message=msg,
                intent="insufficient_balance",
                tool_results=tool_results,
                policy_references=policy_references,
                eligibility=elig_res,
                requires_confirmation=False,
                request_status="Ineligible",
                actions_taken=actions_taken,
                memory=memory,
                execution_trace=state.execution_trace,
            )
            memory.add_turn("assistant", response["message"])
            return response

        # Other ineligibility (e.g., notice period, 0 working days)
        if not elig_res["eligible"]:
            memory.confirmation_status = "none"
            return self._finish_invalid(elig_res["reason"], memory, tool_results, actions_taken, eligibility=elig_res)

        # Eligible! Guard against 1-day mismatch if requested_duration > 1
        if memory.requested_duration and memory.requested_duration > 1 and calc_res["start_date"] == calc_res["end_date"]:
            return self._finish_invalid(
                f"Date range ({calc_res['start_date']}) does not match your requested {memory.requested_duration}-day duration. Please provide a valid start date.",
                memory,
                tool_results,
                actions_taken,
            )

        # Eligible! Ask for explicit confirmation before saving (never auto-save)
        state.add_trace("AdvisoryAgent", "awaiting_confirmation", "requested explicit confirmation")
        memory.confirmation_status = "pending"
        requires_confirmation = True
        excluded_hols = (
            ", ".join(f"{h['date']} ({h['name']})" for h in calc_res["excluded_holidays"])
            or "None"
        )
        ref_str = f"`{policy_references[0]['source_reference']}`" if policy_references else "Company Leave Policy"
        sick_cert_note = (
            "\n- Policy Note: For Sick Leave exceeding 3 consecutive working days, HR may request a general fitness-to-work or medical certificate (detailed medical history is not required)."
            if memory.leave_type == "Sick" and calc_res["working_days"] > 3
            else ""
        )
        msg = (
            f"You are **eligible** for **{memory.leave_type} Leave** ({bal_res['employee_name']}, `{bal_res['employee_id']}`, {bal_res['location']}):\n"
            f"- Dates: **{calc_res['start_date']}** to **{calc_res['end_date']}**\n"
            f"- Working days required: **{calc_res['working_days']}** (Total calendar days: {calc_res['total_calendar_days']}, "
            f"Excluded weekends: {len(calc_res['excluded_weekends'])}, Excluded holidays: {excluded_hols})\n"
            f"- Available {memory.leave_type} balance: **{bal_res['available_balance']} day(s)**\n"
            f"- Policy Reference: {ref_str}{sick_cert_note}\n\n"
            f"Please reply **\"Confirm\"** or **\"Yes\"** to approve and record this leave request."
        )

        response = self._build_response(
            message=msg,
            intent="leave_application",
            tool_results=tool_results,
            policy_references=policy_references,
            eligibility=elig_res,
            requires_confirmation=True,
            request_status="Awaiting Confirmation",
            actions_taken=actions_taken,
            memory=memory,
            execution_trace=state.execution_trace,
        )
        memory.add_turn("assistant", response["message"])
        return response

    def _finish_missing(
        self,
        msg: str,
        intent: str,
        memory: SessionMemory,
        tool_results: dict[str, Any],
        actions_taken: list[str],
        execution_trace: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        memory.pending_intent = intent
        actions_taken.append("Requested missing information")
        trace = list(execution_trace or [])
        trace.append({"node": "SlotFillingAgent", "status": "needs_input", "summary": "requested missing fields"})
        response = self._build_response(
            message=msg,
            intent="missing_information",
            tool_results=tool_results,
            policy_references=[],
            eligibility=None,
            requires_confirmation=False,
            request_status=None,
            actions_taken=actions_taken,
            memory=memory,
            execution_trace=trace,
        )
        memory.add_turn("assistant", response["message"])
        return response

    def _finish_invalid(
        self,
        error_msg: str,
        memory: SessionMemory,
        tool_results: dict[str, Any],
        actions_taken: list[str],
        eligibility: dict[str, Any] | None = None,
        execution_trace: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        actions_taken.append("Rejected invalid or ineligible request")
        trace = list(execution_trace or [])
        trace.append({"node": "GuardrailAgent", "status": "rejected", "summary": error_msg[:80]})
        response = self._build_response(
            message=error_msg,
            intent="invalid_request",
            tool_results=tool_results,
            policy_references=[],
            eligibility=eligibility,
            requires_confirmation=False,
            request_status="Rejected",
            actions_taken=actions_taken,
            memory=memory,
            execution_trace=trace,
        )
        memory.add_turn("assistant", response["message"])
        return response

    def _build_response(
        self,
        message: str,
        intent: str,
        tool_results: dict[str, Any],
        policy_references: list[dict[str, Any]],
        eligibility: dict[str, Any] | None,
        requires_confirmation: bool,
        request_status: str | None,
        actions_taken: list[str],
        memory: SessionMemory,
        execution_trace: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        if intent != "missing_information":
            memory.pending_intent = None
        return {
            "session_id": memory.session_id,
            "message": message,
            "intent": intent,
            "provider_mode": self.provider.mode_name,
            "actions_taken": actions_taken,
            "execution_trace": execution_trace or [],
            "tool_results": tool_results,
            "policy_references": policy_references,
            "eligibility": eligibility,
            "requires_confirmation": requires_confirmation,
            "request_status": request_status,
            "memory": memory.to_dict(),
        }
