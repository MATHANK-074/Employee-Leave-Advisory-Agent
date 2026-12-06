"""Session conversation memory for the Employee Leave Advisory Agent."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SessionMemory:
    """Stores per-session employee context, calculations, eligibility, and confirmation state."""

    session_id: str
    employee_id: str | None = None
    employee_name: str | None = None
    location: str | None = None
    leave_type: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    requested_duration: int | None = None
    duration_unit: str | None = None  # working_days | calendar_days | None
    reason: str | None = None
    last_calculation: dict[str, Any] | None = None
    last_eligibility: dict[str, Any] | None = None
    confirmation_status: str = "none"  # none | pending | confirmed | submitted
    pending_intent: str | None = None
    history: list[dict[str, str]] = field(default_factory=list)

    @property
    def requested_dates(self) -> dict[str, str] | None:
        if self.start_date and self.end_date:
            return {"start_date": self.start_date, "end_date": self.end_date}
        return None

    def invalidate_calculations(self) -> None:
        """Clear cached calculation, eligibility, and confirmation state."""
        self.last_calculation = None
        self.last_eligibility = None
        if self.confirmation_status != "none":
            self.confirmation_status = "none"

    def update_employee(
        self,
        employee_id: str,
        employee_name: str | None = None,
        location: str | None = None,
    ) -> None:
        emp_upper = employee_id.strip().upper()
        if self.employee_id != emp_upper:
            self.employee_id = emp_upper
            self.employee_name = employee_name
            self.location = location
            self.invalidate_calculations()
        else:
            if employee_name:
                self.employee_name = employee_name
            if location:
                self.location = location

    def update_leave_type(self, leave_type: str | None) -> bool:
        """Update leave_type and invalidate stale results if it changed. Returns True if changed."""
        if leave_type and leave_type != self.leave_type:
            self.leave_type = leave_type
            self.invalidate_calculations()
            return True
        return False

    def update_dates(self, start_date: str | None, end_date: str | None) -> bool:
        """Update requested dates and invalidate stale results if they changed. Returns True if changed."""
        if not start_date and not end_date:
            return False
        new_start = start_date or self.start_date
        new_end = end_date
        if new_start != self.start_date or new_end != self.end_date:
            self.start_date = new_start
            self.end_date = new_end
            self.invalidate_calculations()
            return True
        return False

    def update_duration(self, duration: int | None, unit: str | None = None) -> bool:
        """Update requested leave duration and invalidate stale results/end_date if changed."""
        changed = False
        if duration is not None and duration != self.requested_duration:
            self.requested_duration = duration
            changed = True
        if unit is not None and unit != self.duration_unit:
            self.duration_unit = unit
            changed = True
        if changed:
            if self.requested_duration and self.requested_duration > 1 and self.start_date:
                self.end_date = None
            self.invalidate_calculations()
        return changed

    def add_turn(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content})

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "employee_id": self.employee_id,
            "employee_name": self.employee_name,
            "location": self.location,
            "leave_type": self.leave_type,
            "requested_dates": self.requested_dates,
            "requested_duration": self.requested_duration,
            "duration_unit": self.duration_unit,
            "reason": self.reason,
            "last_calculation": self.last_calculation,
            "last_eligibility": self.last_eligibility,
            "confirmation_status": self.confirmation_status,
        }


class MemoryStore:
    """Thread-safe in-memory store for SessionMemory instances."""

    def __init__(self) -> None:
        self._sessions: dict[str, SessionMemory] = {}
        self._lock = threading.Lock()

    def get_or_create(self, session_id: str) -> SessionMemory:
        sid = session_id.strip() or "default"
        with self._lock:
            if sid not in self._sessions:
                self._sessions[sid] = SessionMemory(session_id=sid)
            return self._sessions[sid]

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)


_default_memory_store = MemoryStore()


def get_memory_store() -> MemoryStore:
    """Return the global session memory store."""
    return _default_memory_store
