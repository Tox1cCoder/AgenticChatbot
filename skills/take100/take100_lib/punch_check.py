"""
punch_check.py — compare a timesheet about to be filed with the day's real punches.

The timesheet window comes from the filed applications, so a day whose overtime or late
leave was never filed — or whose punches have not reached the attendance panel yet —
would silently be filed as 08:00-17:00. These checks refuse such a past day before
anything is sent. Today is the exception for the end of the day: the user may file it
before leaving, so a missing check-out today means 17:00 (or the filed OT). A time the
caller states (time_in/time_out, i.e. the user said it) is not second-guessed.
"""

from collections.abc import Callable
from datetime import date

import requests

from take100_lib import take100_applications
from take100_lib.take100_api import DEFAULT_TIME_OUT, to_minutes

PunchFetcher = Callable[[list[str]], dict[str, dict]]


def _end_problem(day: str, record: dict | None, status: dict | None, today: str) -> str | None:
    if status and status.get("is_overtime"):
        return None
    if day == today and (record is None or not record.get("checkOut")):
        # The user may file today before leaving; the day then ends at 17:00 (or the
        # filed OT), and a later departure is theirs to report.
        return None
    if record is None or not record.get("checkOut"):
        missing = "no punches" if record is None else "a check-in but no check-out"
        return (
            f"The attendance panel has {missing} for {day} (it may not have synced yet). "
            f"Do not assume {DEFAULT_TIME_OUT}: ask the user when they finished, file their "
            f"OT application if they stayed late, or pass the time_out they state."
        )
    ot_end = take100_applications.overtime_end(record["checkOut"])
    if ot_end:
        return (
            f"Check-out {record['checkOut'][:5]} on {day} means OT {DEFAULT_TIME_OUT}-{ot_end}, "
            f"but no OT application is filed. File it first (file-applications), then the "
            f"timesheet."
        )
    return None


def _start_problem(day: str, record: dict | None, status: dict | None) -> str | None:
    if record is None or not record.get("checkIn") or (status and status.get("is_late")):
        return None
    late_end = take100_applications.late_leave_end(record["checkIn"])
    if late_end and to_minutes(late_end) < to_minutes(DEFAULT_TIME_OUT):
        return (
            f"Check-in {record['checkIn'][:5]} on {day} is late and no late leave is filed. "
            f"File the hour-leave 08:00-{late_end} first, or pass the time_in the user states."
        )
    return None


def punch_problems(
    days: list[dict], fetch: PunchFetcher, today: str | None = None
) -> dict[str, list[str]]:
    """
    Problems per date for ``days`` = [{"date", "time_in", "time_out", "status"}], where
    time_in/time_out are the caller's explicit times (None when derived) and status is
    take100's day summary (None when not looked up). ``today`` defaults to the system date.
    """
    today = today or date.today().isoformat()
    to_check = [day for day in days if not (day["time_in"] and day["time_out"])]
    if not to_check:
        return {}
    try:
        punches = fetch([day["date"] for day in to_check])
    except (RuntimeError, requests.RequestException) as exc:
        reason = (
            f"Punches could not be checked ({exc}). Run attendance.py first; if the panel "
            f"is unreachable, ask the user for the day's times and pass time_in and time_out."
        )
        return {day["date"]: [reason] for day in to_check}

    problems: dict[str, list[str]] = {}
    for day in to_check:
        record = punches.get(day["date"])
        found = []
        if not day["time_out"]:
            found.append(_end_problem(day["date"], record, day["status"], today))
        if not day["time_in"]:
            found.append(_start_problem(day["date"], record, day["status"]))
        found = [problem for problem in found if problem]
        if found:
            problems[day["date"]] = found
    return problems


def live_fetcher(client) -> PunchFetcher:
    """Fetch punches for the take100 account's own employee code."""
    from take100_lib import attendance_api

    def fetch(dates: list[str]) -> dict[str, dict]:
        employee = client.get_employee_code()
        if not employee:
            raise RuntimeError("the employee code could not be read from take100")
        return attendance_api.fetch_punches(dates, employee)

    return fetch
