"""
task_list.py — the user's stock task descriptions (``tasks.txt`` in the skill folder).

OT reasons and timesheet entries that arrive without a description get one from this
list. The pick is seeded by the date and slot, so a dry run and the real run that
follows it file the same text.
"""

import random
from pathlib import Path

TASKS_FILE = Path(__file__).resolve().parent.parent / "tasks.txt"


def load_tasks(path: Path = TASKS_FILE) -> list[str]:
    """Non-empty, non-comment lines of the task file."""
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError as exc:
        raise RuntimeError(f"Cannot read the task list {path}: {exc}") from exc
    tasks = [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]
    if not tasks:
        raise RuntimeError(f"The task list {path} has no tasks; add one per line.")
    return tasks


def pick_task(day: str, slot: int = 0, tasks: list[str] | None = None) -> str:
    """A task for ``day`` (YYYY-MM-DD); different slots of one day get different tasks."""
    pool = tasks if tasks is not None else load_tasks()
    order = random.Random(day).sample(pool, len(pool))
    return order[slot % len(order)]
