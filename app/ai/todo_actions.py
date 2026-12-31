from __future__ import annotations

import json
import uuid
from typing import Any

from pydantic import ValidationError

from app.core.mcp_adapter_utils import InvalidToolArgumentsError, invalid_input

from .schemas import MAX_TODOS, TODO_OPERANDS, TodoAction, TodoStatus, WriteTodosInput


def _as_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if hasattr(value, "model_dump"):
        dumped = value.model_dump()
        return dumped if isinstance(dumped, dict) else {}
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _normalize_action(action: Any) -> str:
    if hasattr(action, "value"):
        return str(action.value).strip().lower()
    if isinstance(action, str):
        return action.strip().lower()
    return str(action or "").strip().lower()


def coerce_todo_item(raw_todo: Any, *, fallback_order: int) -> dict[str, Any]:
    if hasattr(raw_todo, "model_dump"):
        todo = raw_todo.model_dump()
    elif isinstance(raw_todo, dict):
        todo = dict(raw_todo)
    else:
        todo = {"description": str(raw_todo)}

    todo_id = todo.get("id")
    todo["id"] = str(todo_id) if todo_id else str(uuid.uuid4())

    status = todo.get("status", TodoStatus.PENDING)
    status_value = status.value if hasattr(status, "value") else str(status)
    todo["status"] = status_value or TodoStatus.PENDING.value

    order = todo.get("order", fallback_order)
    try:
        todo["order"] = int(order)
    except (TypeError, ValueError):
        todo["order"] = fallback_order

    if "description" in todo and todo["description"] is not None:
        todo["description"] = str(todo["description"])
    else:
        todo["description"] = ""

    return todo


def _status_value(raw_status: Any) -> str:
    return raw_status.value if hasattr(raw_status, "value") else str(raw_status)


def find_active_or_next_task(todos: list[dict[str, Any]], start_index: int = 0) -> int | None:
    for preferred_status in (TodoStatus.IN_PROGRESS.value, TodoStatus.PENDING.value):
        for i in range(start_index, len(todos)):
            status = _status_value(todos[i].get("status", TodoStatus.PENDING.value))
            if status == preferred_status:
                return i
    return None


def _position(todos: list[dict[str, Any]], todo_id: Any) -> int:
    for position, todo in enumerate(todos):
        if str(todo.get("id")) == str(todo_id).strip():
            return position
    raise InvalidToolArgumentsError("That id is not in the plan. Use an id the plan lists.")


def _read_request(tool_args: Any, todos: list[dict[str, Any]]) -> WriteTodosInput:
    """The call as its schema reads it, or the refusal the model is told.

    Only the field the action works on is judged: models fill the others with
    empty values. What an item may leave out is filled in first.
    """
    args = _as_dict(tool_args)
    action = _normalize_action(args.get("action"))
    request: dict[str, Any] = {"action": action}
    operand = TODO_OPERANDS.get(action)  # type: ignore[call-overload]  # a str enum's own value
    if operand and (value := args.get(operand)):
        if action == TodoAction.UPDATE_TODO:
            given = {key: item for key, item in _as_dict(value).items() if item is not None}
            if not given.get("id"):
                raise InvalidToolArgumentsError("todo.id: is required for update_todo")
            value = {**todos[_position(todos, given["id"])], **given}
        if operand == "todo":
            value = coerce_todo_item(value, fallback_order=len(todos))
        elif isinstance(value, list):
            value = [
                coerce_todo_item(item, fallback_order=position)
                for position, item in enumerate(value)
            ]
        request[operand] = value
    elif operand == "todos":
        request[operand] = value
    try:
        return WriteTodosInput.model_validate(request)
    except ValidationError as exc:
        raise invalid_input(exc) from None


def _make_only_active(todos: list[dict[str, Any]], position: int) -> None:
    for other, todo in enumerate(todos):
        if other != position and _status_value(todo.get("status")) == TodoStatus.IN_PROGRESS.value:
            todo["status"] = TodoStatus.PENDING.value


def _set(todos, index, request):
    todos = [todo.model_dump(mode="json") for todo in request.todos]
    return todos, find_active_or_next_task(todos), f"Set {len(todos)} todos in the plan."


def _add(todos, index, request):
    added = request.todo.model_dump(mode="json")
    if any(str(todo.get("id")) == added["id"] for todo in todos):
        raise InvalidToolArgumentsError("todo.id: is already in the plan. Use update_todo.")
    if len(todos) >= MAX_TODOS:
        raise InvalidToolArgumentsError(
            f"A plan holds at most {MAX_TODOS} todos. Nothing was added; remove or merge one first."
        )
    return [*todos, added], index, f"Added todo: {added['description']}"


def _update(todos, index, request):
    position = _position(todos, request.todo.id)
    todos[position].update(request.todo.model_dump(mode="json"))
    if request.todo.status is TodoStatus.IN_PROGRESS:
        _make_only_active(todos, position)
        index = position
    return todos, index, f"Updated todo: {request.todo.id}"


def _complete(todos, index, request):
    position = _position(todos, request.todo_id)
    todos[position]["status"] = TodoStatus.COMPLETED.value
    if position == index:
        index = find_active_or_next_task(todos, position)
    return todos, index, f"Completed todo: {todos[position].get('description', request.todo_id)}"


def _start(todos, index, request):
    position = _position(todos, request.todo_id)
    _make_only_active(todos, position)
    todos[position]["status"] = TodoStatus.IN_PROGRESS.value
    return todos, position, f"Started todo: {todos[position].get('description', request.todo_id)}"


def _remove(todos, index, request):
    position = _position(todos, request.todo_id)
    todos.pop(position)
    if index is not None and position < index:
        index -= 1
    elif position == index:
        index = find_active_or_next_task(todos, max(0, position - 1))
    return todos, index, f"Removed todo: {request.todo_id}"


_ACTIONS = {
    TodoAction.SET_TODOS: _set,
    TodoAction.ADD_TODO: _add,
    TodoAction.UPDATE_TODO: _update,
    TodoAction.COMPLETE_TODO: _complete,
    TodoAction.START_TODO: _start,
    TodoAction.REMOVE_TODO: _remove,
}


def apply_write_todos_action(
    *,
    todos: list[dict[str, Any]],
    current_task_index: int | None,
    tool_args: Any,
) -> tuple[list[dict[str, Any]], int | None, str, str]:
    """Apply one ``write_todos`` call to a copy of ``todos``.

    Returns ``(todos, current_task_index, result_message, action)``. Raises
    :class:`InvalidToolArgumentsError` when the call cannot be applied as asked;
    ``todos`` is never changed.
    """
    request = _read_request(tool_args, todos)
    changed, index, message = _ACTIONS[request.action](
        [dict(todo) for todo in todos], current_task_index, request
    )
    return changed, index, message, request.action.value
