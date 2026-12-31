"""One ``write_todos`` call either changes the plan as asked, or changes nothing."""

from __future__ import annotations

import copy
import json

import pytest

from app.ai.planning_tools import create_write_todos_tool
from app.ai.schemas import MAX_TODOS, WriteTodosInput
from app.ai.todo_actions import apply_write_todos_action
from app.core.mcp_adapter_utils import InvalidToolArgumentsError


def _todo(todo_id: str, status: str = "pending", order: int = 0, **extra) -> dict:
    return {"id": todo_id, "description": f"Do {todo_id}", "status": status, "order": order} | extra


def _plan() -> list[dict]:
    return [_todo("a", "in_progress"), _todo("b", order=1), _todo("c", order=2)]


def _apply(args, todos=None, index=0):
    return apply_write_todos_action(
        todos=_plan() if todos is None else todos, current_task_index=index, tool_args=args
    )


@pytest.mark.parametrize(
    ("args", "said"),
    [
        ({}, "action"),
        ({"action": "rename_todo"}, "action"),
        ({"action": "set_todos"}, "todos is required"),
        ({"action": "set_todos", "todos": None}, "todos is required"),
        ({"action": "set_todos", "todos": "a, b"}, "todos"),
        ({"action": "set_todos", "todos": [{"id": "a", "order": 0}]}, "todos.0.description"),
        ({"action": "set_todos", "todos": [_todo("a"), _todo("a")]}, "id must be unique"),
        ({"action": "add_todo"}, "todo is required"),
        ({"action": "add_todo", "todo": _todo("b")}, "already in the plan"),
        ({"action": "add_todo", "todo": _todo("d", "someday")}, "todo.status"),
        ({"action": "update_todo", "todo": {"description": "x"}}, "todo.id"),
        ({"action": "update_todo", "todo": _todo("z")}, "not in the plan"),
        ({"action": "start_todo"}, "todo_id is required"),
        ({"action": "start_todo", "todo_id": "z"}, "not in the plan"),
        ({"action": "complete_todo", "todo_id": " "}, "todo_id is required"),
        ({"action": "complete_todo", "todo_id": "z"}, "not in the plan"),
        ({"action": "remove_todo", "todo_id": "z"}, "not in the plan"),
    ],
)
def test_a_refused_call_says_why_and_leaves_the_plan_alone(args, said):
    todos = _plan()
    before = copy.deepcopy(todos)

    with pytest.raises(InvalidToolArgumentsError) as refused:
        _apply(args, todos)

    assert said in str(refused.value)
    assert todos == before


def test_a_full_plan_refuses_one_more_and_keeps_every_item():
    todos = [_todo(str(number), order=number) for number in range(MAX_TODOS)]
    before = copy.deepcopy(todos)

    with pytest.raises(InvalidToolArgumentsError, match=f"at most {MAX_TODOS}"):
        _apply({"action": "add_todo", "todo": _todo("one more")}, todos)

    assert todos == before


def test_a_plan_over_the_limit_is_refused():
    with pytest.raises(InvalidToolArgumentsError, match="todos"):
        _apply({"action": "set_todos", "todos": [_todo(str(n)) for n in range(MAX_TODOS + 1)]})


def test_an_explicit_empty_list_clears_the_plan():
    todos, index, _, action = _apply({"action": "set_todos", "todos": []})

    assert (todos, index, action) == ([], None, "set_todos")


def test_an_applied_call_does_not_change_the_plan_it_was_given():
    todos = _plan()
    before = copy.deepcopy(todos)

    changed, index, _, _ = _apply({"action": "start_todo", "todo_id": "b"}, todos)

    assert [todo["status"] for todo in changed] == ["pending", "in_progress", "pending"]
    assert index == 1
    assert todos == before


def test_an_update_keeps_what_it_does_not_mention():
    todos = [_todo("a", "in_progress", result="found it")]

    changed, _, _, _ = _apply(
        {"action": "update_todo", "todo": {"id": "a", "status": "completed", "description": None}},
        todos,
    )

    assert changed == [_todo("a", "completed", result="found it")]


def test_what_a_model_leaves_out_of_an_item_is_filled_in():
    todos, index, _, _ = _apply(
        {"action": "set_todos", "todos": [{"description": "First"}, {"description": "Second"}]}
    )

    assert [(todo["description"], todo["order"], todo["status"]) for todo in todos] == [
        ("First", 0, "pending"),
        ("Second", 1, "pending"),
    ]
    assert len({todo["id"] for todo in todos}) == 2
    assert index == 0


def test_fields_the_action_does_not_use_are_ignored():
    todos, _, _, _ = _apply(
        {"action": "complete_todo", "todo_id": "a", "todos": "", "todo": {"id": ""}}
    )

    assert todos[0]["status"] == "completed"


def test_a_refusal_does_not_repeat_what_was_sent():
    with pytest.raises(InvalidToolArgumentsError) as refused:
        _apply({"action": "add_todo", "todo": _todo("d", "sk-live-SECRET")})

    assert "SECRET" not in str(refused.value)


def test_the_result_can_be_stored_as_json():
    todos, _, _, _ = _apply({"action": "add_todo", "todo": _todo("d")})

    assert json.loads(json.dumps(todos)) == todos


def test_the_schema_states_what_each_action_needs():
    with pytest.raises(ValueError, match="todo_id is required"):
        WriteTodosInput(action="complete_todo")


def test_the_bound_tool_has_no_result_of_its_own():
    """Planning applies the call. A generic executor must not report it as done."""
    with pytest.raises(Exception, match="planning"):
        create_write_todos_tool().invoke({"action": "set_todos", "todos": []})
