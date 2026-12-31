from __future__ import annotations

from langchain_core.tools import ToolException, tool

from .schemas import TodoAction, TodoItem, WriteTodosInput


def create_write_todos_tool():
    """
    Expose the write_todos schema to the LLM.
    """

    @tool(args_schema=WriteTodosInput)
    def write_todos(
        action: TodoAction,
        todos: list[TodoItem] | None = None,
        todo: TodoItem | None = None,
        todo_id: str | None = None,
        reason: str | None = None,
    ) -> str:
        # The Planning graph applies the call to the plan it holds.
        raise ToolException("write_todos runs only inside planning. The plan was not changed.")

    return write_todos
