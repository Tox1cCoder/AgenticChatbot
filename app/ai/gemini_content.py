"""Gemini's LangChain model with tool execution owned by the application."""

from typing import Any

from google.genai import types
from langchain_google_genai import ChatGoogleGenerativeAI


class GeminiChatModel(ChatGoogleGenerativeAI):
    """Default SDK automatic function calling to off on each request."""

    def _prepare_request(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        # The provider adapter reads this configuration at request time.
        kwargs.setdefault(
            "automatic_function_calling",
            types.AutomaticFunctionCallingConfig(disable=True),
        )
        return super()._prepare_request(*args, **kwargs)
