"""Gemini's LangChain model with tool execution owned by the application."""

from typing import Any

from google.genai import types
from langchain_google_genai import ChatGoogleGenerativeAI


class GeminiChatModel(ChatGoogleGenerativeAI):
    """Default SDK automatic function calling to off on each request."""

    extra_high_thinking: bool = False

    def _prepare_request(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        # The provider adapter reads this configuration at request time.
        kwargs.setdefault(
            "automatic_function_calling",
            types.AutomaticFunctionCallingConfig(disable=True),
        )
        if self.extra_high_thinking:
            # GenerateContent accepts XHIGH on Gemini 4 Neon and Hydrogen. The
            # pinned SDK's ThinkingLevel enum still stops at HIGH. Use its
            # per-request body extension while retaining the SDK's transport.
            options = types.HttpOptions.model_validate(kwargs.get("http_options") or {})
            extra_body = dict(options.extra_body or {})
            generation = dict(extra_body.get("generationConfig") or {})
            thinking = dict(generation.get("thinkingConfig") or {})
            thinking["thinkingLevel"] = "XHIGH"
            generation["thinkingConfig"] = thinking
            extra_body["generationConfig"] = generation
            kwargs["http_options"] = options.model_copy(update={"extra_body": extra_body})
        return super()._prepare_request(*args, **kwargs)
