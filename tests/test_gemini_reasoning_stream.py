"""Gemini's native thought summaries reach the canonical stream."""

from __future__ import annotations

from langchain_core.language_models._compat_bridge import chunks_to_events
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk

from app.ai.gemini_content import normalize_gemini_reasoning_blocks
from app.services.event_streaming.langchain_v3 import V3ProtocolTranslator


def _protocol_events(contents):
    chunks = (
        ChatGenerationChunk(
            message=AIMessageChunk(content=normalize_gemini_reasoning_blocks(content))
        )
        for content in contents
    )
    return list(chunks_to_events(chunks))


def _canonical(raw_events):
    translator = V3ProtocolTranslator()
    events = []
    for raw in raw_events:
        envelope = {
            "type": "event",
            "method": "messages",
            "params": {"data": [raw, {"langgraph_node": "chat_agent"}], "namespace": []},
        }
        events.extend(translator.translate(envelope))
    return events


class TestNormalizeGeminiReasoningBlocks:
    def test_thinking_block_becomes_standard_reasoning_block(self):
        content = [{"type": "thinking", "thinking": "step one"}]
        assert normalize_gemini_reasoning_blocks(content) == [
            {"type": "reasoning", "reasoning": "step one"}
        ]

    def test_thought_signature_is_preserved_under_extras(self):
        """langchain-google-genai reads a reasoning block's signature from extras."""
        content = [{"type": "thinking", "thinking": "s", "signature": "YWJj"}]
        assert normalize_gemini_reasoning_blocks(content) == [
            {"type": "reasoning", "reasoning": "s", "extras": {"signature": "YWJj"}}
        ]

    def test_text_and_tool_blocks_are_untouched(self):
        content = [
            {"type": "text", "text": "answer"},
            {"type": "tool_call_chunk", "id": "c1", "name": "t", "args": "{}"},
        ]
        assert normalize_gemini_reasoning_blocks(content) == content

    def test_plain_string_content_is_untouched(self):
        assert normalize_gemini_reasoning_blocks("hello") == "hello"

    def test_already_standard_reasoning_block_is_untouched(self):
        content = [{"type": "reasoning", "reasoning": "x"}]
        assert normalize_gemini_reasoning_blocks(content) == content

    def test_empty_thinking_block_is_dropped(self):
        assert normalize_gemini_reasoning_blocks([{"type": "thinking", "thinking": ""}]) == []


def test_native_gemini_thinking_streams_incrementally_and_preserves_the_signature():
    raw_events = _protocol_events(
        [
            [{"type": "thinking", "thinking": "part A ", "index": 0, "signature": "YWJj"}],
            [{"type": "thinking", "thinking": "part B", "index": 0}],
            [{"type": "text", "text": "Answer!", "index": 1}],
        ]
    )
    events = _canonical(raw_events)

    assert [e.data["text"] for e in events if e.type == "reasoning_delta"] == ["part A ", "part B"]
    assert [e.data["text"] for e in events if e.type == "message_delta"] == ["Answer!"]
    reasoning_finish = next(
        e["content"]
        for e in raw_events
        if e["event"] == "content-block-finish" and e["content"]["type"] == "reasoning"
    )
    assert reasoning_finish["extras"]["signature"] == "YWJj"


def test_openai_reasoning_blocks_still_stream():
    events = _canonical(_protocol_events([[{"type": "reasoning", "reasoning": "summary"}]]))
    assert [e.data["text"] for e in events if e.type == "reasoning_delta"] == ["summary"]


def test_non_standard_finish_block_yields_reasoning_delta():
    events = _canonical(
        [
            {
                "event": "content-block-finish",
                "index": 0,
                "content": {
                    "type": "non_standard",
                    "value": {"type": "thinking", "thinking": "recovered"},
                },
            }
        ]
    )
    assert [(e.type, e.data["text"]) for e in events] == [("reasoning_delta", "recovered")]
