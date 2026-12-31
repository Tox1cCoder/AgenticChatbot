from __future__ import annotations

import json
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.ai.research_budget import ResearchBudget
from app.ai.schemas import AgentMessage, AgentResponse, AgentType, MessageRole
from app.ai.web_research.contracts import (
    ProviderImageCandidate,
    ProviderSource,
    ResearchRequest,
    ResearchScope,
)
from app.ai.web_research.grounding import GroundingParser
from app.ai.web_research.providers import ProviderResolver
from app.ai.web_research.service import WebResearchService
from app.core.config import settings
from app.core.response_constants import build_bot_metadata
from app.core.rich_response import ImageRichItem, validate_public_rich_item
from app.services.web_image_service import FetchedWebImage, WebImageRejected


class TextProvider:
    name = "text"
    health_key = "text:key"

    async def search(self, _request, *, query_index: int):
        return (
            ProviderSource(
                provider="text",
                url="https://source.test/article",
                rank=1,
                query_index=query_index,
            ),
        )


class ImageProvider:
    name = "images"
    health_key = "images:key"

    def __init__(self, urls: tuple[str, ...]) -> None:
        self.urls = urls

    async def search(self, _request):
        return tuple(
            ProviderImageCandidate(
                provider="images",
                image_url=url,
                source_url="https://source.test/article",
                rank=index,
            )
            for index, url in enumerate(self.urls, start=1)
        )


class ImageService:
    max_bytes = 10_000

    def __init__(self, fetched: dict[str, FetchedWebImage]) -> None:
        self.fetched = fetched
        self.records: dict[object, SimpleNamespace] = {}
        self.selected: list[object] = []
        self.released: list[object] = []

    async def fetch_url(self, url: str, *, provider: str, max_bytes: int | None = None):
        image = self.fetched[url]
        if max_bytes is not None and len(image.content) > max_bytes:
            raise WebImageRejected("size")
        return image

    async def register(self, **kwargs):
        record = SimpleNamespace(id=uuid4(), **kwargs)
        self.records[record.id] = record
        return record

    async def mark_selected(self, ids, **_scope):
        self.selected.extend(ids)

    async def release_references(self, ids, **_scope):
        self.released.extend(ids)


def _image(content: bytes) -> FetchedWebImage:
    return FetchedWebImage(content=content, media_type="image/png", width=640, height=360)


def _scope() -> ResearchScope:
    return ResearchScope(
        conversation_id=str(uuid4()),
        user_id=str(uuid4()),
        logical_turn_id=str(uuid4()),
    )


async def _session(
    contents: tuple[bytes, ...],
    *,
    max_model_bytes: int = 100_000,
    max_download_bytes: int = 100_000,
):
    urls = tuple(f"https://images.test/{index}.png" for index in range(len(contents)))
    image_service = ImageService(dict(zip(urls, map(_image, contents), strict=True)))
    service = WebResearchService(
        resolver=ProviderResolver(text=(TextProvider(),), images=(ImageProvider(urls),)),
        image_service=image_service,
        max_download_bytes=max_download_bytes,
        max_model_bytes=max_model_bytes,
        now=lambda: datetime(2026, 9, 15, tzinfo=UTC),
    )
    session = service.new_session(_scope(), ResearchBudget(), mode="quick")
    bundle = await session.search(
        ResearchRequest(
            query="release image",
            objective="find release image",
            mode="quick",
            visual_intent="comparison",
            image_query="release interface",
        )
    )
    return session, bundle, image_service


@pytest.mark.asyncio
async def test_validated_bytes_become_candidates_and_duplicate_digests_collapse() -> None:
    session, bundle, _service = await _session((b"same", b"same", b"different"))

    assert [image.candidate_id for image in bundle.images] == ["I1", "I2"]
    assert session.model_evidence_blocks()[1]["image_url"]["url"].startswith(
        "data:image/png;base64,"
    )


@pytest.mark.asyncio
async def test_prepared_web_image_satisfies_public_rich_contract() -> None:
    session, _bundle, _service = await _session((b"one",))
    item = session.prepared_images["I1"].rich_item

    validated = validate_public_rich_item(item)

    assert isinstance(validated, ImageRichItem)
    assert validated.alt_text
    assert str(validated.payload.source_url) == "https://source.test/article"
    assert validated.payload.url.startswith("/web-images/")


@pytest.mark.asyncio
async def test_selected_web_image_survives_grounding_and_metadata_finalization(
    monkeypatch,
) -> None:
    monkeypatch.setattr(settings, "inline_rich_response_enabled", True)
    session, _bundle, _service = await _session((b"one",))
    resolution = GroundingParser(session).resolve(
        "Current view [[source:S1]].\n\n[[image:I1]]"
    )
    response = AgentResponse(
        agent_type=AgentType.CHAT,
        agent_id="chat_agent",
        message=AgentMessage(role=MessageRole.ASSISTANT, content=resolution.text),
        metadata={
            "_rich_item_candidates": list(resolution.rich_items),
            "_inline_rich_response_v1": True,
        },
    )

    metadata = build_bot_metadata(response)

    assert "<!--rich:image:web:" in response.message.content
    assert len(metadata["rich_items"]) == 1
    item = metadata["rich_items"][0]
    assert item["payload"]["url"].startswith("/web-images/")
    assert item["payload"]["source_url"] == "https://source.test/article"
    assert item["alt_text"]
    assert metadata["rich_reference_warnings"] == []


@pytest.mark.asyncio
async def test_finish_preserves_authored_order_and_releases_unselected() -> None:
    session, _bundle, service = await _session((b"one", b"two", b"three"))

    result = await session.finish(("I2", "I1", "I2"))

    assert result.selected_candidate_ids == ("I2", "I1")
    assert service.selected == []
    assert service.released == [session.prepared_images["I3"].reference_id]


@pytest.mark.asyncio
async def test_all_prepared_candidates_supply_labels_and_pixels() -> None:
    session, _bundle, _service = await _session((b"one", b"two"))

    blocks = session.model_evidence_blocks()

    assert [block["type"] for block in blocks] == ["text", "image_url", "text", "image_url"]
    assert blocks[0]["text"].startswith("Image candidate I1")
    assert blocks[2]["text"].startswith("Image candidate I2")


@pytest.mark.asyncio
async def test_aggregate_model_byte_limit_rejects_later_candidates() -> None:
    _session_value, bundle, _service = await _session((b"1234", b"5678"), max_model_bytes=5)

    assert [image.candidate_id for image in bundle.images] == ["I1"]
    assert bundle.omitted_image_count == 1


@pytest.mark.asyncio
async def test_aggregate_download_limit_bounds_accepted_bytes() -> None:
    session, bundle, _service = await _session(
        (b"1234",) * 8,
        max_download_bytes=10,
    )

    assert session._downloaded_image_bytes <= 10
    assert sum(image.byte_size for image in bundle.images) <= 10


@pytest.mark.asyncio
async def test_abort_releases_all_pending_references() -> None:
    session, _bundle, service = await _session((b"one", b"two"))
    reference_ids = [prepared.reference_id for prepared in session.prepared_images.values()]

    await session.abort()

    assert service.released == reference_ids


@pytest.mark.asyncio
async def test_a_restored_session_gives_no_image_id_twice() -> None:
    """The transcript may name an image that was lost with its worker."""
    first, _bundle, _service = await _session((b"one", b"two"))
    saved = first.snapshot()
    later = first.service.new_session(first.scope, ResearchBudget(), mode="quick")
    later.restore(saved)

    bundle = await later.search(
        ResearchRequest(
            query="another image",
            objective="find another image",
            mode="quick",
            visual_intent="comparison",
            image_query="another interface",
        )
    )

    assert [image.candidate_id for image in bundle.images] == ["I3", "I4"]


# -- named targets through the real tool, evidence, grounding and publication --


class _TargetPipelineImages:
    """One valid candidate per target query; a missing key returns nothing."""

    name = "brave"
    health_key = "brave:pipeline"

    def __init__(self, supported: set[str]) -> None:
        self.supported = supported

    async def search(self, request):
        query = request.image_query
        if query not in self.supported:
            return ()
        slug = query.replace(" ", "-")
        return (
            ProviderImageCandidate(
                provider="brave",
                image_url=f"https://cdn.test/{slug}-800x600.png",
                source_url=f"https://pages.test/{slug}",
                title=f"Raw provider title for {query}",
                width=800,
                height=600,
                rank=1,
            ),
        )


class _PipelineClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds


PIPELINE_SUBJECTS = ("Leon", "Jill", "Claire", "Chris", "Ada", "Wesker")


def _pipeline_query(subject: str) -> str:
    return f"{subject} in-game portrait"


async def _run_target_pipeline(supported: set[str], selected: set[str], monkeypatch):
    from langchain_core.messages import HumanMessage

    from app.ai.tool_context import tool_execution_context
    from app.ai.web_research.model_context import inject_latest_web_evidence
    from app.ai.web_tools import create_web_search_tool
    from app.services.event_streaming.ai_sdk_projection import (
        project_ai_sdk_message_for_capability,
    )
    from tests.test_web_image_capacity_and_resolution import RecordingImageService

    monkeypatch.setattr(settings, "inline_rich_response_enabled", True)
    clock = _PipelineClock()
    image_service = RecordingImageService()
    service = WebResearchService(
        resolver=ProviderResolver(
            text=(TextProvider(),),
            images=(_TargetPipelineImages({_pipeline_query(s) for s in supported}),),
        ),
        image_service=image_service,
        now=lambda: datetime(2026, 11, 20, tzinfo=UTC),
        clock=clock,
        sleep=clock.sleep,
    )
    session = service.new_session(_scope(), ResearchBudget(), mode="quick")

    with tool_execution_context(web_research_session=session):
        raw = await create_web_search_tool().ainvoke(
            {
                "query": "Resident Evil iconic characters",
                "objective": "illustrate each character profile",
                "visual_intent": "gallery",
                "image_targets": [
                    {"label": subject, "query": _pipeline_query(subject)}
                    for subject in PIPELINE_SUBJECTS
                ],
            }
        )

    # What the model sees: labels that name a subject, each before its pixels.
    evidence = inject_latest_web_evidence([HumanMessage(content="q")], session)[-1]
    labels = [
        part["text"]
        for part in evidence.content[1:]
        if part["type"] == "text" and part["text"].startswith("Image candidate")
    ]
    by_subject: dict[str, tuple[str, str]] = {}
    for label in labels:
        head, _, rest = label.partition("\nRequested subject: ")
        candidate_id = head.split(";")[0].removeprefix("Image candidate ")
        source_id = head.split(";")[1].strip().removeprefix("source ")
        by_subject[rest.split(".")[0]] = (candidate_id, source_id)

    # The scripted answer a model would write from that evidence.
    sections = []
    for subject in PIPELINE_SUBJECTS:
        section = f"## {subject}\n{subject} profile [[source:S1]]."
        if subject in by_subject and subject in selected:
            candidate_id, source_id = by_subject[subject]
            section += f"\n\n[[image:{candidate_id}]] [[source:{source_id}]]"
        sections.append(section)
    resolution = GroundingParser(session).resolve("\n\n".join(sections))
    response = AgentResponse(
        agent_type=AgentType.CHAT,
        agent_id="chat_agent",
        message=AgentMessage(role=MessageRole.ASSISTANT, content=resolution.text),
        metadata={
            "_rich_item_candidates": list(resolution.rich_items),
            "_inline_rich_response_v1": True,
        },
    )
    metadata = build_bot_metadata(response)
    held_before = dict(session._held_images())
    closeout = await session.finish(resolution.selected_image_ids)
    message = {"role": "assistant", "content": response.message.content, "metadata": metadata}
    return SimpleNamespace(
        raw=raw,
        by_subject=by_subject,
        resolution=resolution,
        content=response.message.content,
        metadata=metadata,
        closeout=closeout,
        held=held_before,
        released=image_service.released,
        rich=project_ai_sdk_message_for_capability(message, inline_rich_response_v1=True),
        plain=project_ai_sdk_message_for_capability(message, inline_rich_response_v1=False),
    )


@pytest.mark.asyncio
async def test_six_named_targets_publish_six_placed_images(monkeypatch) -> None:
    result = await _run_target_pipeline(
        set(PIPELINE_SUBJECTS), set(PIPELINE_SUBJECTS), monkeypatch
    )

    assert list(result.by_subject) == list(PIPELINE_SUBJECTS)
    assert len(result.resolution.selected_image_ids) == 6
    assert len(set(result.resolution.selected_image_ids)) == 6
    assert result.resolution.warnings == ()
    for subject, (_candidate_id, source_id) in result.by_subject.items():
        assert source_id in result.resolution.source_ids
        section = result.content.split(f"## {subject}\n", 1)[1].split("## ", 1)[0]
        assert section.count("<!--rich:image:web:") == 1
    assert len(result.metadata["rich_items"]) == 6
    assert len({item["payload"]["url"] for item in result.metadata["rich_items"]}) == 6
    assert result.rich["content"].count("<!--rich:image:web:") == 6
    assert "<!--rich:" not in result.plain["content"]
    assert "rich_items" not in result.plain["metadata"]
    assert result.released == []


@pytest.mark.asyncio
async def test_unselected_and_unsupported_targets_still_render_as_text(monkeypatch) -> None:
    supported = set(PIPELINE_SUBJECTS) - {"Wesker"}
    selected = set(PIPELINE_SUBJECTS) - {"Ada"}

    result = await _run_target_pipeline(supported, selected, monkeypatch)

    assert "Wesker" not in result.by_subject, "an unsupported target gets no candidate"
    assert len(result.resolution.selected_image_ids) == 4
    for subject in ("Ada", "Wesker"):
        section = result.content.split(f"## {subject}\n", 1)[1].split("## ", 1)[0]
        assert f"{subject} profile" in section
        assert "<!--rich:" not in section
    unselected = result.held[result.by_subject["Ada"][0]].reference_id
    assert result.released == [unselected]
    # Raw candidates, delivery URLs, and the target list never reach the tool
    # transcript. Image *pages* are ordinary S# sources by the existing contract.
    for private in ("cdn.test", "/web-images/", '"image_targets"', '"label"', "Requested"):
        assert private not in result.raw
    assert json.loads(result.raw)["image_candidate_count"] == 5
