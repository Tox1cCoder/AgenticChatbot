from __future__ import annotations

from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.ai.web_research.contracts import (
    ImageCandidateRecord,
    ImageSearchTarget,
    ResearchRequest,
    SourceRecord,
    WebEvidenceBundle,
)


def _source(source_id: str = "S1") -> SourceRecord:
    return SourceRecord(
        source_id=source_id,
        url="https://example.test/article",
        title="Example",
        snippet="Evidence",
        status="search_result",
        provider="test",
        query_index=1,
    )


def _image(index: int, source_id: str = "S1") -> ImageCandidateRecord:
    return ImageCandidateRecord(
        candidate_id=f"I{index}",
        source_id=source_id,
        delivery_url=f"/web-images/{uuid4()}",
        mime_type="image/jpeg",
        width=640,
        height=360,
        byte_size=1024,
        digest=f"{index:064x}",
        provider="test",
    )


def test_gallery_limit_is_derived_from_bundle_visual_intent() -> None:
    images = tuple(_image(index) for index in range(1, 9))

    gallery = WebEvidenceBundle(
        status="success",
        mode="agentic",
        visual_intent="gallery",
        operation_index=1,
        sources=(_source(),),
        images=images,
    )

    assert len(gallery.images) == 8
    with pytest.raises(ValidationError, match="image limit"):
        WebEvidenceBundle(
            status="success",
            mode="agentic",
            visual_intent="figure",
            operation_index=1,
            sources=(_source(),),
            images=images[:5],
        )


def test_bundle_rejects_an_image_without_an_admitted_source() -> None:
    with pytest.raises(ValidationError, match="unknown source"):
        WebEvidenceBundle(
            status="success",
            mode="quick",
            visual_intent="figure",
            operation_index=1,
            sources=(_source(),),
            images=(_image(1, source_id="S9"),),
        )


def test_delivery_url_must_be_an_opaque_protected_reference() -> None:
    payload = _image(1).model_dump()
    payload["delivery_url"] = "https://private.example/image.jpg"
    with pytest.raises(ValidationError):
        ImageCandidateRecord.model_validate(payload)


def test_a_bundle_may_carry_a_registry_larger_than_one_cohort() -> None:
    """The registry is the stable citation store, not the published list.

    Session capacity is a text quota plus a candidate-catalog quota, so a
    bundle legitimately carries far more sources than one visual intent's
    worth. The contract bounds the *active* images instead.
    """

    sources = tuple(
        _source(f"S{index}").model_copy(update={"url": f"https://example.test/{index}"})
        for index in range(1, 21)
    )

    bundle = WebEvidenceBundle(
        status="success",
        mode="quick",
        visual_intent="figure",
        operation_index=1,
        sources=sources,
        images=(_image(1),),
    )

    assert len(bundle.sources) == 20

    with pytest.raises(ValidationError, match="image limit"):
        WebEvidenceBundle(
            status="success",
            mode="quick",
            visual_intent="figure",
            operation_index=1,
            sources=sources,
            images=tuple(_image(index) for index in range(1, 6)),
        )

    with pytest.raises(ValidationError, match="unknown source"):
        WebEvidenceBundle(
            status="success",
            mode="quick",
            visual_intent="figure",
            operation_index=1,
            sources=sources,
            images=(_image(1, source_id="S99"),),
        )


def test_operation_source_ids_must_be_unique_and_known() -> None:
    """The delta names sources the caller can already resolve in the bundle."""

    bundle = WebEvidenceBundle(
        status="success",
        mode="quick",
        visual_intent="none",
        operation_index=1,
        sources=(_source("S1"),),
        operation_source_ids=("S1",),
    )

    assert bundle.operation_source_ids == ("S1",)

    with pytest.raises(ValidationError, match="duplicate operation source ID"):
        WebEvidenceBundle(
            status="success",
            mode="quick",
            visual_intent="none",
            operation_index=1,
            sources=(_source("S1"),),
            operation_source_ids=("S1", "S1"),
        )

    with pytest.raises(ValidationError, match="operation source ID is not in sources"):
        WebEvidenceBundle(
            status="success",
            mode="quick",
            visual_intent="none",
            operation_index=1,
            sources=(_source("S1"),),
            operation_source_ids=("S2",),
        )


def _targets(count: int) -> list[dict[str, str]]:
    return [
        {"label": f"Character {index}", "query": f"Game character {index} in-game portrait"}
        for index in range(1, count + 1)
    ]


def _targeted_request(**overrides) -> ResearchRequest:
    payload = {
        "query": "Resident Evil iconic characters",
        "objective": "illustrate distinct character profiles",
        "visual_intent": "gallery",
        "image_targets": _targets(3),
    }
    payload.update(overrides)
    return ResearchRequest(**payload)


def test_six_image_targets_are_accepted_in_order_and_trimmed() -> None:
    targets = _targets(6)
    targets[0] = {"label": "  Leon S. Kennedy ", "query": " RE4 remake Leon portrait  "}

    request = _targeted_request(image_targets=targets)

    assert [target.label for target in request.image_targets] == [
        "Leon S. Kennedy",
        *[f"Character {index}" for index in range(2, 7)],
    ]
    assert request.image_targets[0].query == "RE4 remake Leon portrait"
    assert isinstance(request.image_targets[0], ImageSearchTarget)


def test_a_request_without_targets_keeps_the_single_target_default() -> None:
    request = ResearchRequest(query="release notes", objective="find current release")

    assert request.image_targets == ()
    assert request.allow_image_domain_probe is True


@pytest.mark.parametrize("count", [1, 7])
def test_target_batches_must_hold_two_to_six_entries(count: int) -> None:
    with pytest.raises(ValidationError, match="image_targets"):
        _targeted_request(image_targets=_targets(count))


@pytest.mark.parametrize(
    "target",
    [
        {"label": "Leon"},
        {"query": "Leon portrait"},
        {"label": "   ", "query": "Leon portrait"},
        {"label": "Leon", "query": "  "},
        {"label": "Leon", "query": "x"},
        {"label": "L" * 101, "query": "Leon portrait"},
        {"label": "Leon", "query": "q" * 301},
    ],
)
def test_a_target_needs_a_nonblank_bounded_label_and_query(target: dict) -> None:
    with pytest.raises(ValidationError):
        _targeted_request(image_targets=[target, _targets(2)[1]])


@pytest.mark.parametrize(
    "first, second",
    [
        (
            {"label": "Jill Valentine", "query": "RE3 Jill portrait"},
            {"label": "JILL   valentine", "query": "RE1 Jill portrait"},
        ),
        (
            {"label": "Jill", "query": "RE3 Jill  portrait"},
            {"label": "Jill (RE1)", "query": "re3 JILL portrait"},
        ),
    ],
)
def test_repeated_labels_or_queries_are_rejected_after_normalization(
    first: dict, second: dict
) -> None:
    with pytest.raises(ValidationError, match="duplicate"):
        _targeted_request(image_targets=[first, second])


def test_queries_differing_by_a_meaningful_name_or_version_are_distinct() -> None:
    request = _targeted_request(
        image_targets=[
            {"label": "Jill (RE3)", "query": "Resident Evil 3 Jill portrait"},
            {"label": "Jill (RE1)", "query": "Resident Evil 1 Jill portrait"},
        ]
    )

    assert len(request.image_targets) == 2


def test_image_query_and_image_targets_are_mutually_exclusive() -> None:
    with pytest.raises(ValidationError, match="image_query"):
        _targeted_request(image_query="Resident Evil characters")

    assert _targeted_request(image_query="   ").image_targets
