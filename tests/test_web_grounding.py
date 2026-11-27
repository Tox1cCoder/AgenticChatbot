from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from app.ai.web_research.grounding import GroundingParser


def _session():
    sources = {
        "S1": SimpleNamespace(source_id="S1", url="https://example.test/one", title="One"),
        "S2": SimpleNamespace(source_id="S2", url="https://example.test/two", title="Two"),
    }
    images = {
        candidate_id: SimpleNamespace(
            rich_item={
                "id": f"image:web:{candidate_id.lower()}",
                "type": "image",
                "source": "image_search",
                "payload": {
                    "url": f"/web-images/{candidate_id.lower()}",
                    "source_url": "https://example.test/two",
                },
            }
        )
        for candidate_id in ("I1", "I2", "I3")
    }

    def resolve_source(value: str):
        return sources.get(value) or next(
            (source for source in sources.values() if source.url == value), None
        )

    return SimpleNamespace(
        scope=SimpleNamespace(logical_turn_id="turn-1"),
        source_registry=SimpleNamespace(
            records=tuple(sources.values()),
            resolve=resolve_source,
        ),
        prepared_images=images,
        known_image=images.get,
    )


def test_resolve_uses_server_urls_and_preserves_authored_image_order() -> None:
    resolution = GroundingParser(_session()).resolve(
        "Claim [[source:S2]]. Compare [[image:I2]] then [[image:I1]] and [[image:I2]]."
    )

    assert resolution.source_ids == ("S2",)
    assert resolution.selected_image_ids == ("I2", "I1")
    assert "([example.test](https://example.test/two))" in resolution.text
    assert resolution.text.count("<!--rich:image:web:i2-->") == 1
    assert [item["id"] for item in resolution.rich_items] == [
        "image:web:i2",
        "image:web:i1",
    ]


def test_no_image_token_selects_no_image() -> None:
    resolution = GroundingParser(_session()).resolve("Answer [[source:S1]].")

    assert resolution.selected_image_ids == ()
    assert resolution.rich_items == ()


def test_inline_visual_is_validated_and_placed_without_an_authoring_tool_round():
    session = _session()
    session.scope = SimpleNamespace(logical_turn_id="turn-1")
    spec = {
        "variant": "steps",
        "title": "How the worlds connect",
        "steps": [
            {"title": "Experiment", "evidence": [{"kind": "web", "id": "S1"}]},
            {"title": "Separate worlds"},
            {"title": "Reunion"},
        ],
    }
    content = "The worlds share an origin.\n<!--rich:visual:" + json.dumps(spec) + "-->"
    result = GroundingParser(session, answer_visuals=True).resolve(content)

    assert len(result.rich_items) == 1
    item = result.rich_items[0]
    assert item["payload"]["variant"] == "steps"
    assert item["payload"]["steps"][0]["citations"] == [1]
    assert result.source_ids == ("S1",)
    assert result.text.endswith(f"<!--rich:{item['id']}-->")
    assert result.warnings == ()


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize(
    "declaration",
    [
        '<!--rich:visual:{"variant":"steps","title":"Invalid"}-->',
        '<!--rich:visual:{"variant":"steps","title":"Unfinished"',
    ],
)
def test_invalid_or_unavailable_inline_visuals_never_publish_the_declaration(enabled, declaration):
    result = GroundingParser(_session(), answer_visuals=enabled).resolve("Answer. " + declaration)

    assert result.text == "Answer. "
    assert result.rich_items == ()
    assert result.warnings


def test_inspected_image_keeps_its_attribution_without_a_prose_citation() -> None:
    resolution = GroundingParser(_session()).resolve("Uncited image [[image:I2]].")

    assert resolution.source_ids == ()
    assert resolution.selected_image_ids == ("I2",)
    assert resolution.rich_items[0]["payload"]["source_url"] == "https://example.test/two"
    assert "<!--rich:image:web:i2-->" in resolution.text
    assert resolution.warnings == ()


def test_admitted_markdown_citation_grounds_a_selected_image() -> None:
    """A model-selected image must survive when its citation uses Markdown."""
    resolution = GroundingParser(_session()).resolve(
        "Image from [Two](https://example.test/two). [[image:I2]]"
    )

    assert resolution.source_ids == ("S2",)
    assert resolution.selected_image_ids == ("I2",)
    assert "<!--rich:image:web:i2-->" in resolution.text
    assert [item["id"] for item in resolution.rich_items] == ["image:web:i2"]
    assert not any(warning["code"] == "image_without_source" for warning in resolution.warnings)


def test_unadmitted_link_is_not_factual_evidence_for_an_inspected_image() -> None:
    resolution = GroundingParser(_session()).resolve(
        "Untrusted [page](https://other.test/page). [[image:I2]]"
    )

    assert resolution.source_ids == ()
    assert resolution.selected_image_ids == ("I2",)
    assert resolution.rich_items[0]["payload"]["source_url"] == "https://example.test/two"


def test_unknown_and_malformed_tokens_are_removed_with_bounded_warnings() -> None:
    resolution = GroundingParser(_session()).resolve(
        "A [[source:S99]] B [[image:I99]] C [[image: I1]]."
    )

    assert "[[" not in resolution.text
    assert {warning["code"] for warning in resolution.warnings} == {
        "unknown_source_id",
        "unknown_image_id",
        "malformed_grounding_token",
    }


def test_tokens_inside_inline_fenced_and_indented_code_are_not_interpreted() -> None:
    text = (
        "`[[image:I1]]`\n\n"
        "```text\n[[source:S1]]\n```\n\n"
        "    [[image:I2]]\n\n"
        "Use [[source:S2]] [[image:I3]]."
    )
    resolution = GroundingParser(_session()).resolve(text)

    assert resolution.selected_image_ids == ("I3",)
    assert "`[[image:I1]]`" in resolution.text
    assert "[[source:S1]]" in resolution.text
    assert "    [[image:I2]]" in resolution.text


@pytest.mark.parametrize("split", range(1, 47))
def test_every_chunk_split_resolves_like_whole_text(split: int) -> None:
    text = "Current [[source:S1]] view [[image:I2]], not [[image:I1]]."
    expected = GroundingParser(_session()).resolve(text)
    parser = GroundingParser(_session())

    parser.feed(text[:split])
    parser.feed(text[split:])

    assert parser.flush() == expected
