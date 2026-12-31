from __future__ import annotations

import asyncio
import importlib
import logging
from types import SimpleNamespace

import httpx
import pytest

from app.ai.web_research.contracts import ResearchRequest
from app.ai.web_research.providers import ProviderFailure, brave_providers
from tests.brave_support import KEY, Brave, answer, recorded, result

T1_IMAGE_QUERY = "T1 League of Legends current roster full team official team photo"
SECRET = "sk-in-the-provider-text"


def _mixed_then_official() -> Brave:
    return Brave(
        recorded("brave_images_mixed_domains.json"), recorded("brave_images_t1_official.json")
    )


def _t1_request(**overrides) -> ResearchRequest:
    payload = {
        "query": "T1 roster",
        "objective": "find the official team photo",
        "visual_intent": "gallery",
        "image_query": T1_IMAGE_QUERY,
    }
    payload.update(overrides)
    return ResearchRequest(**payload)


@pytest.mark.asyncio
async def test_brave_adapter_returns_provider_neutral_candidates() -> None:
    request = ResearchRequest(
        query="release notes",
        objective="find current release",
        visual_intent="figure",
        image_query="version 9.2 interface",
    )

    payload = recorded("brave_images_success.json")

    images = await Brave(payload).provider().search(request)

    assert [image.provider for image in images] == ["brave"] * len(payload["results"])
    assert [image.source_url for image in images] == [
        raw["url"] for raw in payload["results"]
    ]
    assert [image.rank for image in images] == [1, 2, 3]


@pytest.mark.asyncio
async def test_brave_forwards_locale_and_enforces_domain_restrictions() -> None:
    """The model supplied both; neither used to reach the provider."""

    brave = _mixed_then_official()

    images = await brave.provider().search(
        # Deliberately written as a URL, because that is what a model sends.
        _t1_request(locale="ja-JP", include_domains=("https://T1.gg/",))
    )

    assert brave.calls[0] == {
        "q": T1_IMAGE_QUERY,
        "count": "10",
        "safesearch": "strict",
        "spellcheck": "true",
        "country": "JP",
        "search_lang": "ja",
    }
    assert brave.calls[1]["q"].endswith(" site:t1.gg")
    assert {image.source_domain for image in images} == {"t1.gg", "www.t1.gg"}
    assert all("reddit.com" not in image.source_url for image in images)
    assert all("dotesports.com" not in image.source_url for image in images)


@pytest.mark.asyncio
async def test_brave_preserves_provider_quality_metadata() -> None:
    brave = _mixed_then_official()

    images = await brave.provider().search(
        _t1_request(include_domains=("t1.gg",))
    )
    official = next(image for image in images if image.source_domain == "www.t1.gg")

    assert official.confidence == "high"
    assert (official.width, official.height) == (1920, 1080)
    assert official.rank == 1


@pytest.mark.asyncio
async def test_brave_makes_at_most_one_probe_against_the_first_allowed_domain() -> None:
    brave = _mixed_then_official()

    await brave.provider().search(
        _t1_request(
            include_domains=("t1.gg", "lolesports.com", "x.com", "fourth.test"),
        )
    )

    assert len(brave.calls) == 2
    assert brave.calls[1]["q"] == f"{T1_IMAGE_QUERY} site:t1.gg"


@pytest.mark.asyncio
async def test_brave_accepts_a_subdomain_of_an_allowed_host() -> None:
    brave = Brave(
        answer(
            result(url="https://shop.t1.gg/merch", meta_url={"hostname": "shop.t1.gg"}),
            result(url="https://nott1.gg/page", meta_url={"hostname": "nott1.gg"}),
        )
    )

    images = await brave.provider().search(_t1_request(include_domains=("t1.gg",)))

    assert [image.source_domain for image in images] == ["shop.t1.gg"]


@pytest.mark.asyncio
async def test_brave_deduplicates_repeats_preserving_first_provider_order() -> None:
    """The broad call and the probe overlap; the overlap must not double up."""

    brave = _mixed_then_official()

    images = await brave.provider().search(_t1_request(include_domains=("t1.gg",)))
    keys = [(image.source_url, image.image_url) for image in images]

    assert len(keys) == len(set(keys))
    assert images[0].source_url == "https://t1.gg/en/news/2026-roster-announcement"


@pytest.mark.asyncio
async def test_a_failed_probe_does_not_erase_already_allowed_results() -> None:
    brave = Brave(
        recorded("brave_images_mixed_domains.json"),
        httpx.Response(429, json={}),
    )

    images = await brave.provider().search(_t1_request(include_domains=("t1.gg",)))

    assert [image.source_domain for image in images] == ["t1.gg"]


@pytest.mark.asyncio
async def test_a_first_call_failure_still_raises() -> None:
    brave = Brave(httpx.Response(429, json={}))

    with pytest.raises(ProviderFailure):
        await brave.provider().search(_t1_request(include_domains=("t1.gg",)))


@pytest.mark.asyncio
async def test_without_include_domains_the_adapter_makes_exactly_one_call() -> None:
    brave = Brave(recorded("brave_images_mixed_domains.json"))

    images = await brave.provider().search(_t1_request())

    assert len(brave.calls) == 1
    assert "site:" not in brave.calls[0]["q"]
    assert len(images) == 4


@pytest.mark.asyncio
async def test_a_full_allowed_result_set_skips_the_probe() -> None:
    brave = Brave(
        answer(
            *(
                result(
                    url=f"https://t1.gg/en/news/{index}",
                    properties={"url": f"https://cdn.t1.gg/{index}.jpg"},
                )
                for index in range(1, 11)
            )
        )
    )

    images = await brave.provider().search(_t1_request(include_domains=("t1.gg",)))

    assert len(brave.calls) == 1
    assert len(images) == 10


@pytest.mark.asyncio
async def test_an_unparseable_locale_forwards_no_locale_arguments() -> None:
    brave = Brave(recorded("brave_images_mixed_domains.json"))

    await brave.provider().search(_t1_request(locale="klingon"))

    assert "country" not in brave.calls[0]
    assert "search_lang" not in brave.calls[0]


@pytest.mark.parametrize(
    ("locale", "sent"),
    [
        ("vi-VN", {"search_lang": "vi"}),
        ("vi-vn", {"search_lang": "vi"}),
        ("id-ID", {"country": "ID"}),
        ("pt-BR", {"search_lang": "pt-br", "country": "BR"}),
        ("en-GB", {"search_lang": "en-gb", "country": "GB"}),
        ("zh-TW", {"country": "TW"}),
        ("en_US", {"search_lang": "en", "country": "US"}),
        ("km-KH", {}),
    ],
)
@pytest.mark.asyncio
async def test_brave_is_sent_only_the_locale_values_it_accepts(locale, sent) -> None:
    """Brave refuses the whole search over one value outside its lists."""
    brave = Brave()

    await brave.provider().search(_t1_request(locale=locale))

    (call,) = brave.calls
    assert {key: call[key] for key in ("search_lang", "country") if key in call} == sent


@pytest.mark.asyncio
async def test_provider_cancellation_is_not_normalized_as_a_failure() -> None:
    asked = asyncio.Event()

    class Blocking(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            asked.set()
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    provider = Brave().provider()
    provider.transport = Blocking()
    task = asyncio.create_task(provider.search(_t1_request()))
    await asked.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [["not", "an", "object"], httpx.Response(200, text="<html>"), {"results": "none"}],
    ids=["a_list", "no_json", "no_result_list"],
)
async def test_a_malformed_answer_is_a_bounded_failure(reply) -> None:
    with pytest.raises(ProviderFailure) as raised:
        await Brave(reply).provider().search(_t1_request())

    assert raised.value.code == "invalid_response"
    assert raised.value.retryable is False


@pytest.mark.asyncio
async def test_an_answer_without_results_is_no_failure() -> None:
    assert await Brave(answer()).provider().search(_t1_request()) == ()
    assert await Brave({"type": "images"}).provider().search(_t1_request()) == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply", "code", "retryable"),
    [
        (httpx.Response(400, text=SECRET), "invalid_request", False),
        (httpx.Response(401, text=SECRET), "authentication", False),
        (httpx.Response(403, text=SECRET), "subscription", False),
        (httpx.Response(404, text=SECRET), "invalid_request", False),
        (httpx.Response(422, text=SECRET), "invalid_request", False),
        (httpx.Response(429, text=SECRET), "rate_limit", True),
        (httpx.Response(418, text=SECRET), "provider_error", False),
        (httpx.Response(503, text=SECRET), "upstream", True),
        (httpx.ReadTimeout(SECRET), "timeout", True),
        (httpx.ConnectError(SECRET), "transport", True),
    ],
)
async def test_a_failure_keeps_its_kind_and_not_the_provider_s_words(
    reply, code: str, retryable: bool
) -> None:
    """Retry and the circuit breaker follow ``retryable``."""
    with pytest.raises(ProviderFailure) as raised:
        await Brave(reply).provider().search(_t1_request())

    assert (raised.value.code, raised.value.retryable) == (code, retryable)
    assert SECRET not in str(raised.value) and KEY not in str(raised.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "remaining", "reset", "retry_after", "retryable"),
    [
        ("RATE_LIMITED", "0, 14523", "1, 3600", 1, True),
        ("RATE_LIMITED", "0", "soon", None, True),
        ("QUOTA_LIMITED", "0, 0", "1, 3600", None, False),
    ],
)
async def test_a_short_rate_limit_says_when_to_ask_again_and_a_spent_quota_does_not(
    code, remaining, reset, retry_after, retryable
) -> None:
    refused = httpx.Response(
        429,
        json={"error": {"code": code}},
        headers={"X-RateLimit-Remaining": remaining, "X-RateLimit-Reset": reset},
    )

    with pytest.raises(ProviderFailure) as raised:
        await Brave(refused).provider().search(_t1_request())

    assert raised.value.retry_after_seconds == retry_after
    assert raised.value.retryable is retryable


@pytest.mark.asyncio
async def test_the_key_travels_in_its_header_only() -> None:
    brave = Brave()

    await brave.provider().search(_t1_request())

    (request,) = brave.asked
    assert request.url.copy_with(query=None) == "https://api.search.brave.com/res/v1/images/search"
    assert request.headers["X-Subscription-Token"] == KEY
    assert KEY not in str(request.url)


@pytest.mark.asyncio
async def test_a_deployment_can_lower_the_number_of_results_and_set_the_timeout() -> None:
    brave = Brave()

    await brave.provider(max_count=4, timeout=1.5).search(_t1_request())

    assert brave.calls[0]["count"] == "4"
    assert brave.asked[0].extensions["timeout"]["read"] == 1.5


@pytest.mark.asyncio
async def test_an_image_is_attributed_to_its_page_and_measured_only_by_whole_numbers() -> None:
    brave = Brave(
        answer(
            result(meta_url=None, title=None),
            result(url=None),
            result(thumbnail=None, properties=None),
            "not a result",
            result(
                url="https://t1.gg/en/news/two",
                thumbnail=None,
                properties={"url": "https://cdn.t1.gg/two.jpg", "width": "wide", "height": 700},
            ),
        )
    )

    first, second = await brave.provider().search(_t1_request())

    assert (first.source_url, first.source_domain) == ("https://t1.gg/en/news/one", "t1.gg")
    assert (first.title, first.description) == (None, "t1.gg")
    assert (second.rank, second.width, second.height) == (5, None, 700)
    assert (second.image_url, second.preview_url) == ("https://cdn.t1.gg/two.jpg", None)


@pytest.mark.parametrize(
    ("settings", "allowlist", "offered"),
    [
        ({"brave_search_api_key": KEY}, [], True),
        ({"brave_search_api_key": KEY}, ["brave_image_search", "widgets"], True),
        ({"brave_search_api_key": KEY}, ["tavily"], False),
        ({"brave_search_api_key": KEY, "web_research_brave_enabled": False}, [], False),
        ({"brave_search_api_key": ""}, [], False),
        ({}, [], False),
    ],
)
def test_image_search_needs_a_key_a_switch_and_the_agent_s_permission(
    settings, allowlist, offered
) -> None:
    providers = brave_providers(
        SimpleNamespace(**settings), health_key="brave:test", allowlist=allowlist
    )

    assert bool(providers) is offered


@pytest.mark.asyncio
async def test_the_probe_uses_the_bare_host_not_the_www_form() -> None:
    """``site:www.t1.gg`` is narrower than the restriction the adapter enforces.

    ``host_matches`` accepts ``t1.gg`` and every subdomain, so probing the www
    form would ask Brave for less than the request actually allows.
    """

    brave = _mixed_then_official()

    await brave.provider().search(
        _t1_request(include_domains=("https://www.T1.gg/",))
    )

    assert brave.calls[1]["q"] == f"{T1_IMAGE_QUERY} site:t1.gg"


@pytest.mark.asyncio
async def test_a_batched_target_request_skips_the_supplemental_domain_probe() -> None:
    """One target is one provider attempt; the probe would double every batch."""

    brave = _mixed_then_official()

    images = await brave.provider().search(
        _t1_request(
            locale="ja-JP",
            include_domains=("t1.gg",),
            allow_image_domain_probe=False,
        )
    )

    assert len(brave.calls) == 1
    assert brave.calls[0]["country"] == "JP"
    assert images, "strict domain filtering still keeps the allowed results"
    assert all(image.source_domain in {"t1.gg", "www.t1.gg"} for image in images)


@pytest.mark.asyncio
async def test_an_answer_that_cannot_be_decoded_is_a_provider_failure() -> None:
    broken = httpx.Response(
        200, headers={"content-encoding": "gzip"}, stream=httpx.ByteStream(b"not gzip")
    )

    with pytest.raises(ProviderFailure) as failure:
        await Brave(broken).provider().search(_t1_request())

    assert failure.value.code == "invalid_response"


@pytest.mark.asyncio
async def test_one_odd_result_does_not_cost_the_others() -> None:
    long_title = result(title="x" * 501, url="https://t1.gg/long")
    unusable = result(url="https://t1.gg/" + "x" * 5000)

    brave = Brave(answer(unusable, long_title, result()))
    found = await brave.provider().search(_t1_request())

    assert [candidate.source_url for candidate in found] == [
        "https://t1.gg/long",
        "https://t1.gg/en/news/one",
    ]
    assert found[0].title == "x" * 500


@pytest.mark.asyncio
async def test_a_worker_does_not_log_what_was_searched_for(caplog) -> None:
    """A worker logs at INFO, where httpx writes every address, query included."""
    importlib.import_module("app.workers.celery_app")
    caplog.set_level(logging.INFO)

    await Brave().provider().search(_t1_request())

    assert "q=" not in caplog.text
