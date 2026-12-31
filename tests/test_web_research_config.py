from app.core.config import Settings


def test_web_research_has_structural_limits_without_search_call_ceiling() -> None:
    fields = Settings.model_fields

    assert fields["web_research_max_candidate_pool"].default == 8
    assert fields["web_research_max_candidate_catalog"].default == 24
    assert fields["web_research_max_download_bytes"].default == 20 * 1024 * 1024
    assert fields["web_research_max_model_image_bytes"].default == 8 * 1024 * 1024
    assert fields["web_research_image_concurrency"].default == 3
    assert fields["web_research_pending_image_ttl_seconds"].default == 900
    assert "research_max_search_calls_per_turn" not in fields
    assert "web_research_total_deadline_seconds" not in fields


def test_brave_has_its_own_switch_and_keeps_no_setting_nothing_reads() -> None:
    fields = Settings.model_fields

    assert fields["web_research_brave_enabled"].default is True
    assert {name for name in fields if name.startswith("brave_")} == {
        "brave_search_api_key",
        "brave_image_search_max_count",
        "brave_image_search_timeout_seconds",
    }


def test_tavily_has_its_own_switch_and_keeps_no_setting_nothing_reads() -> None:
    fields = Settings.model_fields

    assert fields["web_research_tavily_enabled"].default is True
    assert not [name for name in fields if name.startswith(("tavily_map", "tavily_crawl"))]
