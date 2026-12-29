"""The examples a client developer copies are requests the API takes."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from app.observability.background import BackgroundLoad, BackgroundMetrics
from app.repositories import background_lease
from app.schemas import message as schemas
from app.schemas.generation import GenerationPhase
from app.workers.celery_app import celery_app

DOCS = Path(__file__).resolve().parents[1] / "docs"
DOC = (DOCS / "api/background-generations.md").read_text(encoding="utf-8")
GUIDE = (DOCS / "operations/background-generations.md").read_text(encoding="utf-8")
EXAMPLES = re.findall(r"<!-- schema: (\w+) -->\n```json\n(.*?)```", DOC, flags=re.S)


@pytest.mark.parametrize(("name", "text"), EXAMPLES)
def test_an_example_is_valid_and_names_only_real_fields(name, text):
    model = getattr(schemas, name)
    example = json.loads(text)

    model.model_validate(example)

    fields = {field.alias or key for key, field in model.model_fields.items()}
    assert set(example) <= fields


def test_every_command_and_state_has_its_example():
    assert {name for name, _ in EXAMPLES} == {
        "BackgroundCapabilities",
        "BackgroundContinueRequest",
        "BackgroundJobPage",
        "BackgroundJobResponse",
        "BackgroundResumeRequest",
        "BackgroundSubmit",
        "PendingActionResponse",
        "StopGenerationRequest",
    }


@pytest.mark.parametrize("phase", sorted(set(GenerationPhase.__args__)))
def test_every_phase_is_explained(phase):
    assert f"| `{phase}` |" in DOC


def test_the_guide_explains_every_metric_and_no_other():
    class Tally:
        read = staticmethod(dict)

    page = BackgroundMetrics(measure=BackgroundLoad, tally=lambda: Tally).render().decode()
    shown = set(re.findall(r"^(background_generation_\w+)", page, flags=re.M))

    assert set(re.findall(r"^\| `(background_generation_\w+)", GUIDE, flags=re.M)) == shown


def test_the_guide_states_the_limits_in_force():
    scan = celery_app.conf.beat_schedule["reconcile-background-generations"]["schedule"]

    assert f"| {background_lease.LEASE_SECONDS} seconds |" in GUIDE
    assert f"| every {scan} seconds |" in GUIDE
    assert f"| {background_lease.MAX_RECOVERIES} |" in GUIDE
    assert f"| {background_lease.MAX_ACTIVE_SECONDS // 60} minutes |" in GUIDE


def test_the_revision_to_go_back_to_is_the_one_before_this_feature():
    (migration,) = (DOCS.parent / "app/alembic/versions").glob("982084d26c1d_*.py")
    before = re.search(r'^down_revision.*"(\w+)"$', migration.read_text("utf-8"), flags=re.M)

    assert f"`alembic downgrade {before.group(1)}`" in GUIDE
