"""The examples a client developer copies are requests the API takes."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from app.schemas import message as schemas
from app.schemas.generation import GenerationPhase

DOC = (Path(__file__).resolve().parents[1] / "docs/api/background-generations.md").read_text(
    encoding="utf-8"
)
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
