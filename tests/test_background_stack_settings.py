"""The recovery stack behaves the same on every machine: it sees no local setting."""

from __future__ import annotations

import os
import subprocess
import sys

from app.core.config import Settings
from tests.background_stack.stack import ROOT, neutral_environment

_READS_A_FILE = """
import sys
from tests.background_stack.process import ignore_dotenv
ignore_dotenv()
from app.core.config import Settings
print(Settings(_env_file=sys.argv[1]).rag_agent_model)
"""


def test_settings_of_the_developer_are_not_handed_down(monkeypatch):
    monkeypatch.setenv("RAG_AGENT_MODEL", "local-model")
    monkeypatch.setenv("router_provider", "openai")
    monkeypatch.setenv("STACK_MARK", "kept")

    environment = neutral_environment()

    names = {name.lower() for name in environment}
    assert names & set(Settings.model_fields) <= {"secret_key", "model_encryption_key"}
    assert environment["STACK_MARK"] == "kept"
    assert environment["SECRET_KEY"] == os.environ["SECRET_KEY"]


def test_no_dotenv_file_is_read(tmp_path):
    local = tmp_path / "local-settings"
    local.write_text("RAG_AGENT_MODEL=local-model\n", "utf-8")

    seen = subprocess.run(
        [sys.executable, "-c", _READS_A_FILE, str(local)],
        cwd=ROOT,
        env={**neutral_environment(), "STACK_WORLD_URL": "http://127.0.0.1:1"},
        capture_output=True,
        text=True,
        check=True,
    )

    assert seen.stdout.strip() == Settings.model_fields["rag_agent_model"].default
