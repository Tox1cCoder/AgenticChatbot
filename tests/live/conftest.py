"""Credential discovery for explicitly selected live provider tests."""

from pathlib import Path
from shutil import which
from subprocess import run

import pytest
from dotenv import dotenv_values

from app.ai.agent_config import get_api_key
from app.core.config import settings


@pytest.fixture(scope="session")
def gemini_api_key():
    key = settings.gemini_api_key
    git = which("git")
    if not key and git:
        # Linked worktrees have their own checkout but normally share the main
        # checkout's local provider credentials. Read only the requested key.
        repo = Path(__file__).resolve().parents[2]
        git_dir = run(
            [git, "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=repo,
            capture_output=True,
            encoding="utf-8",
            check=False,
        )
        if git_dir.returncode == 0:
            env_file = Path(git_dir.stdout.strip()).parent / ".env"
            key = dotenv_values(env_file).get("GEMINI_API_KEY")
    if not key:
        pytest.skip("GEMINI_API_KEY is not configured")
    return get_api_key(key)
