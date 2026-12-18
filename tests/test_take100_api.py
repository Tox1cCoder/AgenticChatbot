from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import requests

from take100_lib import take100_api

BASE_URL = take100_api.BASE_URL
Take100Client = take100_api.Take100Client


def _persisted_cookie(name: str, value: str) -> dict:
    """One cookie in the on-disk cache format the client reads back."""
    return {
        "name": name,
        "value": value,
        "domain": "take100.jp",
        "path": "/",
        "secure": True,
        "expires": None,
    }


class FakeResponse:
    def __init__(
        self,
        *,
        text: str = "",
        url: str | None = None,
        status_code: int = 200,
        json_data: dict | None = None,
    ) -> None:
        self.text = text
        self.url = url or f"{BASE_URL}/wt-applications"
        self.status_code = status_code
        self._json_data = json_data or {}

    def json(self) -> dict:
        return self._json_data

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)


class FakeSession:
    def __init__(self, *, request_responses: list[FakeResponse] | None = None) -> None:
        self.cookies = requests.cookies.RequestsCookieJar()
        self.cookies.set("XSRF-TOKEN", "cached-xsrf")
        self.request_responses = list(request_responses or [])
        self.login_get_calls = 0
        self.login_post_calls = 0
        self.request_calls: list[tuple[str, str, dict]] = []

    def clear(self) -> None:
        self.cookies.clear()

    def get(self, url: str, **kwargs) -> FakeResponse:
        if url == f"{BASE_URL}/login":
            self.login_get_calls += 1
            return FakeResponse(text='<input name="_token" value="csrf-token">', url=url)

        self.request_calls.append(("GET", url, kwargs))
        if self.request_responses:
            return self.request_responses.pop(0)
        return FakeResponse(url=url)

    def post(self, url: str, **kwargs) -> FakeResponse:
        if url == f"{BASE_URL}/login":
            self.login_post_calls += 1
            self.cookies.set("XSRF-TOKEN", "fresh-xsrf")
            return FakeResponse(url=f"{BASE_URL}/wt-applications")

        self.request_calls.append(("POST", url, kwargs))
        if self.request_responses:
            return self.request_responses.pop(0)
        return FakeResponse(url=url, json_data={"ok": True})

    def delete(self, url: str, **kwargs) -> FakeResponse:
        self.request_calls.append(("DELETE", url, kwargs))
        if self.request_responses:
            return self.request_responses.pop(0)
        return FakeResponse(url=url, json_data={"ok": True})

    def request(self, method: str, url: str, **kwargs) -> FakeResponse:
        self.request_calls.append((method.upper(), url, kwargs))
        if self.request_responses:
            return self.request_responses.pop(0)
        return FakeResponse(url=url)


def test_login_persists_session_cache(tmp_path: Path) -> None:
    session_cache_path = tmp_path / "take100-session.json"
    client = Take100Client("user@example.com", "secret", session_cache_path=session_cache_path)
    client.session = FakeSession()

    assert client.login() is True

    saved = json.loads(session_cache_path.read_text(encoding="utf-8"))
    assert saved["email"] == "user@example.com"
    # Cookies persist as records, not name/value pairs: a restored cookie
    # without its domain collides with the one the server sets.
    assert [cookie["value"] for cookie in saved["cookies"] if cookie["name"] == "XSRF-TOKEN"] == [
        "fresh-xsrf"
    ]


def test_client_verifies_tls_certificates(tmp_path):
    client = Take100Client(
        "user@example.com", "secret", session_cache_path=tmp_path / "session.json"
    )
    assert client.session.verify is True


def test_ensure_authenticated_reuses_valid_cached_session_without_login(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_cache_path = tmp_path / "take100-session.json"
    session_cache_path.write_text(
        json.dumps(
            {
                "email": "user@example.com",
                "cookies": [_persisted_cookie("XSRF-TOKEN", "persisted-xsrf")],
            }
        ),
        encoding="utf-8",
    )

    client = Take100Client("user@example.com", "secret", session_cache_path=session_cache_path)

    monkeypatch.setattr(client, "_session_is_authenticated", lambda: True)
    monkeypatch.setattr(
        client,
        "login",
        lambda: pytest.fail("login() should not run when persisted session is still valid"),
    )

    assert client.ensure_authenticated() is True
    assert client.session.cookies.get("XSRF-TOKEN") == "persisted-xsrf"


def test_request_reauthenticates_once_after_login_redirect(tmp_path: Path) -> None:
    session_cache_path = tmp_path / "take100-session.json"
    session_cache_path.write_text(
        json.dumps(
            {
                "email": "user@example.com",
                "cookies": [_persisted_cookie("XSRF-TOKEN", "persisted-xsrf")],
            }
        ),
        encoding="utf-8",
    )

    client = Take100Client("user@example.com", "secret", session_cache_path=session_cache_path)
    client.session = FakeSession(
        request_responses=[
            FakeResponse(url=f"{BASE_URL}/login"),
            FakeResponse(url=f"{BASE_URL}/wt-applications"),
        ]
    )

    response = client._request("GET", f"{BASE_URL}/wt-applications")

    assert response.url == f"{BASE_URL}/wt-applications"
    assert client.session.login_get_calls == 1
    assert client.session.login_post_calls == 1


def test_main_check_day_action_does_not_force_eager_login(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class StubClient:
        def __init__(self, email: str, password: str) -> None:
            self.email = email
            self.password = password

        def login(self) -> bool:
            pytest.fail("main() should not force login before dispatching the action")

        def get_day_status(self, date: str) -> dict:
            return {"date": date, "is_late": False}

    monkeypatch.setattr(take100_api, "Take100Client", StubClient)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "take100_api.py",
            "--action",
            "check-day",
            "--date",
            "2026-10-05",
            "--email",
            "user@example.com",
            "--password",
            "secret",
        ],
    )

    take100_api.main()

    result = json.loads(capsys.readouterr().out)
    assert result["success"] is True
    assert result["day_status"]["date"] == "2026-10-05"


def test_main_uses_injected_credentials_without_reading_skill_prose(monkeypatch, capsys):
    class StubClient:
        def __init__(self, email, password):
            assert (email, password) == ("user@example.com", "bound-secret")

        def get_day_status(self, date):
            return {"date": date, "source": "from-environment"}

    monkeypatch.setenv("TAKE100_EMAIL", "user@example.com")
    monkeypatch.setenv("TAKE100_PASSWORD", "bound-secret")
    monkeypatch.setattr(take100_api, "Take100Client", StubClient)
    monkeypatch.setattr(
        sys, "argv", ["take100_api.py", "--action", "check-day", "--date", "2026-10-05"]
    )

    take100_api.main()

    assert json.loads(capsys.readouterr().out)["day_status"]["source"] == "from-environment"


# --- entry defaults and the task list -----------------------------------------


def test_entries_without_project_or_content_get_the_defaults(monkeypatch):
    monkeypatch.setattr(take100_api.task_list, "load_tasks", lambda: ["Task A", "Task B"])
    warm_up = {"from": "08:00", "to": "08:05", "project_id": "K202201",
               "work_item_id": 122, "work_content": "Tập thể dục, báo cáo buổi sáng"}
    entries = [warm_up, {"from": "08:05", "to": "12:00"},
               {"from": "13:00", "to": "17:46", "work_content": " "}]

    filled = take100_api.fill_entry_defaults("2026-12-07", entries)

    assert filled[0] == warm_up
    assert {entry["project_id"] for entry in filled[1:]} == {"F131"}
    assert {entry["work_item_id"] for entry in filled[1:]} == {128}
    assert {filled[1]["work_content"], filled[2]["work_content"]} == {"Task A", "Task B"}
    assert filled == take100_api.fill_entry_defaults("2026-12-07", entries)
    assert "project_id" not in entries[1]  # the caller's entries are not mutated


def test_fill_entry_defaults_rejects_non_objects():
    with pytest.raises(take100_api.CommandRefused):
        take100_api.fill_entry_defaults("2026-12-07", ["08:00-12:00"])
    with pytest.raises(take100_api.CommandRefused):
        take100_api.fill_entry_defaults("2026-12-07", {"from": "08:00"})


@pytest.mark.parametrize(
    ("project_id", "work_item_id"),
    [("", 128), ("F131", 0)],
)
def test_entry_without_project_is_refused_when_no_default_is_set(
    monkeypatch, project_id, work_item_id
):
    # A shared copy of the skill ships with the owner's project blanked out.
    monkeypatch.setattr(take100_api, "DEFAULT_PROJECT_ID", project_id)
    monkeypatch.setattr(take100_api, "DEFAULT_WORK_ITEM_ID", work_item_id)
    monkeypatch.setattr(take100_api.task_list, "load_tasks", lambda: ["Task A"])

    with pytest.raises(take100_api.CommandRefused) as refused:
        take100_api.fill_entry_defaults("2026-12-07", [{"from": "08:00", "to": "12:00"}])

    assert "DEFAULT_PROJECT_ID" in refused.value.payload["error"]

    explicit = [{"from": "08:00", "to": "12:00", "project_id": "K202201", "work_item_id": 122}]
    assert take100_api.fill_entry_defaults("2026-12-07", explicit)[0]["project_id"] == "K202201"


def test_bundled_task_list_is_short_english_phrases():
    tasks = take100_api.task_list.load_tasks()

    assert len(tasks) >= 10
    assert all(task.isascii() and len(task.split()) <= 6 for task in tasks)


def test_task_list_ignores_comments_and_refuses_an_empty_file(tmp_path):
    path = tmp_path / "tasks.txt"
    path.write_text("# comment\n\nTask A\n", encoding="utf-8")
    assert take100_api.task_list.load_tasks(path) == ["Task A"]

    path.write_text("# only a comment\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="no tasks"):
        take100_api.task_list.load_tasks(path)
