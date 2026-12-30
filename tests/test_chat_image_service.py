import base64
import hashlib
from uuid import UUID, uuid4

import pytest
from sqlalchemy import func, select

from app.models.chat_image import ChatImage
from app.repositories.chat_image import ChatImageRepository
from app.services.chat_image_service import ChatImageStorageService
from tests.test_chat_image_repository import owned_factory as owned_factory


def _svc(tmp_path, factory, max_bytes=1024):
    return ChatImageStorageService(
        ChatImageRepository(factory), storage_root=tmp_path / "chat_images", max_bytes=max_bytes
    )


def test_store_writes_file_and_returns_reference(tmp_path, owned_factory):
    factory, user, conv = owned_factory
    svc = _svc(tmp_path, factory)
    raw = b"\x89PNG\r\n\x1a\n" + b"x" * 32
    b64 = base64.b64encode(raw).decode()
    ref = svc.store(
        conversation_id=conv, user_id=user, mime="image/png", data_b64=b64, name="a.png"
    )

    assert set(ref) == {"name", "mime", "image_id", "url", "content_hash"}
    assert ref["mime"] == "image/png"
    assert ref["url"] == f"/chat-images/{ref['image_id']}"
    assert ref["content_hash"] == hashlib.sha256(raw).hexdigest()
    assert "data" not in ref and "base64" not in ref
    data_url = svc.load_data_url(UUID(ref["image_id"]), user)
    assert data_url.startswith("data:image/png;base64,")


def test_store_rejects_oversize(tmp_path, owned_factory):
    svc = _svc(tmp_path, owned_factory[0])
    b64 = base64.b64encode(b"y" * 2048).decode()
    with pytest.raises(ValueError):
        svc.store(
            conversation_id=uuid4(), user_id=uuid4(), mime="image/png", data_b64=b64, name="big.png"
        )


def test_store_rejects_invalid_base64(tmp_path, owned_factory):
    svc = _svc(tmp_path, owned_factory[0])
    with pytest.raises(ValueError):
        svc.store(
            conversation_id=uuid4(),
            user_id=uuid4(),
            mime="image/png",
            data_b64="!!!not-b64!!!",
            name="x",
        )


def test_load_data_url_missing_returns_none(tmp_path, owned_factory):
    svc = _svc(tmp_path, owned_factory[0])
    assert svc.load_data_url(uuid4(), uuid4()) is None


def test_store_is_idempotent_per_user_and_content(tmp_path, owned_factory):
    """Re-storing identical content for the same user reuses the existing
    ownership row instead of inserting a duplicate (resume re-persist parity)."""
    factory, user, conv = owned_factory
    svc = _svc(tmp_path, factory)
    raw = b"\x89PNG\r\n\x1a\n" + b"z" * 32
    b64 = base64.b64encode(raw).decode()

    first = svc.store(conversation_id=conv, user_id=user, mime="image/png", data_b64=b64, name="a")
    second = svc.store(conversation_id=conv, user_id=user, mime="image/png", data_b64=b64, name="a")

    with factory() as db:
        assert db.scalar(select(func.count()).select_from(ChatImage)) == 1
    assert first["image_id"] == second["image_id"]
    assert first["url"] == second["url"]


def test_retry_repairs_the_existing_ownership_rows_file(tmp_path, owned_factory):
    factory, user, conv = owned_factory
    svc = _svc(tmp_path, factory)
    raw = b"\x89PNG\r\n\x1a\n" + b"complete picture"
    upload = {
        "conversation_id": conv,
        "user_id": user,
        "mime": "image/png",
        "data_b64": base64.b64encode(raw).decode(),
        "name": "a.png",
    }
    first = svc.store(**upload)
    row = svc.repository.get_for_user(UUID(first["image_id"]), upload["user_id"])
    (svc.storage_root / row.storage_path).write_bytes(raw[:8])

    assert svc.store(**upload) == first
    assert svc.read_bytes(row) == raw


def test_store_separate_users_keep_distinct_rows(tmp_path, owned_factory):
    """Dedup is scoped to the owner: two users storing identical content each
    keep their own ownership row."""
    factory, user, conv = owned_factory
    svc = _svc(tmp_path, factory)
    raw = b"\x89PNG\r\n\x1a\n" + b"q" * 32
    b64 = base64.b64encode(raw).decode()
    svc.store(conversation_id=conv, user_id=user, mime="image/png", data_b64=b64, name="a")
    svc.store(conversation_id=conv, user_id=uuid4(), mime="image/png", data_b64=b64, name="a")

    with factory() as db:
        assert db.scalar(select(func.count()).select_from(ChatImage)) == 2
