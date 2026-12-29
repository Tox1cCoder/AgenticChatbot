"""Content-addressed storage for chat image bytes (serve-by-reference)."""

from __future__ import annotations

import base64
import binascii
import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy.orm import Session

from app.models.chat_image import ChatImage
from app.repositories.chat_image import ChatImageRepository

CHAT_IMAGE_URL_PREFIX = "/chat-images/"

_EXT_BY_MIME = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
    "image/gif": "gif",
}


@dataclass(frozen=True)
class StagedImage:
    """An upload whose bytes are on disk and whose row is not committed yet."""

    name: str
    sha256: str
    record: dict[str, Any]
    path: Path
    content: bytes = field(repr=False)


class ChatImageStorageService:
    """Persist chat image bytes on content-addressed disk, return references.

    Files live at ``storage_root/<sha[:2]>/<sha>.<ext>``; identical content is
    written once and shared. A DB row per reference records ownership for the
    per-user read endpoint.
    """

    def __init__(self, repository, *, storage_root: str | Path, max_bytes: int):
        self.repository = repository
        self.storage_root = Path(storage_root)
        self.max_bytes = max(1, int(max_bytes))

    def store(
        self,
        *,
        conversation_id: UUID,
        user_id: UUID,
        mime: str,
        data_b64: str,
        name: str,
    ) -> dict[str, str]:
        raw = self._decode_within_cap(data_b64)
        sha = hashlib.sha256(raw).hexdigest()
        content_type = mime if mime.startswith("image/") else "image/png"

        # Idempotent at the ownership-row level on (user_id, sha256): a resumed
        # run (or any retry) that re-persists identical content reuses the
        # existing row instead of inserting a duplicate. The bytes are already
        # content-addressed on disk, so this keeps the DB row model consistent
        # with the deduplicated files. Scoped to the owner so the per-user read
        # endpoint's ownership guarantees are preserved.
        #
        # This read is the fast path, not the guarantee: two concurrent persists
        # can both miss it. The partial unique index
        # ``uq_chat_images_user_sha256_live`` backs it, and the repository's
        # insert returns the winning row instead of raising on it.
        existing = self._existing_reference_for(user_id=user_id, sha=sha, name=name)
        if existing is not None:
            return existing

        rel_path = self._write_content_addressed(sha, content_type, raw)
        record = self.repository.create(
            self._row(conversation_id, user_id, sha, content_type, rel_path, len(raw))
        )
        # Again, now that the row is visible: :meth:`discard` may have removed
        # the file before this row was inserted.
        self._write_content_addressed(sha, content_type, raw)
        # ``record`` may be a concurrent winner's row, so describe that row.
        return self.reference(record, name=name, sha=sha)

    def stage(
        self, *, conversation_id: UUID, user_id: UUID, mime: str, data_b64: str, name: str
    ) -> StagedImage:
        """Write an upload's bytes now, for a row that :meth:`insert_staged` inserts.

        Raises ``ValueError`` for bytes that cannot be stored. The caller owes a
        :meth:`discard` if its transaction does not commit.
        """
        raw = self._decode_within_cap(data_b64)
        sha = hashlib.sha256(raw).hexdigest()
        content_type = mime if mime.startswith("image/") else "image/png"
        rel_path = self._write_content_addressed(sha, content_type, raw)
        return StagedImage(
            name=name,
            sha256=sha,
            record=self._row(conversation_id, user_id, sha, content_type, rel_path, len(raw)),
            path=self.storage_root / rel_path,
            content=raw,
        )

    @staticmethod
    def insert_staged(session: Session, images: Sequence[StagedImage]) -> list[ChatImage]:
        """Insert the rows of staged uploads in the caller's transaction, in order.

        Files are shared by content: since an upload was staged, :meth:`discard` may
        have removed its file on behalf of another one. It is put back here, and the
        content stays held until the transaction ends, so a committed row always
        has its file.
        """
        ChatImageRepository.hold_contents(session, [image.sha256 for image in images])
        rows = []
        for image in images:
            rows.append(ChatImageRepository.insert_in_session(session, image.record))
            _write_missing(image.path, image.content)
        return rows

    def discard(self, staged: StagedImage) -> None:
        """Remove a staged file unless a committed row refers to it.

        Another upload of the same bytes may still be on its way. It needs no
        regard here: :meth:`insert_staged` puts the file back.
        """
        self.repository.remove_unreferenced(
            staged.sha256, lambda: staged.path.unlink(missing_ok=True)
        )

    @staticmethod
    def _row(
        conversation_id: UUID,
        user_id: UUID,
        sha: str,
        content_type: str,
        storage_path: str,
        size: int,
    ) -> dict[str, Any]:
        return {
            "id": uuid4(),
            "conversation_id": conversation_id,
            "user_id": user_id,
            "sha256": sha,
            "size_bytes": size,
            "content_type": content_type,
            "storage_path": storage_path,
        }

    @staticmethod
    def reference(record, *, name: str, sha: str) -> dict[str, str]:
        image_id = record["id"] if isinstance(record, dict) else record.id
        content_type = (
            record["content_type"] if isinstance(record, dict) else record.content_type
        )
        return {
            "name": name or "image",
            "mime": content_type,
            "image_id": str(image_id),
            "url": f"{CHAT_IMAGE_URL_PREFIX}{image_id}",
            "content_hash": sha,
        }

    def _existing_reference_for(
        self, *, user_id: UUID, sha: str, name: str
    ) -> dict[str, str] | None:
        existing = self.repository.get_by_user_and_sha(user_id, sha)
        if existing is None:
            return None
        return self.reference(existing, name=name, sha=sha)

    def load_data_url(self, image_id: UUID, user_id: UUID) -> str | None:
        record = self.repository.get_for_user(image_id, user_id)
        if record is None:
            return None
        raw = self.read_bytes(record)
        b64 = base64.b64encode(raw).decode("ascii")
        content_type = record["content_type"] if isinstance(record, dict) else record.content_type
        return f"data:{content_type};base64,{b64}"

    def read_bytes(self, record) -> bytes:
        storage_path = record["storage_path"] if isinstance(record, dict) else record.storage_path
        return (self.storage_root / storage_path).read_bytes()

    def _decode_within_cap(self, data_b64: str) -> bytes:
        raw = self._decode(data_b64)
        if len(raw) > self.max_bytes:
            raise ValueError(f"chat image {len(raw)} bytes exceeds cap {self.max_bytes}")
        return raw

    def _decode(self, data_b64: str) -> bytes:
        payload = data_b64.split(",", 1)[1] if data_b64.startswith("data:") else data_b64
        try:
            return base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError) as err:
            raise ValueError("invalid base64 image data") from err

    def _write_content_addressed(self, sha: str, content_type: str, raw: bytes) -> str:
        """Write the file unless it is there. Returns its relative path."""
        ext = _EXT_BY_MIME.get(content_type, "bin")
        rel = Path(sha[:2]) / f"{sha}.{ext}"
        _write_missing(self.storage_root / rel, raw)
        return str(rel).replace("\\", "/")


def _write_missing(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(content)
