"""Content-addressed storage for chat image bytes (serve-by-reference)."""

from __future__ import annotations

import base64
import binascii
import hashlib
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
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
    """Validated bytes and metadata for an image awaiting its transaction."""

    name: str
    sha256: str
    record: dict[str, Any]
    storage_root: Path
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
        image = self.stage(
            conversation_id=conversation_id, user_id=user_id, mime=mime, data_b64=data_b64,
            name=name,
        )
        try:
            with self.repository.session_factory() as session, session.begin():
                (record,) = self.insert_staged(session, [image])
                reference = self.reference(record, name=image.name, sha=image.sha256)
        except BaseException:
            self.discard(image)
            raise
        return reference

    def stage(
        self, *, conversation_id: UUID, user_id: UUID, mime: str, data_b64: str, name: str
    ) -> StagedImage:
        """Validate bytes before opening the image transaction."""
        payload = data_b64.split(",", 1)[1] if data_b64.startswith("data:") else data_b64
        try:
            raw = base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError) as err:
            raise ValueError("invalid base64 image data") from err
        if len(raw) > self.max_bytes:
            raise ValueError(f"chat image {len(raw)} bytes exceeds cap {self.max_bytes}")
        sha = hashlib.sha256(raw).hexdigest()
        content_type = mime if mime.startswith("image/") else "image/png"
        ext = _EXT_BY_MIME.get(content_type, "bin")
        return StagedImage(
            name=name,
            sha256=sha,
            record={
                "id": uuid4(),
                "conversation_id": conversation_id,
                "user_id": user_id,
                "sha256": sha,
                "size_bytes": len(raw),
                "content_type": content_type,
                "storage_path": f"{sha[:2]}/{sha}.{ext}",
            },
            storage_root=self.storage_root,
            content=raw,
        )

    @staticmethod
    def insert_staged(session: Session, images: Sequence[StagedImage]) -> list[ChatImage]:
        """Save bytes under the same lock as their ownership rows."""
        ChatImageRepository.hold_contents(session, [image.sha256 for image in images])
        rows = []
        for image in images:
            row = ChatImageRepository.insert_in_session(session, image.record)
            rows.append(row)
            path = image.storage_root / row.storage_path
            try:
                with path.open("rb") as existing:
                    if existing.read(len(image.content) + 1) == image.content:
                        continue
            except FileNotFoundError:
                pass
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent, prefix=".upload-") as upload_dir:
                temporary_path = Path(upload_dir) / path.name
                with temporary_path.open("wb") as temp:
                    temp.write(image.content)
                    temp.flush()
                    os.fsync(temp.fileno())
                temporary_path.replace(path)
        return rows

    def discard(self, staged: StagedImage) -> None:
        """Remove a file left by a rollback if nothing committed references it."""
        storage_path = staged.record["storage_path"]
        path = staged.storage_root / storage_path
        if path.is_file():
            self.repository.remove_unreferenced(
                staged.sha256, storage_path, lambda: path.unlink(missing_ok=True)
            )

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
