from __future__ import annotations

import os
import tarfile
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class TarPatchRef:
    shard: str
    member: str
    offset: int
    size: int

    def __str__(self) -> str:
        return f"{self.shard}::{self.member}"


PatchEntry = Path | TarPatchRef


def discover_patch_entries(slide_path: str | Path) -> list[PatchEntry]:
    """Discover loose images or uncompressed TAR members, never both."""
    slide_dir = Path(slide_path)
    shards = sorted(slide_dir.glob("shard-*.tar"))
    if shards:
        entries: list[PatchEntry] = []
        for shard in shards:
            with tarfile.open(shard, mode="r") as archive:
                for member in archive:
                    if (
                        member.isfile()
                        and Path(member.name).suffix.lower() in IMAGE_SUFFIXES
                    ):
                        entries.append(
                            TarPatchRef(
                                shard=str(shard),
                                member=member.name,
                                offset=member.offset_data,
                                size=member.size,
                            )
                        )
        return entries

    outputs = []
    for path in sorted(slide_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        relative = path.relative_to(slide_dir)
        if relative.parts and relative.parts[0] == "preview":
            continue
        outputs.append(path)
    return outputs


class PatchEntryReader:
    """Read patch entries with one binary shard handle per DataLoader worker."""

    def __init__(self) -> None:
        self._handles: dict[str, BinaryIO] = {}
        self._pid = os.getpid()

    def _reset_after_fork(self) -> None:
        current_pid = os.getpid()
        if current_pid == self._pid:
            return
        self.close()
        self._pid = current_pid

    def read(self, entry: PatchEntry) -> Image.Image:
        if isinstance(entry, TarPatchRef):
            self._reset_after_fork()
            handle = self._handles.get(entry.shard)
            if handle is None:
                handle = open(entry.shard, "rb")
                self._handles[entry.shard] = handle
            handle.seek(entry.offset)
            data = handle.read(entry.size)
            if len(data) != entry.size:
                raise OSError(
                    f"Short TAR member read: {len(data)}/{entry.size} bytes"
                )
            with Image.open(BytesIO(data)) as image:
                return image.convert("RGB")
        with Image.open(entry) as image:
            return image.convert("RGB")

    def close(self) -> None:
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()

    def __getstate__(self):
        return {"_handles": {}, "_pid": os.getpid()}

    def __del__(self) -> None:
        self.close()
