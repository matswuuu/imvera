"""Exact duplicates: files with identical bytes.

Only here may a keeper be chosen automatically: the copies are identical, so which one
stays is a matter of location, not quality.

Several paths can lead to one physical file (hardlinks, or symlinks when the scanner follows
them). Those are aliases, not copies: they take no extra space, and removing one of them
would remove nothing redundant.
"""

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class FileCopy:
    file_id: int
    path: str
    mtime_ns: int


def keeper_sort_key(copy: FileCopy) -> tuple[int, int, str]:
    """Oldest modification time first (most likely the original), then the shortest path,
    then alphabetical order, so the choice is deterministic."""
    return (copy.mtime_ns, len(copy.path), copy.path)


def order_copies(copies: Iterable[FileCopy]) -> list[FileCopy]:
    """Copies of one content, suggested keeper first."""
    return sorted(copies, key=keeper_sort_key)


type StorageKey = tuple[int, int] | tuple[str]


def storage_key(device: int, inode: int, path: str) -> StorageKey:
    """Identity of the physical file behind a path. Filesystems without inode numbers
    report 0; such paths are treated as distinct files."""
    return (device, inode) if inode else (path,)
