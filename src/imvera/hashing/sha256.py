"""SHA-256 content hashes: the identity of an image's bytes."""

import hashlib
from pathlib import Path

DEFAULT_CHUNK_SIZE = 1 << 20


def sha256_file(path: Path | str, chunk_size: int = DEFAULT_CHUNK_SIZE) -> str:
    """Hex SHA-256 of the file's contents, read in `chunk_size` pieces."""
    digest = hashlib.sha256()
    buffer = bytearray(chunk_size)
    view = memoryview(buffer)
    with Path(path).open("rb", buffering=0) as stream:
        while read := stream.readinto(view):
            digest.update(view[:read])
    return digest.hexdigest()
