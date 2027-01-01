"""ExifTool wrapper. All EXIF/XMP reads (and, later, writes) go through the exiftool binary."""

import json
import logging
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from imvera.errors import ImveraError

logger = logging.getLogger(__name__)

# Files per exiftool invocation; keeps command lines well under ARG_MAX.
_MAX_FILES_PER_CALL = 200
_BASE_TIMEOUT_S = 60.0
_PER_FILE_TIMEOUT_S = 2.0


class ExifToolError(ImveraError):
    pass


class ExifTool:
    """Reads metadata by running `exiftool -json` over batches of files."""

    def __init__(self, executable: str = "exiftool") -> None:
        resolved = shutil.which(executable)
        if resolved is None:
            msg = (
                f"ExifTool not found ({executable!r}). Install it, point `metadata.exiftool` "
                "at it, or set `metadata.read_exif: false`."
            )
            raise ExifToolError(msg)
        self.executable = resolved

    def version(self) -> str:
        result = self._run(["-ver"], timeout=_BASE_TIMEOUT_S)
        return result.stdout.decode().strip()

    def read(self, paths: Sequence[Path], tags: Sequence[str]) -> dict[Path, dict[str, Any]]:
        """Read `tags` from each file. Files ExifTool cannot read are missing from the result
        or carry an "Error" key."""
        results: dict[Path, dict[str, Any]] = {}
        for start in range(0, len(paths), _MAX_FILES_PER_CALL):
            results.update(self._read_chunk(paths[start : start + _MAX_FILES_PER_CALL], tags))
        return results

    def _read_chunk(self, paths: Sequence[Path], tags: Sequence[str]) -> dict[Path, dict[str, Any]]:
        if not paths:
            return {}
        for path in paths:
            # Absolute paths start with "/", so exiftool never mistakes one for an option.
            if not path.is_absolute():
                msg = f"exiftool needs absolute paths, got {path}"
                raise ValueError(msg)
        # When tags are named, ExifTool only reports those; ask for its Error tag explicitly.
        wanted = dict.fromkeys([*tags, "Error"])
        args = ["-json", "-n", "-fast", "-charset", "filename=utf8", *(f"-{tag}" for tag in wanted)]
        timeout = _BASE_TIMEOUT_S + _PER_FILE_TIMEOUT_S * len(paths)
        # Exit status 1 only means some files failed; their errors are in the JSON.
        result = self._run([*args, *map(str, paths)], timeout=timeout)
        stdout = result.stdout.decode("utf-8", "replace").strip()
        if not stdout:
            if result.returncode not in (0, 1):
                raise ExifToolError(_failure_message(result))
            return {}
        try:
            entries: object = json.loads(stdout)
        except json.JSONDecodeError as exc:
            msg = f"exiftool returned invalid JSON: {exc}"
            raise ExifToolError(msg) from exc
        if not isinstance(entries, list):
            msg = "exiftool returned unexpected JSON (expected a list)"
            raise ExifToolError(msg)

        results: dict[Path, dict[str, Any]] = {}
        for entry in entries:
            if isinstance(entry, dict) and isinstance(source := entry.get("SourceFile"), str):
                results[Path(source)] = {str(k): v for k, v in entry.items() if k != "SourceFile"}
        return results

    def _run(self, args: list[str], *, timeout: float) -> subprocess.CompletedProcess[bytes]:
        try:
            return subprocess.run(  # noqa: S603 - fixed executable, no shell
                [self.executable, *args],
                capture_output=True,
                timeout=timeout,
                check=False,
                stdin=subprocess.DEVNULL,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            msg = f"Running exiftool failed: {exc}"
            raise ExifToolError(msg) from exc


def _failure_message(result: subprocess.CompletedProcess[bytes]) -> str:
    stderr = result.stderr.decode("utf-8", "replace").strip()
    return f"exiftool exited with status {result.returncode}: {stderr or 'no output'}"
