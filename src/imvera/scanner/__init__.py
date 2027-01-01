"""Filesystem scanner: finds image files under scan roots. It never reads file contents."""

from imvera.scanner.walker import ErrorHandler, FileFilter, FoundFile, WalkError, walk

__all__ = ["ErrorHandler", "FileFilter", "FoundFile", "WalkError", "walk"]
