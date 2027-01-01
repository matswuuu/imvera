"""The catalog: what images exist and where.

It must keep working with every AI model removed, so nothing here imports `tagging`,
`quality` or ML runtimes (enforced by tests/test_architecture.py).
"""

from imvera.catalog.indexer import (
    ChangeKind,
    ContentChange,
    ContentChangeHook,
    FileFailure,
    Indexer,
    PlannedFile,
    Relink,
    ScanPlan,
    ScanReport,
    ScanRootError,
    resolve_roots,
)
from imvera.catalog.queries import (
    CatalogStats,
    catalog_path_candidates,
    catalog_stats,
    find_files,
    present_files,
)
from imvera.catalog.schema import File, FileStatus, Image

__all__ = [
    "CatalogStats",
    "ChangeKind",
    "ContentChange",
    "ContentChangeHook",
    "File",
    "FileFailure",
    "FileStatus",
    "Image",
    "Indexer",
    "PlannedFile",
    "Relink",
    "ScanPlan",
    "ScanReport",
    "ScanRootError",
    "catalog_path_candidates",
    "catalog_stats",
    "find_files",
    "present_files",
    "resolve_roots",
]
