"""The trash: where imvera moves files it removes.

Nothing is deleted right away. Removed files wait in `trash.directory`, can be moved back
with `imvera restore`, and are deleted for good by `imvera trash purge` once
`trash.retention` has passed, and only while another copy of the picture is present.
Every move and deletion is checked by SHA-256 and written to the `audit_log` table.
"""

from imvera.trash.files import FileOperationError, MoveResult, delete_verified, move_verified
from imvera.trash.schema import AuditAction, AuditLogEntry, TrashItem, TrashStatus
from imvera.trash.service import (
    PurgeCheck,
    Trash,
    TrashRequest,
    find_items,
    list_items,
    purge_checks,
)

__all__ = [
    "AuditAction",
    "AuditLogEntry",
    "FileOperationError",
    "MoveResult",
    "PurgeCheck",
    "Trash",
    "TrashItem",
    "TrashRequest",
    "TrashStatus",
    "delete_verified",
    "find_items",
    "list_items",
    "move_verified",
    "purge_checks",
]
