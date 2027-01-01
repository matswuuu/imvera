"""Duplicate detection: exact (SHA-256) and near-duplicate (pHash + dHash, optionally
mirrored) grouping, a vision model's verdicts on similar pairs (`ai_check`, imported on its
own so loading this package never pulls in a model or API client), and the plan of which
redundant copies to remove.

Detection is independent of best-image ranking. Which copy stays is decided in
`removal`: the oldest copy of exact duplicates; for near and ai ones, the ranking the caller
passes in (`imvera.quality.ranking`, never imported here), else the largest picture.
Copies are only removed automatically for the methods in `deduplication.auto_remove`;
others need `imvera duplicates approve`. This package never touches files itself.
"""

from imvera.deduplication.exact import (
    FileCopy,
    StorageKey,
    keeper_sort_key,
    order_copies,
    storage_key,
)
from imvera.deduplication.near import (
    HashedImage,
    NearMatch,
    NearPair,
    group_near_duplicates,
    near_duplicate_pairs,
)
from imvera.deduplication.removal import (
    Approval,
    PendingGroup,
    RankMembers,
    Removal,
    RemovalPlan,
    SkippedFile,
    approved_file_ids,
    delete_approvals,
    is_auto_removable,
    keeper_order,
    match_methods,
    near_keeper_sort_key,
    plan_approval,
    plan_removals,
    redundant_members,
    save_approvals,
    suggested_keeper,
)
from imvera.deduplication.schema import (
    AiDuplicateCheck,
    AiVerdict,
    DuplicateGroup,
    DuplicateGroupMember,
    DuplicateKind,
    RemovalApproval,
)
from imvera.deduplication.service import (
    DuplicateReport,
    Group,
    GroupMember,
    PresentFile,
    find_duplicates,
    group_duplicates,
    group_member,
    load_groups,
    load_present_files,
    replace_groups,
    save_groups,
)

__all__ = [
    "AiDuplicateCheck",
    "AiVerdict",
    "Approval",
    "DuplicateGroup",
    "DuplicateGroupMember",
    "DuplicateKind",
    "DuplicateReport",
    "FileCopy",
    "Group",
    "GroupMember",
    "HashedImage",
    "NearMatch",
    "NearPair",
    "PendingGroup",
    "PresentFile",
    "RankMembers",
    "Removal",
    "RemovalApproval",
    "RemovalPlan",
    "SkippedFile",
    "StorageKey",
    "approved_file_ids",
    "delete_approvals",
    "find_duplicates",
    "group_duplicates",
    "group_member",
    "group_near_duplicates",
    "is_auto_removable",
    "keeper_order",
    "keeper_sort_key",
    "load_groups",
    "load_present_files",
    "match_methods",
    "near_duplicate_pairs",
    "near_keeper_sort_key",
    "order_copies",
    "plan_approval",
    "plan_removals",
    "redundant_members",
    "replace_groups",
    "save_approvals",
    "save_groups",
    "storage_key",
    "suggested_keeper",
]
