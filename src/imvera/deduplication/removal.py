"""Decide which duplicate files may go to the trash, and which file of each group stays.

This module only decides; moving files is the `trash` package's job (the CLI wires them).
A redundant copy is removed when its group was found by a method listed in
`deduplication.auto_remove`, or when a person approved it (`imvera duplicates approve`).

Which copy of a near or ai group stays is a best-copy ranking (`imvera.quality.ranking`,
ordered by `deduplication.keeper.order`) that the caller passes in as `rank`; without one,
the largest picture stays. Exact groups keep their stored keeper (the oldest copy).

Every plan keeps these invariants:
- each removal names a keeper that is present in the catalog and that the same plan does
  not remove;
- paths to the keeper's own physical file (hardlinks) are never removed.
"""

from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field

from sqlalchemy import delete, select
from sqlalchemy.orm import Session, aliased

from imvera.catalog import File, FileStatus, Image
from imvera.config import AutoRemoveMethod
from imvera.deduplication.exact import FileCopy, StorageKey, keeper_sort_key, storage_key
from imvera.deduplication.schema import DuplicateKind, RemovalApproval
from imvera.deduplication.service import Group, GroupMember, load_groups
from imvera.storage import utcnow

type RankMembers = Callable[[Sequence[GroupMember]], list[GroupMember]]
"""Orders the members of a near or ai group best keeper first; ties must keep their input
order (`imvera.quality.KeeperRanking.rank`)."""


@dataclass(frozen=True, slots=True)
class Removal:
    """One file to move to the trash, and the file that keeps its picture."""

    file_id: int
    image_id: int
    path: str
    sha256: str
    size_bytes: int
    storage_key: StorageKey
    keeper_file_id: int
    keeper_image_id: int
    keeper_path: str
    keeper_size_bytes: int
    keeper_storage_key: StorageKey
    kind: DuplicateKind
    approved: bool
    """True if a person approved it; False if `deduplication.auto_remove` allowed it."""

    @property
    def reason(self) -> str:
        how = "approved" if self.approved else "automatic"
        return f"{self.kind.value} duplicate of {self.keeper_path} ({how})"


@dataclass(frozen=True, slots=True)
class SkippedFile:
    path: str
    reason: str


@dataclass(frozen=True, slots=True)
class PendingGroup:
    """A group whose redundant copies need approval before they can be removed."""

    group: Group
    keeper: GroupMember
    redundant: list[GroupMember]


@dataclass(slots=True)
class RemovalPlan:
    removals: list[Removal] = field(default_factory=list[Removal])
    awaiting_approval: list[PendingGroup] = field(default_factory=list[PendingGroup])
    skipped: list[SkippedFile] = field(default_factory=list[SkippedFile])
    stale_approvals: list[int] = field(default_factory=list[int])
    """Files whose approvals no longer hold (the file or its keeper changed, or the file
    is already gone); `delete_approvals` should drop them."""

    @property
    def removed_bytes(self) -> int:
        return sum(removal.size_bytes for removal in self.removals)


def match_methods(group: Group) -> frozenset[AutoRemoveMethod]:
    """The `deduplication.auto_remove` methods a group's matches relied on."""
    if group.kind is DuplicateKind.EXACT:
        return frozenset({"exact"})
    if group.kind is DuplicateKind.AI:
        return frozenset({"ai"})
    if any(member.mirrored for member in group.members):
        return frozenset({"near", "mirrored"})
    return frozenset({"near"})


def is_auto_removable(group: Group, auto_remove: Collection[AutoRemoveMethod]) -> bool:
    return match_methods(group) <= frozenset(auto_remove)


def near_keeper_sort_key(member: GroupMember) -> tuple[int, int, int, int, str]:
    """Most pixels first, then the largest file, then the exact-duplicate rule (oldest,
    shortest path, alphabetical), so the choice is deterministic."""
    return (-member.pixels, -member.size_bytes, *_copy_key(member))


def keeper_order(group: Group, rank: RankMembers | None = None) -> list[GroupMember]:
    """Members of a group, best keeper first. Exact groups put their stored keeper first;
    near and ai groups follow `rank`, with the largest picture first among ties."""
    if group.kind is DuplicateKind.EXACT:
        return sorted(group.members, key=lambda m: (not m.is_keeper, *_copy_key(m)))
    ordered = sorted(group.members, key=near_keeper_sort_key)
    return rank(ordered) if rank is not None else ordered


def suggested_keeper(group: Group, rank: RankMembers | None = None) -> GroupMember:
    return keeper_order(group, rank)[0]


def redundant_members(group: Group, keeper: GroupMember) -> list[GroupMember]:
    """Members to remove so that only `keeper` (and other paths to its file) stays."""
    return [member for member in group.members if member.storage_key != keeper.storage_key]


def plan_removals(
    session: Session,
    auto_remove: Collection[AutoRemoveMethod],
    rank: RankMembers | None = None,
) -> RemovalPlan:
    """What `imvera duplicates remove` would trash, from the stored groups and the
    approvals; `rank` picks the keepers of near and ai groups. Reads only."""
    plan = RemovalPlan()
    candidates: dict[int, Removal] = {}
    for removal in _approved_removals(session, plan):
        candidates.setdefault(removal.file_id, removal)

    groups = load_groups(session)
    # Near groups first: their keeper is then also kept when it has exact copies.
    groups.sort(key=lambda group: group.kind is DuplicateKind.EXACT)
    manual: list[Group] = []
    for group in groups:
        if not is_auto_removable(group, auto_remove):
            manual.append(group)
            continue
        keeper = _keeper_in_context(group, candidates, rank)
        if keeper is None:
            continue
        for member in redundant_members(group, keeper):
            if member.file_id not in candidates:
                candidates[member.file_id] = _removal(member, keeper, group.kind, approved=False)

    for group in manual:
        keeper = _keeper_in_context(group, candidates, rank) or suggested_keeper(group, rank)
        pending = [
            member
            for member in redundant_members(group, keeper)
            if member.file_id not in candidates
        ]
        if pending:
            plan.awaiting_approval.append(PendingGroup(group, keeper, pending))

    # Safety net: never remove a file that another removal relies on as its keeper.
    keeper_ids = {removal.keeper_file_id for removal in candidates.values()}
    keeper_keys = {removal.keeper_storage_key for removal in candidates.values()}
    for removal in candidates.values():
        if removal.file_id in keeper_ids or removal.storage_key in keeper_keys:
            plan.skipped.append(
                SkippedFile(removal.path, "kept: another removal keeps it as the original")
            )
        else:
            plan.removals.append(removal)
    plan.removals.sort(key=lambda removal: removal.path)
    return plan


@dataclass(frozen=True, slots=True)
class Approval:
    group: Group
    keeper: GroupMember
    redundant: list[GroupMember]


def plan_approval(
    group: Group, keeper: GroupMember | None = None, rank: RankMembers | None = None
) -> Approval:
    """Approve removing every copy in `group` except `keeper` (default: the suggested one,
    by `rank`) and other paths to the keeper's file."""
    chosen = keeper or suggested_keeper(group, rank)
    if chosen not in group.members:
        msg = f"{chosen.path} is not in duplicate group #{group.id}"
        raise ValueError(msg)
    return Approval(group, chosen, redundant_members(group, chosen))


def save_approvals(session: Session, approvals: Iterable[Approval]) -> int:
    """Store approvals, replacing earlier ones for the same files. Returns the file count."""
    now = utcnow()
    count = 0
    for approval in approvals:
        for member in approval.redundant:
            session.merge(
                RemovalApproval(
                    file_id=member.file_id,
                    image_id=member.image_id,
                    keeper_file_id=approval.keeper.file_id,
                    keeper_image_id=approval.keeper.image_id,
                    kind=approval.group.kind,
                    approved_at=now,
                )
            )
            count += 1
    return count


def delete_approvals(session: Session, file_ids: Iterable[int] | None = None) -> int:
    """Drop the approvals to remove `file_ids` (all approvals if None). Returns how many."""
    stmt = delete(RemovalApproval)
    if file_ids is not None:
        ids = list(file_ids)
        if not ids:
            return 0
        stmt = stmt.where(RemovalApproval.file_id.in_(ids))
    result = session.execute(stmt.execution_options(synchronize_session=False))
    return int(getattr(result, "rowcount", 0) or 0)


def approved_file_ids(session: Session) -> set[int]:
    return set(session.scalars(select(RemovalApproval.file_id)))


def _copy_key(member: GroupMember) -> tuple[int, int, str]:
    return keeper_sort_key(FileCopy(member.file_id, member.path, member.mtime_ns))


def _keeper_in_context(
    group: Group, candidates: dict[int, Removal], rank: RankMembers | None
) -> GroupMember | None:
    """The keeper for `group` given removals already planned: a member some removal
    already keeps, else the best member not already being removed. None when every
    member is already being removed."""
    kept = {removal.keeper_file_id for removal in candidates.values()}
    ordered = keeper_order(group, rank)
    return next((m for m in ordered if m.file_id in kept), None) or next(
        (m for m in ordered if m.file_id not in candidates), None
    )


def _removal(
    member: GroupMember, keeper: GroupMember, kind: DuplicateKind, *, approved: bool
) -> Removal:
    return Removal(
        file_id=member.file_id,
        image_id=member.image_id,
        path=member.path,
        sha256=member.sha256,
        size_bytes=member.size_bytes,
        storage_key=member.storage_key,
        keeper_file_id=keeper.file_id,
        keeper_image_id=keeper.image_id,
        keeper_path=keeper.path,
        keeper_size_bytes=keeper.size_bytes,
        keeper_storage_key=keeper.storage_key,
        kind=kind,
        approved=approved,
    )


def _approved_removals(session: Session, plan: RemovalPlan) -> list[Removal]:
    """Approvals that still hold; records the others in `plan`."""
    target = aliased(File)
    keeper = aliased(File)
    rows = session.execute(
        select(RemovalApproval, target, keeper, Image.sha256)
        .join(target, target.id == RemovalApproval.file_id)
        .join(keeper, keeper.id == RemovalApproval.keeper_file_id)
        .join(Image, Image.id == target.image_id)
        .order_by(target.path)
    ).all()

    removals: list[Removal] = []
    for approval, file, kept, sha256 in rows:
        if file.status in (FileStatus.TRASHED, FileStatus.DELETED):
            plan.stale_approvals.append(file.id)  # already removed
        elif file.image_id != approval.image_id or kept.image_id != approval.keeper_image_id:
            plan.stale_approvals.append(file.id)
            plan.skipped.append(
                SkippedFile(file.path, "it or its keeper changed since it was approved")
            )
        elif file.status is not FileStatus.PRESENT:
            plan.skipped.append(SkippedFile(file.path, f"file is {file.status.value}"))
        elif kept.status is not FileStatus.PRESENT:
            plan.skipped.append(
                SkippedFile(file.path, f"its keeper {kept.path} is {kept.status.value}")
            )
        else:
            removals.append(
                Removal(
                    file_id=file.id,
                    image_id=file.image_id,
                    path=file.path,
                    sha256=sha256,
                    size_bytes=file.size_bytes,
                    storage_key=storage_key(file.device, file.inode, file.path),
                    keeper_file_id=kept.id,
                    keeper_image_id=kept.image_id,
                    keeper_path=kept.path,
                    keeper_size_bytes=kept.size_bytes,
                    keeper_storage_key=storage_key(kept.device, kept.inode, kept.path),
                    kind=approval.kind,
                    approved=True,
                )
            )
    return removals
