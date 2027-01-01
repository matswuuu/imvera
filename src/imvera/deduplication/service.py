"""Find duplicate groups in the catalog, store them, and read them back.

Grouping is independent of best-image ranking (`imvera.quality.ranking`): stored
near-duplicate groups carry no keeper (`removal.suggested_keeper` picks one when needed),
and nothing here moves or deletes files.
"""

from collections import defaultdict
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from typing import NamedTuple

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from imvera.catalog import File, FileStatus, Image
from imvera.config import DeduplicationSettings
from imvera.deduplication.exact import FileCopy, StorageKey, order_copies, storage_key
from imvera.deduplication.near import HashedImage, group_near_duplicates
from imvera.deduplication.schema import DuplicateGroup, DuplicateGroupMember, DuplicateKind
from imvera.hashing import hash_to_int
from imvera.storage import utcnow


@dataclass(frozen=True, slots=True)
class GroupMember:
    file_id: int
    image_id: int
    path: str
    size_bytes: int
    sha256: str
    device: int
    inode: int
    is_keeper: bool = False
    phash_distance: int | None = None
    dhash_distance: int | None = None
    mirrored: bool = False
    mtime_ns: int = 0
    width: int | None = None
    height: int | None = None

    @property
    def storage_key(self) -> StorageKey:
        return storage_key(self.device, self.inode, self.path)

    @property
    def pixels(self) -> int:
        return (self.width or 0) * (self.height or 0)


@dataclass(frozen=True, slots=True)
class Group:
    kind: DuplicateKind
    members: list[GroupMember]
    id: int | None = None

    @property
    def keeper(self) -> GroupMember | None:
        return next((member for member in self.members if member.is_keeper), None)

    def is_alias_of_keeper(self, member: GroupMember) -> bool:
        """True for the keeper itself and every other path to the same physical file."""
        keeper = self.keeper
        return keeper is not None and member.storage_key == keeper.storage_key

    @property
    def redundant_copies(self) -> int:
        """Physical files in an exact group beyond the keeper's."""
        if self.kind is not DuplicateKind.EXACT:
            return 0
        return max(0, len({member.storage_key for member in self.members}) - 1)

    @property
    def redundant_bytes(self) -> int:
        """Space the redundant copies of an exact group take up."""
        return self.redundant_copies * self.members[0].size_bytes if self.members else 0


@dataclass(slots=True)
class DuplicateReport:
    dry_run: bool
    near_enabled: bool
    exact: list[Group] = field(default_factory=list[Group])
    near: list[Group] = field(default_factory=list[Group])
    outdated_hashes: int = 0
    """Images left out of near-duplicate detection because their perceptual hashes were
    computed by an older version or with other settings; `imvera scan` updates them."""

    @property
    def redundant_copies(self) -> int:
        return sum(group.redundant_copies for group in self.exact)

    @property
    def redundant_bytes(self) -> int:
        return sum(group.redundant_bytes for group in self.exact)


class PresentFile(NamedTuple):
    file_id: int
    image_id: int
    path: str
    size_bytes: int
    mtime_ns: int
    device: int
    inode: int
    sha256: str
    phash: str | None
    dhash: str | None
    phash_mirror: str | None
    dhash_mirror: str | None
    perceptual_params: str | None
    width: int | None = None
    height: int | None = None


def find_duplicates(
    session: Session,
    settings: DeduplicationSettings,
    *,
    perceptual_params: str,
    dry_run: bool = False,
) -> DuplicateReport:
    """Compute exact and (if enabled) near-duplicate groups over present files. Reads only.

    Near-duplicate detection only compares hashes computed as `perceptual_params` says
    (see `imvera.hashing.perceptual_params`).
    """
    return group_duplicates(
        load_present_files(session),
        settings,
        perceptual_params=perceptual_params,
        dry_run=dry_run,
    )


def load_present_files(session: Session) -> list[PresentFile]:
    """Every present file with its content hashes, ordered by image and path."""
    stmt = (
        select(
            File.id,
            File.image_id,
            File.path,
            File.size_bytes,
            File.mtime_ns,
            File.device,
            File.inode,
            Image.sha256,
            Image.phash,
            Image.dhash,
            Image.phash_mirror,
            Image.dhash_mirror,
            Image.perceptual_params,
            Image.width,
            Image.height,
        )
        .join(Image, File.image_id == Image.id)
        .where(File.status == FileStatus.PRESENT)
        .order_by(File.image_id, File.path)
    )
    return [PresentFile._make(row) for row in session.execute(stmt)]


def group_duplicates(
    files: Iterable[PresentFile],
    settings: DeduplicationSettings,
    *,
    perceptual_params: str,
    dry_run: bool = False,
) -> DuplicateReport:
    """Exact and (if enabled) near-duplicate groups among `files`. Pure computation.

    Near-duplicate detection skips images whose hashes were not computed as
    `perceptual_params` says: hashes computed differently are not comparable.
    """
    by_image: dict[int, list[PresentFile]] = defaultdict(list)
    for present in files:
        by_image[present.image_id].append(present)

    report = DuplicateReport(dry_run=dry_run, near_enabled=settings.near.enabled)
    report.exact = [
        _exact_group(files)
        for files in by_image.values()
        # Several paths to one physical file are not duplicates.
        if len({storage_key(f.device, f.inode, f.path) for f in files}) > 1
    ]
    if settings.near.enabled:
        hashed = {image_id: copies[0] for image_id, copies in by_image.items() if copies[0].phash}
        current = {
            image_id: first
            for image_id, first in hashed.items()
            if first.perceptual_params == perceptual_params
        }
        report.outdated_hashes = len(hashed) - len(current)
        report.near = _near_groups(by_image, current, settings)
    return report


def save_groups(session: Session, report: DuplicateReport) -> None:
    """Replace the stored exact and near groups with the groups in `report`. Groups of
    other kinds (ai) are left alone."""
    replace_groups(
        session, (DuplicateKind.EXACT, DuplicateKind.NEAR), [*report.exact, *report.near]
    )


def replace_groups(
    session: Session, kinds: Collection[DuplicateKind], groups: Iterable[Group]
) -> None:
    """Replace the stored groups of `kinds` with `groups` (which must be of those kinds)."""
    stale = select(DuplicateGroup.id).where(DuplicateGroup.kind.in_(list(kinds)))
    session.execute(delete(DuplicateGroupMember).where(DuplicateGroupMember.group_id.in_(stale)))
    session.execute(delete(DuplicateGroup).where(DuplicateGroup.kind.in_(list(kinds))))
    now = utcnow()
    for group in groups:
        if group.kind not in kinds:
            msg = f"a {group.kind.value} group cannot replace groups of {sorted(kinds)}"
            raise ValueError(msg)
        session.add(
            DuplicateGroup(
                kind=group.kind,
                created_at=now,
                members=[
                    DuplicateGroupMember(
                        file_id=member.file_id,
                        image_id=member.image_id,
                        is_keeper=member.is_keeper,
                        phash_distance=member.phash_distance,
                        dhash_distance=member.dhash_distance,
                        mirrored=member.mirrored,
                    )
                    for member in group.members
                ],
            )
        )


def load_groups(session: Session, kind: DuplicateKind | None = None) -> list[Group]:
    """Stored groups as of the last `save_groups`, minus members whose file has gone missing
    or holds different content since. Groups left with fewer than two members are dropped;
    run `find_duplicates` again for up-to-date groups and keepers."""
    stmt = (
        select(
            DuplicateGroup.id,
            DuplicateGroup.kind,
            DuplicateGroupMember.file_id,
            File.image_id,
            File.path,
            File.size_bytes,
            Image.sha256,
            File.device,
            File.inode,
            DuplicateGroupMember.is_keeper,
            DuplicateGroupMember.phash_distance,
            DuplicateGroupMember.dhash_distance,
            DuplicateGroupMember.mirrored,
            File.mtime_ns,
            Image.width,
            Image.height,
        )
        .join(DuplicateGroupMember, DuplicateGroupMember.group_id == DuplicateGroup.id)
        .join(File, File.id == DuplicateGroupMember.file_id)
        .join(Image, Image.id == File.image_id)
        .where(
            File.status == FileStatus.PRESENT,
            File.image_id == DuplicateGroupMember.image_id,
        )
        .order_by(
            DuplicateGroup.id,
            DuplicateGroupMember.is_keeper.desc(),
            DuplicateGroupMember.phash_distance,
            File.path,
        )
    )
    if kind is not None:
        stmt = stmt.where(DuplicateGroup.kind == kind)

    groups: dict[int, Group] = {}
    for (
        group_id,
        group_kind,
        file_id,
        image_id,
        path,
        size_bytes,
        sha256,
        device,
        inode,
        is_keeper,
        phash_distance,
        dhash_distance,
        mirrored,
        mtime_ns,
        width,
        height,
    ) in session.execute(stmt):
        group = groups.setdefault(group_id, Group(kind=group_kind, members=[], id=group_id))
        group.members.append(
            GroupMember(
                file_id=file_id,
                image_id=image_id,
                path=path,
                size_bytes=size_bytes,
                sha256=sha256,
                device=device,
                inode=inode,
                is_keeper=is_keeper,
                phash_distance=phash_distance,
                dhash_distance=dhash_distance,
                mirrored=mirrored,
                mtime_ns=mtime_ns,
                width=width,
                height=height,
            )
        )
    return [group for group in groups.values() if len(group.members) > 1]


def _exact_group(files: list[PresentFile]) -> Group:
    by_id = {present.file_id: present for present in files}
    ordered = order_copies(FileCopy(f.file_id, f.path, f.mtime_ns) for f in files)
    return Group(
        kind=DuplicateKind.EXACT,
        members=[
            group_member(by_id[copy.file_id], is_keeper=index == 0)
            for index, copy in enumerate(ordered)
        ],
    )


def _near_groups(
    by_image: dict[int, list[PresentFile]],
    comparable: dict[int, PresentFile],
    settings: DeduplicationSettings,
) -> list[Group]:
    """Near-duplicate groups among the `comparable` images (one file of each)."""
    hashed = [
        HashedImage(
            image_id,
            hash_to_int(first.phash),
            hash_to_int(first.dhash),
            _optional_int(first.phash_mirror),
            _optional_int(first.dhash_mirror),
        )
        for image_id, first in sorted(comparable.items())
        if first.phash is not None and first.dhash is not None
    ]
    matches = group_near_duplicates(
        hashed,
        phash_max_distance=settings.near.phash_max_distance,
        dhash_max_distance=settings.near.dhash_max_distance,
        match_mirrored=settings.near.match_mirrored,
    )
    return [
        Group(
            kind=DuplicateKind.NEAR,
            members=[
                group_member(
                    present,
                    phash_distance=match.phash_distance,
                    dhash_distance=match.dhash_distance,
                    mirrored=match.mirrored,
                )
                for match in group
                for present in by_image[match.image_id]
            ],
        )
        for group in matches
    ]


def _optional_int(value: str | None) -> int | None:
    return None if value is None else hash_to_int(value)


def group_member(
    present: PresentFile,
    *,
    is_keeper: bool = False,
    phash_distance: int | None = None,
    dhash_distance: int | None = None,
    mirrored: bool = False,
) -> GroupMember:
    """The group member for one present file."""
    return GroupMember(
        file_id=present.file_id,
        image_id=present.image_id,
        path=present.path,
        size_bytes=present.size_bytes,
        sha256=present.sha256,
        device=present.device,
        inode=present.inode,
        is_keeper=is_keeper,
        phash_distance=phash_distance,
        dhash_distance=dhash_distance,
        mirrored=mirrored,
        mtime_ns=present.mtime_ns,
        width=present.width,
        height=present.height,
    )
