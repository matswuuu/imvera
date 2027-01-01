"""Which duplicates `imvera duplicates remove` may trash, and which copy stays."""

import os
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from imvera.catalog import Indexer
from imvera.config import AutoRemoveMethod, ConfigError, Settings, load_settings
from imvera.deduplication import (
    DuplicateKind,
    Group,
    GroupMember,
    RemovalPlan,
    find_duplicates,
    is_auto_removable,
    load_groups,
    plan_approval,
    plan_removals,
    save_approvals,
    save_groups,
    suggested_keeper,
)
from imvera.hashing import perceptual_params
from imvera.storage import Database

PARAMS = perceptual_params(None)

type PhotoFactory = Callable[..., Path]


def scan(db: Database, settings: Settings, root: Path) -> None:
    indexer = Indexer(settings)
    with db.session() as session:
        indexer.apply(session, indexer.plan(session, [root]))


def find_and_save(db: Database, settings: Settings) -> None:
    with db.session() as session, session.begin():
        save_groups(
            session, find_duplicates(session, settings.deduplication, perceptual_params=PARAMS)
        )


def plan(db: Database, auto_remove: Sequence[AutoRemoveMethod]) -> RemovalPlan:
    with db.session() as session, session.begin():
        return plan_removals(session, auto_remove)


@pytest.fixture
def photos_with_duplicates(
    db: Database, settings: Settings, photos: Path, make_photo: PhotoFactory
) -> Path:
    """a.jpg, an exact copy (copy/a.jpg, newer) and a smaller near-duplicate (a-small.jpg)."""
    make_photo(photos / "a.jpg", seed=1, size=(1200, 900), quality=95)
    (photos / "copy").mkdir()
    shutil.copy2(photos / "a.jpg", photos / "copy" / "a.jpg")
    os.utime(photos / "copy" / "a.jpg", ns=(1, 2_000_000_000_000_000_000))
    make_photo(photos / "a-small.jpg", seed=1, size=(600, 450), quality=60)
    make_photo(photos / "unrelated.png", seed=2)
    scan(db, settings, photos)
    find_and_save(db, settings)
    return photos


def names(root: Path, paths: Sequence[str]) -> list[str]:
    return sorted(Path(path).relative_to(root).as_posix() for path in paths)


def approve(db: Database, kind: DuplicateKind, keep: str | None = None) -> None:
    with db.session() as session, session.begin():
        (group,) = load_groups(session, kind)
        keeper = next(m for m in group.members if m.path.endswith(keep)) if keep else None
        save_approvals(session, [plan_approval(group, keeper)])


def test_exact_copies_are_removed_automatically_near_ones_await_approval(
    db: Database, photos_with_duplicates: Path
) -> None:
    result = plan(db, ["exact"])

    (removal,) = result.removals
    assert names(photos_with_duplicates, [removal.path]) == ["copy/a.jpg"]
    assert Path(removal.keeper_path).name == "a.jpg"
    assert (removal.kind, removal.approved) == (DuplicateKind.EXACT, False)

    (pending,) = result.awaiting_approval
    assert pending.group.kind is DuplicateKind.NEAR
    assert Path(pending.keeper.path).relative_to(photos_with_duplicates).as_posix() == "a.jpg"
    # The exact copy is already being removed; only the smaller picture needs approval.
    assert names(photos_with_duplicates, [m.path for m in pending.redundant]) == ["a-small.jpg"]


def test_near_duplicates_keep_the_largest_picture(
    db: Database, photos_with_duplicates: Path
) -> None:
    result = plan(db, ["exact", "near"])

    assert names(photos_with_duplicates, [r.path for r in result.removals]) == [
        "a-small.jpg",
        "copy/a.jpg",
    ]
    assert {Path(r.keeper_path).relative_to(photos_with_duplicates) for r in result.removals} == {
        Path("a.jpg")
    }
    assert result.awaiting_approval == []


@pytest.mark.usefixtures("photos_with_duplicates")
def test_nothing_is_removed_without_auto_remove_or_approval(db: Database) -> None:
    result = plan(db, [])

    assert result.removals == []
    assert sorted(p.group.kind for p in result.awaiting_approval) == [
        DuplicateKind.EXACT,
        DuplicateKind.NEAR,
    ]


def test_approved_group_is_removed_with_the_chosen_keeper(
    db: Database, photos_with_duplicates: Path
) -> None:
    approve(db, DuplicateKind.NEAR, keep="a-small.jpg")

    for auto_remove in ([], ["exact"]):
        result = plan(db, auto_remove)  # type: ignore[arg-type]

        assert names(photos_with_duplicates, [r.path for r in result.removals]) == [
            "a.jpg",
            "copy/a.jpg",
        ]
        assert all(r.approved for r in result.removals)
        assert {Path(r.keeper_path).name for r in result.removals} == {"a-small.jpg"}
        assert result.awaiting_approval == []


def test_approvals_survive_finding_groups_again(
    db: Database, settings: Settings, photos_with_duplicates: Path
) -> None:
    approve(db, DuplicateKind.NEAR)
    find_and_save(db, settings)

    result = plan(db, [])

    assert names(photos_with_duplicates, [r.path for r in result.removals]) == [
        "a-small.jpg",
        "copy/a.jpg",
    ]


def test_a_file_another_removal_keeps_is_never_removed(
    db: Database, photos_with_duplicates: Path
) -> None:
    approve(db, DuplicateKind.NEAR, keep="a-small.jpg")  # removes a.jpg and copy/a.jpg
    with db.session() as session, session.begin():
        (group,) = load_groups(session, DuplicateKind.EXACT)
        keeper = next(m for m in group.members if m.path.endswith("copy/a.jpg"))
        save_approvals(session, [plan_approval(group, keeper)])  # a.jpg now keeps copy/a.jpg

    result = plan(db, [])

    # copy/a.jpg is approved for removal but is also a.jpg's keeper, so it stays.
    assert names(photos_with_duplicates, [r.path for r in result.removals]) == ["a.jpg"]
    assert names(photos_with_duplicates, [s.path for s in result.skipped]) == ["copy/a.jpg"]


def test_approval_lapses_when_the_file_changes(
    db: Database,
    settings: Settings,
    photos_with_duplicates: Path,
    make_photo: PhotoFactory,
) -> None:
    approve(db, DuplicateKind.NEAR)
    make_photo(photos_with_duplicates / "a-small.jpg", seed=3)  # now a different picture
    scan(db, settings, photos_with_duplicates)

    result = plan(db, [])

    assert names(photos_with_duplicates, [r.path for r in result.removals]) == ["copy/a.jpg"]
    assert names(photos_with_duplicates, [s.path for s in result.skipped]) == ["a-small.jpg"]
    assert len(result.stale_approvals) == 1


def member(file_id: int, **fields: Any) -> GroupMember:
    values: dict[str, Any] = {
        "file_id": file_id,
        "image_id": file_id,
        "path": f"/p/{file_id}.jpg",
        "size_bytes": 100,
        "sha256": f"{file_id:064x}",
        "device": 1,
        "inode": file_id,
    }
    return GroupMember(**(values | fields))


def test_near_keeper_prefers_pixels_then_file_size_then_age() -> None:
    group = Group(
        DuplicateKind.NEAR,
        [
            member(1, width=800, height=600, size_bytes=900),
            member(2, width=1600, height=1200, size_bytes=500, mtime_ns=20),
            member(3, width=1600, height=1200, size_bytes=700, mtime_ns=30),
            member(4, width=1600, height=1200, size_bytes=700, mtime_ns=10),
        ],
    )

    assert suggested_keeper(group).file_id == 4


def test_mirrored_matches_need_their_own_permission() -> None:
    plain = Group(DuplicateKind.NEAR, [member(1), member(2)])
    mirrored = Group(DuplicateKind.NEAR, [member(1), member(2, mirrored=True)])
    exact = Group(DuplicateKind.EXACT, [member(1), member(2)])

    assert is_auto_removable(exact, ["exact"])
    assert not is_auto_removable(plain, ["exact"])
    assert is_auto_removable(plain, ["near"])
    assert not is_auto_removable(mirrored, ["exact", "near"])
    assert is_auto_removable(mirrored, ["near", "mirrored"])


def test_mirrored_auto_remove_requires_near() -> None:
    with pytest.raises(ConfigError, match="list 'near' too"):
        load_settings(overrides={"deduplication": {"auto_remove": ["mirrored"]}})


def test_default_auto_remove_is_exact_only() -> None:
    assert load_settings().deduplication.auto_remove == ("exact",)
