import os
import random
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from PIL import Image, ImageOps

from imvera.catalog import Indexer
from imvera.config import Settings
from imvera.deduplication import (
    DuplicateKind,
    FileCopy,
    HashedImage,
    NearMatch,
    PresentFile,
    find_duplicates,
    group_duplicates,
    group_near_duplicates,
    load_groups,
    order_copies,
    save_groups,
)
from imvera.hashing import perceptual_params
from imvera.storage import Database

PARAMS = perceptual_params(None)

type PhotoFactory = Callable[..., Path]


def test_keeper_is_the_oldest_then_shortest_path() -> None:
    copies = [
        FileCopy(1, "/photos/backup/a.jpg", mtime_ns=200),
        FileCopy(2, "/photos/z/a.jpg", mtime_ns=100),
        FileCopy(3, "/photos/a.jpg", mtime_ns=100),
    ]

    assert [c.file_id for c in order_copies(copies)] == [3, 2, 1]


def test_near_groups_require_both_hashes_within_thresholds() -> None:
    images = [
        HashedImage(1, phash=0b0000, dhash=0b0000),
        HashedImage(2, phash=0b0011, dhash=0b0001),  # phash 2, dhash 1 from #1
        HashedImage(3, phash=0b0001, dhash=0b1111),  # phash 1 but dhash 4 from #1
        HashedImage(4, phash=0xFFFF_FFFF, dhash=0),  # far away
    ]

    groups = group_near_duplicates(images, phash_max_distance=2, dhash_max_distance=2)

    assert [[m.image_id for m in group] for group in groups] == [[1, 2]]
    assert [(m.phash_distance, m.dhash_distance) for m in groups[0]] == [(0, 0), (2, 1)]


def test_near_groups_are_connected_components() -> None:
    # 1~2 and 2~3, but 1 and 3 are 4 bits apart: still one group.
    images = [
        HashedImage(1, phash=0b0000, dhash=0),
        HashedImage(2, phash=0b0011, dhash=0),
        HashedImage(3, phash=0b1111, dhash=0),
        HashedImage(4, phash=0xFF00_0000, dhash=0),
        HashedImage(5, phash=0xFF00_0001, dhash=0),
    ]

    groups = group_near_duplicates(images, phash_max_distance=2, dhash_max_distance=0)

    assert [[m.image_id for m in group] for group in groups] == [[1, 2, 3], [4, 5]]
    assert groups[0][2].phash_distance == 4  # measured to the anchor, not the neighbour


def test_near_grouping_handles_many_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    import imvera.deduplication.near as near

    monkeypatch.setattr(near, "_BLOCK_ELEMENTS", 7)  # forces several row blocks
    images = [HashedImage(i, phash=(i // 2) << 20, dhash=0) for i in range(10)]

    groups = group_near_duplicates(images, phash_max_distance=0, dhash_max_distance=0)

    assert [[m.image_id for m in group] for group in groups] == [
        [0, 1],
        [2, 3],
        [4, 5],
        [6, 7],
        [8, 9],
    ]


def test_near_grouping_of_fewer_than_two_images() -> None:
    assert group_near_duplicates([], phash_max_distance=5, dhash_max_distance=5) == []
    one = [HashedImage(1, 0, 0)]
    assert group_near_duplicates(one, phash_max_distance=5, dhash_max_distance=5) == []


def scan(db: Database, settings: Settings, root: Path) -> None:
    indexer = Indexer(settings)
    with db.session() as session:
        indexer.apply(session, indexer.plan(session, [root]))


@pytest.fixture
def scanned(
    db: Database,
    settings: Settings,
    photos: Path,
    make_photo: PhotoFactory,
) -> Path:
    make_photo(photos / "a.jpg", seed=1, size=(1200, 900), quality=95)
    (photos / "copy").mkdir()
    shutil.copy2(photos / "a.jpg", photos / "copy" / "a.jpg")
    os.utime(photos / "copy" / "a.jpg", ns=(1, 2_000_000_000_000_000_000))  # newer copy
    # The same picture at a lower resolution and quality: a near-duplicate.
    make_photo(photos / "a-small.jpg", seed=1, size=(600, 450), quality=60)
    make_photo(photos / "unrelated.png", seed=2)
    scan(db, settings, photos)
    return photos


def test_find_save_and_load_groups(db: Database, settings: Settings, scanned: Path) -> None:
    with db.session() as session:
        report = find_duplicates(session, settings.deduplication, perceptual_params=PARAMS)

    (exact,) = report.exact
    assert [(Path(m.path).relative_to(scanned).as_posix(), m.is_keeper) for m in exact.members] == [
        ("a.jpg", True),
        ("copy/a.jpg", False),
    ]
    assert report.redundant_bytes == exact.members[1].size_bytes

    (near,) = report.near
    assert sorted(Path(m.path).name for m in near.members) == ["a-small.jpg", "a.jpg", "a.jpg"]
    assert not any(m.is_keeper for m in near.members)

    with db.session() as session, session.begin():
        save_groups(session, report)
    with db.session() as session:
        stored = load_groups(session)
        stored_exact = load_groups(session, DuplicateKind.EXACT)

    assert [g.kind for g in stored] == [DuplicateKind.EXACT, DuplicateKind.NEAR]
    assert all(g.id is not None for g in stored)
    assert [m.path for m in stored_exact[0].members] == [m.path for m in exact.members]


@pytest.mark.usefixtures("scanned")
def test_saving_replaces_previous_groups(db: Database, settings: Settings) -> None:
    with db.session() as session, session.begin():
        report = find_duplicates(session, settings.deduplication, perceptual_params=PARAMS)
        save_groups(session, report)
        save_groups(session, report)

    with db.session() as session:
        assert len(load_groups(session)) == 2


@pytest.mark.usefixtures("scanned")
def test_near_detection_can_be_disabled(db: Database, settings: Settings) -> None:
    disabled = settings.deduplication.model_copy(
        update={"near": settings.deduplication.near.model_copy(update={"enabled": False})}
    )
    with db.session() as session:
        report = find_duplicates(session, disabled, perceptual_params=PARAMS)

    assert len(report.exact) == 1
    assert report.near == []
    assert not report.near_enabled


def test_missing_files_are_not_duplicates(db: Database, settings: Settings, scanned: Path) -> None:
    (scanned / "copy" / "a.jpg").unlink()
    scan(db, settings, scanned)

    with db.session() as session:
        report = find_duplicates(session, settings.deduplication, perceptual_params=PARAMS)

    assert report.exact == []


def test_identical_hashes_form_one_group_even_at_distance_zero() -> None:
    images = [HashedImage(i, phash=0, dhash=0) for i in (5, 3, 9)] + [HashedImage(7, 1 << 40, 0)]

    groups = group_near_duplicates(images, phash_max_distance=0, dhash_max_distance=0)

    assert [[m.image_id for m in group] for group in groups] == [[5, 3, 9]]


def test_hardlinks_alone_are_not_duplicates(
    db: Database, settings: Settings, photos: Path, make_photo: PhotoFactory
) -> None:
    make_photo(photos / "a.jpg", seed=1)
    os.link(photos / "a.jpg", photos / "a-link.jpg")
    scan(db, settings, photos)

    with db.session() as session:
        report = find_duplicates(session, settings.deduplication, perceptual_params=PARAMS)

    assert report.exact == []
    assert report.redundant_bytes == 0


def test_hardlinks_of_the_keeper_are_not_redundant(
    db: Database, settings: Settings, photos: Path, make_photo: PhotoFactory
) -> None:
    make_photo(photos / "a.jpg", seed=1)
    os.link(photos / "a.jpg", photos / "b-link.jpg")
    shutil.copy2(photos / "a.jpg", photos / "c-copy.jpg")
    os.utime(photos / "c-copy.jpg", ns=(1, 2_000_000_000_000_000_000))  # newer: not the keeper
    scan(db, settings, photos)

    with db.session() as session:
        (group,) = find_duplicates(session, settings.deduplication, perceptual_params=PARAMS).exact

    roles = {Path(m.path).name: (m.is_keeper, group.is_alias_of_keeper(m)) for m in group.members}
    assert roles == {
        "a.jpg": (True, True),
        "b-link.jpg": (False, True),
        "c-copy.jpg": (False, False),
    }
    assert group.redundant_copies == 1
    assert group.redundant_bytes == (photos / "a.jpg").stat().st_size


def test_paths_without_inode_numbers_count_as_separate_files(settings: Settings) -> None:
    files = [
        PresentFile(i, 1, f"/x/{i}.jpg", 10, i, 0, 0, "f" * 64, None, None, None, None, None)
        for i in range(2)
    ]

    (group,) = group_duplicates(files, settings.deduplication, perceptual_params=PARAMS).exact

    assert group.redundant_copies == 1


def test_stored_groups_drop_members_that_changed(
    db: Database, settings: Settings, scanned: Path, make_photo: PhotoFactory
) -> None:
    with db.session() as session, session.begin():
        save_groups(
            session, find_duplicates(session, settings.deduplication, perceptual_params=PARAMS)
        )

    copy = scanned / "copy" / "a.jpg"
    make_photo(copy, seed=50)
    os.utime(copy, ns=(1, 2_100_000_000_000_000_000))
    scan(db, settings, scanned)
    with db.session() as session:
        stored = load_groups(session)

    # The exact pair lost a member, so it is gone; the near group still has two images.
    assert [group.kind for group in stored] == [DuplicateKind.NEAR]
    assert str(copy) not in {member.path for member in stored[0].members}


def ids(groups: list[list[NearMatch]]) -> list[list[int]]:
    return [[m.image_id for m in group] for group in groups]


def test_mirror_hashes_match_only_when_enabled() -> None:
    images = [
        HashedImage(1, phash=0b0000, dhash=0b0000, phash_mirror=0xF0F0, dhash_mirror=0xFF00),
        # A flipped copy of #1: its own hashes are close to #1's mirror hashes.
        HashedImage(2, phash=0xF0F1, dhash=0xFF00, phash_mirror=0b0001, dhash_mirror=0b0000),
        HashedImage(3, phash=0xFFFF_0000, dhash=0xFFFF_0000),  # no mirror hashes
    ]

    plain = group_near_duplicates(images, phash_max_distance=2, dhash_max_distance=2)
    groups = group_near_duplicates(
        images, phash_max_distance=2, dhash_max_distance=2, match_mirrored=True
    )

    assert plain == []
    assert groups == [[NearMatch(1, 0, 0), NearMatch(2, 1, 0, mirrored=True)]]


def test_mirror_matches_are_found_in_either_direction() -> None:
    """Only the second image has mirror hashes; the pair still matches."""
    images = [
        HashedImage(1, phash=0xF0F0, dhash=0xFF00),
        HashedImage(2, phash=0b0000, dhash=0b0000, phash_mirror=0xF0F0, dhash_mirror=0xFF00),
    ]

    groups = group_near_duplicates(
        images, phash_max_distance=0, dhash_max_distance=0, match_mirrored=True
    )

    assert groups == [[NearMatch(1, 0, 0), NearMatch(2, 0, 0, mirrored=True)]]


def test_mirror_against_mirror_is_not_a_match() -> None:
    images = [
        HashedImage(1, phash=0, dhash=0, phash_mirror=0xABC, dhash_mirror=0xABC),
        HashedImage(2, phash=0xFFFF, dhash=0xFFFF, phash_mirror=0xABC, dhash_mirror=0xABC),
    ]

    groups = group_near_duplicates(
        images, phash_max_distance=1, dhash_max_distance=1, match_mirrored=True
    )

    assert groups == []


def reference_groups(
    images: Sequence[HashedImage], phash_max: int, dhash_max: int, mirrored: bool
) -> list[list[int]]:
    """Brute-force grouping straight from the definition, for comparison."""

    def close(p1: int, d1: int, p2: int | None, d2: int | None) -> bool:
        if p2 is None or d2 is None:
            return False
        return (p1 ^ p2).bit_count() <= phash_max and (d1 ^ d2).bit_count() <= dhash_max

    def match(a: HashedImage, b: HashedImage) -> bool:
        return close(a.phash, a.dhash, b.phash, b.dhash) or (
            mirrored
            and (
                close(a.phash, a.dhash, b.phash_mirror, b.dhash_mirror)
                or close(b.phash, b.dhash, a.phash_mirror, a.dhash_mirror)
            )
        )

    group_of = list(range(len(images)))
    for i in range(len(images)):
        for j in range(i + 1, len(images)):
            if match(images[i], images[j]):
                old, new = max(group_of[i], group_of[j]), min(group_of[i], group_of[j])
                group_of = [new if g == old else g for g in group_of]
    groups: dict[int, list[int]] = {}
    for index, group in enumerate(group_of):
        groups.setdefault(group, []).append(images[index].image_id)
    return [members for members in groups.values() if len(members) > 1]


def clustered_images(seed: int, count: int) -> list[HashedImage]:
    """Random hashes with many near copies (some flipped), like a burst-heavy collection."""
    rng = random.Random(seed)

    def jitter(value: int, bits: int) -> int:
        for _ in range(rng.randrange(bits + 1)):
            value ^= 1 << rng.randrange(64)
        return value

    images: list[HashedImage] = []
    while len(images) < count:
        phash, dhash = rng.getrandbits(64), rng.getrandbits(64)
        phash_mirror, dhash_mirror = rng.getrandbits(64), rng.getrandbits(64)
        for _ in range(rng.randrange(1, 5)):
            own = (
                jitter(phash, 5),
                jitter(dhash, 7),
                jitter(phash_mirror, 5),
                jitter(dhash_mirror, 7),
            )
            if rng.random() < 0.3:  # a flipped copy
                own = (own[2], own[3], own[0], own[1])
            images.append(HashedImage(len(images), *own))
    return images


@pytest.mark.parametrize("strategy", ["exhaustive", "block index"])
@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize(("phash_max", "dhash_max"), [(6, 8), (3, 3), (9, 4), (0, 0)])
def test_both_strategies_match_the_definition(
    monkeypatch: pytest.MonkeyPatch,
    strategy: str,
    mirrored: bool,
    phash_max: int,
    dhash_max: int,
) -> None:
    import imvera.deduplication.near as near

    if strategy == "exhaustive":
        monkeypatch.setattr(near, "_MIN_INDEX_BITS", 65)
    else:
        monkeypatch.setattr(near, "_INDEX_MIN_SAVING", 0)
    monkeypatch.setattr(near, "_BLOCK_ELEMENTS", 1000)  # several row blocks as well
    images = clustered_images(seed=phash_max * 10 + dhash_max, count=300)

    groups = group_near_duplicates(
        images, phash_max_distance=phash_max, dhash_max_distance=dhash_max, match_mirrored=mirrored
    )

    assert ids(groups) == reference_groups(images, phash_max, dhash_max, mirrored)


def test_block_index_is_used_for_large_collections() -> None:
    import imvera.deduplication.near as near

    keys = [(image.phash, image.dhash, None, None) for image in clustered_images(1, 5000)]
    entries = near._entries(keys)

    assert near._index_runs(entries, near._Thresholds(6, 8)) is not None
    assert near._index_runs(entries, near._Thresholds(20, 20)) is None  # blocks too narrow


def test_block_index_falls_back_when_hashes_are_too_alike() -> None:
    import imvera.deduplication.near as near

    keys = [(i, 0, None, None) for i in range(5000)]  # all differ only in the low bits
    entries = near._entries(keys)

    assert near._index_runs(entries, near._Thresholds(6, 8)) is None


def present(image_id: int, params: str | None, phash: str | None = "0" * 16) -> PresentFile:
    return PresentFile(
        image_id, image_id, f"/x/{image_id}.jpg", 10, 1, 0, 0, f"{image_id:064}",
        phash, phash, phash, phash, params,
    )  # fmt: skip


def test_images_hashed_differently_are_left_out_of_near_detection(settings: Settings) -> None:
    files = [
        present(1, PARAMS),
        present(2, PARAMS),
        present(3, "v2;trim=14,0.35"),  # other settings
        present(4, None),  # hashed before hash parameters were recorded
        present(5, None, phash=None),  # never decoded: not outdated, just unhashed
    ]

    report = group_duplicates(files, settings.deduplication, perceptual_params=PARAMS)

    (group,) = report.near
    assert [m.image_id for m in group.members] == [1, 2]
    assert report.outdated_hashes == 2


def test_mirrored_copy_is_grouped_end_to_end(
    db: Database, settings: Settings, photos: Path, make_photo: PhotoFactory
) -> None:
    original = make_photo(photos / "a.jpg", seed=1, size=(800, 600), quality=95)
    with Image.open(original) as image:
        ImageOps.mirror(image).save(photos / "a-flipped.jpg", quality=80)
    make_photo(photos / "other.jpg", seed=2)
    scan(db, settings, photos)

    with db.session() as session, session.begin():
        report = find_duplicates(session, settings.deduplication, perceptual_params=PARAMS)
        save_groups(session, report)
    with db.session() as session:
        (stored,) = load_groups(session, DuplicateKind.NEAR)

    (near,) = report.near
    anchor, flipped = near.members  # distances and flags are relative to the anchor
    assert {Path(anchor.path).name, Path(flipped.path).name} == {"a.jpg", "a-flipped.jpg"}
    assert (anchor.mirrored, flipped.mirrored) == (False, True)
    assert (flipped.phash_distance or 0) <= 2
    assert [m.mirrored for m in stored.members] == [False, True]


@pytest.mark.usefixtures("scanned")
def test_mirror_matching_can_be_disabled(db: Database, settings: Settings, photos: Path) -> None:
    with Image.open(photos / "unrelated.png") as image:
        ImageOps.mirror(image).save(photos / "unrelated-flipped.png")
    scan(db, settings, photos)
    no_mirrors = settings.deduplication.model_copy(
        update={"near": settings.deduplication.near.model_copy(update={"match_mirrored": False})}
    )

    with db.session() as session:
        with_mirrors = find_duplicates(session, settings.deduplication, perceptual_params=PARAMS)
        without = find_duplicates(session, no_mirrors, perceptual_params=PARAMS)

    assert len(with_mirrors.near) == 2
    assert len(without.near) == 1
