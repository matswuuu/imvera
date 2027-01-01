"""Near-duplicate grouping (and pair listing) by perceptual-hash Hamming distance.

Two images match when their pHashes and their dHashes are both within the thresholds. With
mirror matching on, an image also matches when its hashes are within the thresholds of the
other image's mirror hashes (either way round), so a copy flipped left to right is found.

Images with identical hashes are collapsed first (collections often hold many copies of the
same shot, or many near-black frames). The distinct hashes are then compared with
vectorized XOR + popcount over blocks of rows, in one of two ways that give the same result:

- Exhaustively: every hash against every other. Exact and simple; the work grows with the
  square of the collection.
- Through a block index (pigeonhole principle): split the 64 bits of the hash with the
  smaller threshold `t` into `t + 1` blocks. Two hashes at most `t` bits apart differ in at
  most `t` blocks, so they are identical in at least one. Only hashes sharing some block
  value are compared. Used when the blocks are long enough to be selective and the
  estimated work is clearly below the exhaustive comparison.

Matching pairs are merged with union-find, so a group is a connected component: A~B and
B~C put A and C in the same group even if A and C are further apart than the thresholds.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
from numpy.typing import NDArray

# Upper bound on elements per comparison block (uint64 each), i.e. about 32 MiB.
_BLOCK_ELEMENTS = 1 << 22
# Index blocks narrower than this match too many unrelated hashes to be worth it.
_MIN_INDEX_BITS = 8
# Use the block index only if it is estimated to do at most 1/_INDEX_MIN_SAVING of the
# exhaustive work.
_INDEX_MIN_SAVING = 2
# Fixed cost of comparing one set of entries, in pair comparisons (Python and numpy call
# overhead), for the estimate above. Measured: about 13 us per set vs 7 ns per pair.
_RUN_COST = 1 << 11

type _Key = tuple[int, int, int | None, int | None]
type _Hashes = NDArray[np.uint64]
type _Indices = NDArray[np.intp]


@dataclass(frozen=True, slots=True)
class HashedImage:
    image_id: int
    phash: int
    dhash: int
    phash_mirror: int | None = None
    dhash_mirror: int | None = None

    @property
    def has_mirror(self) -> bool:
        return self.phash_mirror is not None and self.dhash_mirror is not None


@dataclass(frozen=True, slots=True)
class NearMatch:
    image_id: int
    phash_distance: int
    """Distance to the group's anchor (its first member)."""
    dhash_distance: int
    mirrored: bool = False
    """The distances are to the anchor's mirror image: this is a flipped copy."""


@dataclass(frozen=True, slots=True)
class NearPair:
    """Two images whose perceptual hashes are within the thresholds; `image_a < image_b`."""

    image_a: int
    image_b: int
    phash_distance: int
    dhash_distance: int
    mirrored: bool = False
    """The distances are between one image and the other's mirror image."""


@dataclass(frozen=True, slots=True)
class _Thresholds:
    phash: int
    dhash: int


@dataclass(frozen=True, slots=True)
class _Entries:
    """The hashes to compare: each distinct key's own hashes, then (with mirror matching)
    its mirror hashes. `owner` is the key index each entry belongs to."""

    phash: _Hashes
    dhash: _Hashes
    owner: _Indices
    mirror: NDArray[np.bool_]

    def __len__(self) -> int:
        return len(self.owner)


def group_near_duplicates(
    images: Sequence[HashedImage],
    *,
    phash_max_distance: int,
    dhash_max_distance: int,
    match_mirrored: bool = False,
) -> list[list[NearMatch]]:
    """Groups of two or more images whose pHash and dHash are both within the thresholds.

    Groups come out ordered by their first member; members keep the input order. The
    first member is the anchor that distances are measured from. Images without mirror
    hashes are only matched as they are.
    """
    holders = _distinct_hashes(images, match_mirrored)
    keys = list(holders)
    thresholds = _Thresholds(phash_max_distance, dhash_max_distance)
    parents = _link_similar(keys, thresholds)

    components: dict[int, list[int]] = {}
    for key_index, key in enumerate(keys):
        components.setdefault(_find(parents, key_index), []).extend(holders[key])

    groups: list[list[NearMatch]] = []
    for members in sorted(
        (sorted(members) for members in components.values() if len(members) > 1),
        key=lambda members: members[0],
    ):
        anchor = images[members[0]]
        groups.append(
            [_distance_to_anchor(anchor, images[index], match_mirrored) for index in members]
        )
    return groups


def near_duplicate_pairs(
    images: Sequence[HashedImage],
    *,
    phash_max_distance: int,
    dhash_max_distance: int,
    match_mirrored: bool = False,
) -> list[NearPair]:
    """Every pair of images whose pHash and dHash are both within the thresholds (as they
    are, or with mirror matching, one against the other's mirror image).

    Unlike `group_near_duplicates` this does not join pairs into groups: A~B and B~C give
    two pairs, not A~C. Pairs come out most similar first (smallest distance sum), then by
    image id.
    """
    holders = _distinct_hashes(images, match_mirrored)
    keys = list(holders)
    thresholds = _Thresholds(phash_max_distance, dhash_max_distance)
    # Images with identical hashes match each other; matching keys match across.
    index_pairs: set[tuple[int, int]] = set()
    for members in holders.values():
        index_pairs.update(combinations(members, 2))
    for one, other in _similar_keys(keys, thresholds):
        index_pairs.update(
            (min(a, b), max(a, b)) for a, b in product(holders[keys[one]], holders[keys[other]])
        )

    pairs: list[NearPair] = []
    for a, b in index_pairs:
        first, second = sorted((images[a], images[b]), key=lambda image: image.image_id)
        match = _distance_to_anchor(first, second, match_mirrored)
        pairs.append(
            NearPair(
                first.image_id,
                second.image_id,
                match.phash_distance,
                match.dhash_distance,
                match.mirrored,
            )
        )
    pairs.sort(key=lambda p: (p.phash_distance + p.dhash_distance, p.image_a, p.image_b))
    return pairs


def _distinct_hashes(images: Sequence[HashedImage], match_mirrored: bool) -> dict[_Key, list[int]]:
    """Distinct hashes, in first-seen order, and the indices of the images that have each."""
    holders: dict[_Key, list[int]] = {}
    for index, image in enumerate(images):
        key: _Key = (image.phash, image.dhash, None, None)
        if match_mirrored and image.has_mirror:
            key = (image.phash, image.dhash, image.phash_mirror, image.dhash_mirror)
        holders.setdefault(key, []).append(index)
    return holders


def _distance_to_anchor(anchor: HashedImage, image: HashedImage, match_mirrored: bool) -> NearMatch:
    """Distances from `anchor` to `image`, or to its mirror image when that is closer."""
    best = ((anchor.phash ^ image.phash).bit_count(), (anchor.dhash ^ image.dhash).bit_count())
    mirrored = False
    if match_mirrored and image is not anchor:
        for one, other in ((anchor, image), (image, anchor)):
            if other.phash_mirror is None or other.dhash_mirror is None:
                continue
            candidate = (
                (one.phash ^ other.phash_mirror).bit_count(),
                (one.dhash ^ other.dhash_mirror).bit_count(),
            )
            if sum(candidate) < sum(best):
                best, mirrored = candidate, True
    return NearMatch(image.image_id, best[0], best[1], mirrored)


def _link_similar(keys: Sequence[_Key], thresholds: _Thresholds) -> list[int]:
    """Union-find parents over `keys`, linking every matching pair."""
    parents = list(range(len(keys)))
    for one, other in _similar_keys(keys, thresholds):
        root_a, root_b = _find(parents, one), _find(parents, other)
        if root_a != root_b:
            parents[max(root_a, root_b)] = min(root_a, root_b)
    return parents


def _similar_keys(keys: Sequence[_Key], thresholds: _Thresholds) -> Iterator[tuple[int, int]]:
    """Indices of matching pairs of `keys`; a pair may come up more than once."""
    if len(keys) < 2:
        return
    entries = _entries(keys)
    runs = _index_runs(entries, thresholds)
    for members in [np.arange(len(entries))] if runs is None else runs:
        yield from _pairs_within(entries, members, thresholds)


def _entries(keys: Sequence[_Key]) -> _Entries:
    phashes = [key[0] for key in keys]
    dhashes = [key[1] for key in keys]
    owners = list(range(len(keys)))
    mirrored = [False] * len(keys)
    for owner, (_, _, phash_mirror, dhash_mirror) in enumerate(keys):
        if phash_mirror is not None and dhash_mirror is not None:
            phashes.append(phash_mirror)
            dhashes.append(dhash_mirror)
            owners.append(owner)
            mirrored.append(True)
    return _Entries(
        phash=np.array(phashes, dtype=np.uint64),
        dhash=np.array(dhashes, dtype=np.uint64),
        owner=np.array(owners, dtype=np.intp),
        mirror=np.array(mirrored, dtype=np.bool_),
    )


def _index_runs(entries: _Entries, thresholds: _Thresholds) -> list[_Indices] | None:
    """Sets of entries sharing a block value, one per block position and value, if the
    block index pays off; None means compare everything with everything."""
    threshold = min(thresholds.phash, thresholds.dhash)
    hashes = entries.phash if thresholds.phash <= thresholds.dhash else entries.dhash
    blocks = _blocks(threshold)
    if blocks is None:
        return None
    count = len(entries)
    runs: list[_Indices] = []
    work = 0
    for shift, width in blocks:
        values = (hashes >> np.uint64(shift)) & np.uint64((1 << width) - 1)
        order = np.argsort(values, kind="stable")
        changes = np.flatnonzero(np.diff(values[order])) + 1
        bounds = np.concatenate(([0], changes, [count]))
        sizes = np.diff(bounds)
        shared = np.flatnonzero(sizes > 1)
        runs.extend(order[bounds[i] : bounds[i + 1]] for i in shared.tolist())
        work += int(np.square(sizes[shared], dtype=np.int64).sum()) + len(shared) * _RUN_COST
        if work * _INDEX_MIN_SAVING > count * count:
            return None
    return runs


def _blocks(threshold: int) -> list[tuple[int, int]] | None:
    """(shift, width) of `threshold + 1` blocks covering all 64 bits, or None when they
    would be too narrow to be selective."""
    count = threshold + 1
    base, extra = divmod(64, count)
    if base < _MIN_INDEX_BITS:
        return None
    blocks: list[tuple[int, int]] = []
    shift = 0
    for index in range(count):
        width = base + (1 if index < extra else 0)
        blocks.append((shift, width))
        shift += width
    return blocks


def _pairs_within(
    entries: _Entries, members: _Indices, thresholds: _Thresholds
) -> Iterator[tuple[int, int]]:
    """Compare all `members` with each other; yield the owners of matching pairs.

    A pair may come up more than once (e.g. as itself and as its mirror images). A mirror
    entry only matches another image's own hashes: mirror against mirror just
    repeats the comparison of the originals.
    """
    count = len(members)
    phashes = entries.phash[members]
    dhashes = entries.dhash[members]
    owners = entries.owner[members]
    mirrors = entries.mirror[members]
    block_rows = max(1, _BLOCK_ELEMENTS // count)
    for start in range(0, count, block_rows):
        stop = min(start + block_rows, count)
        # Compare rows [start, stop) with columns [start, count); keep only column > row.
        rows_, cols_ = slice(start, stop), slice(start, None)
        close = (
            (np.bitwise_count(phashes[rows_, None] ^ phashes[None, cols_]) <= thresholds.phash)
            & (np.bitwise_count(dhashes[rows_, None] ^ dhashes[None, cols_]) <= thresholds.dhash)
            & ~(mirrors[rows_, None] & mirrors[None, cols_])
            & (owners[rows_, None] != owners[None, cols_])
        )
        rows, cols = np.nonzero(close)
        upper = cols > rows  # both are offsets from `start`
        yield from zip(
            owners[rows[upper] + start].tolist(), owners[cols[upper] + start].tolist(), strict=True
        )


def _find(parents: list[int], index: int) -> int:
    while parents[index] != index:
        parents[index] = parents[parents[index]]
        index = parents[index]
    return index
