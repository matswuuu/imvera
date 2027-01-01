"""Best-copy ranking: which copy of a duplicate group is the best one to keep.

The criteria and their order come from `deduplication.keeper.order`. Each criterion keeps
only the best candidates by its measure and hands them to the next; what is left after the
last one ties, and the caller's order decides. `no_watermark`, `no_spoiler` and `quality`
use a vision model's assessments (`imvera duplicates rank`); they are skipped while any
remaining candidate has none, so a picture is never preferred only because it was not
looked at. Pure computation: nothing here reads the catalog or runs a model.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from imvera.config import KeeperCriterion, KeeperSettings


@dataclass(frozen=True, slots=True)
class Assessment:
    """What a vision model saw in one picture."""

    watermark: bool
    """A watermark, logo, signature or username is overlaid on the picture."""
    obscured: bool
    """Part of the picture is hidden: spoiler blur, pixelation, bars, stickers or emoji."""
    quality: int
    """Technical quality, 1 (poor) to 10 (excellent)."""
    reason: str = ""


class Candidate(Protocol):
    """A copy that may be kept (a duplicate group member)."""

    @property
    def image_id(self) -> int: ...

    @property
    def pixels(self) -> int: ...

    @property
    def size_bytes(self) -> int: ...


@dataclass(frozen=True, slots=True)
class KeeperRanking:
    order: tuple[KeeperCriterion, ...]
    quality_tolerance: int = 0
    assessments: Mapping[int, Assessment] = field(default_factory=dict[int, Assessment])
    """By image id."""

    @classmethod
    def from_settings(
        cls, settings: KeeperSettings, assessments: Mapping[int, Assessment]
    ) -> KeeperRanking:
        return cls(settings.order, settings.quality_tolerance, assessments)

    def rank[T: Candidate](self, candidates: Sequence[T]) -> list[T]:
        """`candidates`, best keeper first. Ties keep their order in `candidates`."""
        remaining = list(candidates)
        ranked: list[T] = []
        while remaining:
            best, _ = self._best(remaining)
            ranked.append(best)
            del remaining[next(i for i, item in enumerate(remaining) if item is best)]
        return ranked

    def deciding_criteria[T: Candidate](self, candidates: Sequence[T]) -> list[KeeperCriterion]:
        """The criteria that ruled out other candidates when the best one was picked, in
        order; empty when they all tied (the caller's order decided)."""
        return self._best(list(candidates))[1] if candidates else []

    def _best[T: Candidate](self, candidates: list[T]) -> tuple[T, list[KeeperCriterion]]:
        pool = candidates
        deciding: list[KeeperCriterion] = []
        for criterion in self.order:
            if len(pool) == 1:
                break
            narrowed = self._narrow(criterion, pool)
            if len(narrowed) < len(pool):
                deciding.append(criterion)
            pool = narrowed
        return pool[0], deciding

    def _narrow[T: Candidate](self, criterion: KeeperCriterion, pool: list[T]) -> list[T]:
        match criterion:
            case "resolution":
                return _best_by(pool, lambda item: item.pixels)
            case "file_size":
                return _best_by(pool, lambda item: item.size_bytes)
            case "no_watermark" | "no_spoiler" | "quality":
                assessed = [self.assessments.get(item.image_id) for item in pool]
                if any(assessment is None for assessment in assessed):
                    return pool
                return _narrow_by_assessment(
                    criterion, pool, [a for a in assessed if a is not None], self.quality_tolerance
                )


def _best_by[T](pool: list[T], measure: Callable[[T], int], tolerance: int = 0) -> list[T]:
    best = max(measure(item) for item in pool)
    return [item for item in pool if measure(item) >= best - tolerance]


def _narrow_by_assessment[T](
    criterion: KeeperCriterion, pool: list[T], assessed: list[Assessment], tolerance: int
) -> list[T]:
    pairs = list(zip(pool, assessed, strict=True))
    if criterion == "quality":
        return [item for item, _ in _best_by(pairs, lambda pair: pair[1].quality, tolerance)]
    if criterion == "no_watermark":
        clean = [item for item, assessment in pairs if not assessment.watermark]
    else:
        clean = [item for item, assessment in pairs if not assessment.obscured]
    return clean or pool  # all flagged: the criterion tells them apart no more than none
