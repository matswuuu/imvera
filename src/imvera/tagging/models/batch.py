"""Ask an `ImageModel` behind an API server about many pictures, a few at a time
(`ask_in_waves`; `run_in_waves` is the same loop for requests that send no picture).

Pictures are decoded and sent in waves of `concurrency` requests. After each wave, `save`
receives its answers; callers store them in their own short transaction, so no SQLite
write lock is held while pictures are decoded or the model is thinking, and an interrupted
run keeps the waves it finished.

A picture that cannot be read, or a request that gets no usable answer
(`ModelAnswerError`), is reported and the run goes on. `ModelUnavailableError`, or
`MAX_CONSECUTIVE_FAILURES` failed requests in a row, stops it.
"""

import logging
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from imvera.tagging.models.base import ImageModel
from imvera.tagging.models.openai_vision import (
    ModelAnswerError,
    ModelUnavailableError,
    load_picture,
)

logger = logging.getLogger(__name__)

# Stop when this many requests in a row failed: the server or model is not usable as set up.
MAX_CONSECUTIVE_FAILURES = 5


@dataclass(frozen=True, slots=True)
class Answered[ItemT, ResultT]:
    item: ItemT
    result: ResultT


@dataclass(frozen=True, slots=True)
class Unanswered[ItemT]:
    item: ItemT
    message: str
    unreadable: bool = False
    """The picture could not be read; the model was not asked."""


@dataclass(slots=True)
class WaveRun[ItemT, ResultT]:
    answered: list[Answered[ItemT, ResultT]] = field(default_factory=list[Answered[ItemT, ResultT]])
    failed: list[Unanswered[ItemT]] = field(default_factory=list[Unanswered[ItemT]])
    sent: int = 0
    """Items taken from the front of the list (answered, failed or cut short by a stop)."""
    stopped: str | None = None
    """Why the run stopped before every item; None if it didn't."""


def ask_in_waves[ItemT, ResultT](
    model: ImageModel[ResultT],
    items: Sequence[ItemT],
    *,
    path_of: Callable[[ItemT], str],
    save: Callable[[list[Answered[ItemT, ResultT]]], None],
    concurrency: int,
    max_image_size: int,
    action: str,
) -> WaveRun[ItemT, ResultT]:
    """Run `model` (loaded, thread-safe) on the picture at `path_of(item)` for each item.
    `action` names the work in log messages ("Cannot {action} PATH: ...")."""
    return run_in_waves(
        lambda item: _ask(model, item, path_of(item), max_image_size),
        items,
        path_of=path_of,
        save=save,
        concurrency=concurrency,
        action=action,
    )


def run_in_waves[ItemT, ResultT](
    ask: Callable[[ItemT], Answered[ItemT, ResultT] | Unanswered[ItemT]],
    items: Sequence[ItemT],
    *,
    path_of: Callable[[ItemT], str],
    save: Callable[[list[Answered[ItemT, ResultT]]], None],
    concurrency: int,
    action: str,
) -> WaveRun[ItemT, ResultT]:
    """Call `ask` (thread-safe) for each item, `concurrency` at a time. `path_of(item)`
    only names the item in log messages."""
    run = WaveRun[ItemT, ResultT]()
    consecutive_failures = 0
    with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix=action) as pool:
        while run.sent < len(items) and run.stopped is None:
            wave = items[run.sent : run.sent + concurrency]
            run.sent += len(wave)
            futures = [pool.submit(ask, item) for item in wave]
            results: list[Answered[ItemT, ResultT] | Unanswered[ItemT]] = []
            for future in futures:
                try:
                    results.append(future.result())
                except ModelUnavailableError as exc:
                    run.stopped = str(exc)
            save([result for result in results if isinstance(result, Answered)])
            for result in results:
                if isinstance(result, Answered):
                    consecutive_failures = 0
                    run.answered.append(result)
                    continue
                run.failed.append(result)
                logger.warning("Cannot %s %s: %s", action, path_of(result.item), result.message)
                if not result.unreadable:
                    consecutive_failures += 1
            if run.stopped is None and consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                run.stopped = (
                    f"{consecutive_failures} requests in a row failed; last error: "
                    f"{run.failed[-1].message}"
                )
    return run


def _ask[ItemT, ResultT](
    model: ImageModel[ResultT], item: ItemT, path: str, max_size: int
) -> Answered[ItemT, ResultT] | Unanswered[ItemT]:
    """Runs in a worker thread. ModelUnavailableError propagates: it stops the run."""
    try:
        picture = load_picture(path, max_size)
    # Damaged files raise all sorts of decoder errors; report and go on.
    except Exception as exc:
        logger.debug("Cannot decode %s", path, exc_info=True)
        return Unanswered(item, f"cannot read {path}: {type(exc).__name__}: {exc}", unreadable=True)
    try:
        return Answered(item, model.process(picture))
    except ModelAnswerError as exc:
        return Unanswered(item, str(exc))
