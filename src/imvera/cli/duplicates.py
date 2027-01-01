"""`imvera duplicates`: find, AI-check, rank, list, approve and remove duplicates.

Removing only ever moves files to the trash (see `imvera.trash`). Which copy of a near or
ai group stays is `imvera.quality`'s best-copy ranking, wired in here.
"""

from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import typer
from sqlalchemy.orm import Session

from imvera.catalog import catalog_path_candidates
from imvera.cli.common import (
    AppState,
    DryRunOption,
    FormatOption,
    OutputFormat,
    echo_list,
    emit_json,
    format_bytes,
    get_state,
    plural,
    write_mode,
)
from imvera.config import AI_KEEPER_CRITERIA, AutoRemoveMethod, DeduplicationSettings
from imvera.deduplication import (
    AiVerdict,
    Approval,
    DuplicateKind,
    DuplicateReport,
    Group,
    GroupMember,
    PendingGroup,
    Removal,
    RemovalPlan,
    approved_file_ids,
    delete_approvals,
    group_duplicates,
    is_auto_removable,
    keeper_order,
    load_groups,
    load_present_files,
    plan_approval,
    plan_removals,
    save_approvals,
    save_groups,
    suggested_keeper,
)
from imvera.deduplication.ai_check import AiCheckReport, CandidatePair, run_ai_check
from imvera.deduplication.ai_judge import JUDGE_VERSION, OpenAIDuplicateJudge
from imvera.errors import ImveraError
from imvera.hashing import border_trim, perceptual_params
from imvera.quality import Assessment, KeeperRanking
from imvera.quality.ai_assessor import ASSESSOR_VERSION, OpenAIImageAssessor
from imvera.quality.assessment import (
    AssessmentReport,
    AssessTarget,
    load_assessments,
    run_assessment,
)
from imvera.storage import AccessMode
from imvera.tagging.models import loaded
from imvera.trash import FileOperationError, Trash, TrashItem, TrashRequest

app = typer.Typer(help="Find, review and remove duplicate images.", no_args_is_help=True)

GroupIdsArgument = Annotated[
    list[int] | None,
    typer.Argument(help="Group ids, as shown by `imvera duplicates list`.", show_default=False),
]


@app.command("find")
def find(
    ctx: typer.Context,
    exact_only: Annotated[
        bool, typer.Option("--exact-only", help="Skip near-duplicate detection.")
    ] = False,
    dry_run: DryRunOption = False,
    output_format: FormatOption = OutputFormat.TEXT,
) -> None:
    """Group exact duplicates (same bytes) and near-duplicates (similar pixels, optionally
    mirrored).

    Replaces the stored exact and near groups; ai groups (`imvera duplicates ai-check`)
    and approvals from `imvera duplicates approve` are kept. Exact groups get a suggested
    keeper (oldest copy); near groups suggest the best copy by deduplication.keeper.order
    (see `imvera duplicates rank`).
    """
    state = get_state(ctx)
    report, ranking = run_find(state, exact_only=exact_only, dry_run=dry_run)
    view = _GroupView(state.settings.deduplication.auto_remove, frozenset(), ranking)
    if output_format is OutputFormat.JSON:
        emit_json(_report_json(report, view))
    else:
        _print_report(report, view)


def run_find(
    state: AppState, *, exact_only: bool = False, dry_run: bool
) -> tuple[DuplicateReport, KeeperRanking]:
    """`imvera duplicates find` without the output (also a step of `imvera watch`)."""
    settings = state.settings.deduplication
    params = perceptual_params(border_trim(state.settings.hashing.perceptual))
    if exact_only:
        settings = settings.model_copy(
            update={"near": settings.near.model_copy(update={"enabled": False})}
        )
    with state.open_database(write_mode(dry_run)) as db, db.session() as session:
        with session.begin():
            files = load_present_files(session)
            ranking = _keeper_ranking(session, settings)
        report = group_duplicates(files, settings, perceptual_params=params, dry_run=dry_run)
        if not dry_run:
            with session.begin():
                save_groups(session, report)
    return report, ranking


@app.command("ai-check")
def ai_check(
    ctx: typer.Context,
    limit: Annotated[
        int | None,
        typer.Option(
            "--limit",
            ge=0,
            help="Ask about at most this many new pairs (default: deduplication.ai.max_pairs; "
            "0 = no limit).",
            show_default=False,
        ),
    ] = None,
    dry_run: DryRunOption = False,
    output_format: FormatOption = OutputFormat.TEXT,
) -> None:
    """Ask a vision model whether similar pictures are the same photo, and group the ones
    it says are.

    Candidates are pairs within the perceptual-hash distances in deduplication.ai. The
    model (deduplication.ai.base_url and model: OpenAI's API or a local OpenAI-compatible
    server such as Ollama, LM Studio, llama.cpp or vLLM) calls each pair the same photo, a
    similar shot (another pose or moment) or different. The pictures are sent to that
    server. Verdicts are stored, so later runs only ask about new pairs.

    Replaces the stored ai groups. Their copies are only removed after `imvera duplicates
    approve`, unless deduplication.auto_remove lists `ai`. --dry-run sends nothing. Exits
    with 1 if the run stopped early because the server could not be used.
    """
    state = get_state(ctx)
    settings = state.settings.deduplication
    report, ranking = run_ai_duplicate_check(state, limit=limit, dry_run=dry_run)
    view = _GroupView(settings.auto_remove, frozenset(), ranking)
    if output_format is OutputFormat.JSON:
        emit_json(_ai_report_json(report, view, settings.ai.base_url))
    else:
        _print_ai_report(report, view, settings.ai.base_url)
    if report.stopped is not None:
        raise typer.Exit(1)


def run_ai_duplicate_check(
    state: AppState, *, limit: int | None = None, dry_run: bool
) -> tuple[AiCheckReport, KeeperRanking]:
    """`imvera duplicates ai-check` without the output (also a step of `imvera watch`)."""
    settings = state.settings.deduplication
    _require_model(settings)
    params = perceptual_params(border_trim(state.settings.hashing.perceptual))
    with state.open_database(write_mode(dry_run)) as db:
        if dry_run:
            report = run_ai_check(
                db,
                settings,
                perceptual_params=params,
                judge_version=JUDGE_VERSION,
                judge=None,
                limit=limit,
                dry_run=True,
            )
        else:
            with loaded(OpenAIDuplicateJudge(), settings.ai.model_dump()) as judge:
                report = run_ai_check(
                    db,
                    settings,
                    perceptual_params=params,
                    judge_version=JUDGE_VERSION,
                    judge=judge,
                    limit=limit,
                )
        with db.session() as session, session.begin():
            ranking = _keeper_ranking(session, settings)
    return report, ranking


@app.command("rank")
def rank(
    ctx: typer.Context,
    limit: Annotated[
        int | None,
        typer.Option(
            "--limit",
            ge=0,
            help="Assess at most this many new pictures (default: "
            "deduplication.keeper.max_images; 0 = no limit).",
            show_default=False,
        ),
    ] = None,
    dry_run: DryRunOption = False,
    output_format: FormatOption = OutputFormat.TEXT,
) -> None:
    """Ask a vision model about every picture in near and ai duplicate groups, to pick the
    best copy to keep.

    The model (deduplication.ai: OpenAI's API or a local OpenAI-compatible server) says
    whether each picture has a watermark, whether part of it is hidden (spoiler blur,
    mosaic, bars, stickers) and rates its technical quality 1-10. The pictures are sent to
    that server. Assessments are stored, so later runs only ask about new pictures.

    The keeper of each group is then the best copy by deduplication.keeper.order, in
    `duplicates list`, `approve` and `remove`. Nothing is moved. --dry-run sends nothing.
    Exits with 1 if the run stopped early because the server could not be used.
    """
    state = get_state(ctx)
    settings = state.settings.deduplication
    _require_model(settings)
    if not ranks_with_ai(settings):
        typer.echo(
            "deduplication.keeper.order uses none of no_watermark, no_spoiler and quality; "
            "nothing to assess."
        )
        return
    result = run_rank(state, limit=limit, dry_run=dry_run)
    view = _GroupView(settings.auto_remove, result.approved, result.ranking)
    if output_format is OutputFormat.JSON:
        emit_json(_rank_report_json(result.report, result.groups, view, settings.ai.base_url))
    else:
        _print_rank_report(result.report, result.groups, view, settings.ai.base_url)
    if result.report.stopped is not None:
        raise typer.Exit(1)


def ranks_with_ai(settings: DeduplicationSettings) -> bool:
    """Whether deduplication.keeper.order uses criteria `duplicates rank` assesses."""
    return bool(AI_KEEPER_CRITERIA.intersection(settings.keeper.order))


@dataclass(frozen=True, slots=True)
class RankResult:
    report: AssessmentReport
    groups: list[Group]
    """The near and ai groups whose pictures were assessed."""
    ranking: KeeperRanking
    approved: frozenset[int]


def run_rank(state: AppState, *, limit: int | None = None, dry_run: bool) -> RankResult:
    """`imvera duplicates rank` without the output (also a step of `imvera watch`)."""
    settings = state.settings.deduplication
    _require_model(settings)
    cap = settings.keeper.max_images if limit is None else limit
    with state.open_database(write_mode(dry_run)) as db:
        with db.session() as session, session.begin():
            groups = [g for g in load_groups(session) if g.kind is not DuplicateKind.EXACT]
        targets = [AssessTarget(m.image_id, m.path) for group in groups for m in group.members]
        if dry_run:
            report = run_assessment(
                db,
                settings.ai,
                targets,
                assessor_version=ASSESSOR_VERSION,
                assessor=None,
                limit=cap,
                dry_run=True,
            )
        else:
            with loaded(OpenAIImageAssessor(), settings.ai.model_dump()) as assessor:
                report = run_assessment(
                    db,
                    settings.ai,
                    targets,
                    assessor_version=ASSESSOR_VERSION,
                    assessor=assessor,
                    limit=cap,
                )
        with db.session() as session, session.begin():
            ranking = _keeper_ranking(session, settings)
            approved = frozenset(approved_file_ids(session))
    return RankResult(report, groups, ranking, approved)


@app.command("list")
def list_groups(
    ctx: typer.Context,
    kind: Annotated[
        DuplicateKind | None, typer.Option("--kind", help="Only groups of this kind.")
    ] = None,
    output_format: FormatOption = OutputFormat.TEXT,
) -> None:
    """Show the groups stored by the last `imvera duplicates find` and `ai-check`.

    `keep` marks the copy that stays (near and ai groups: the best by
    deduplication.keeper.order), `link` other paths to that same file, and `trash` copies
    approved for removal.
    """
    state = get_state(ctx)
    settings = state.settings.deduplication
    with state.open_database(AccessMode.READ) as db, db.session() as session:
        groups = load_groups(session, kind)
        approved = frozenset(approved_file_ids(session))
        ranking = _keeper_ranking(session, settings)

    view = _GroupView(settings.auto_remove, approved, ranking)
    if output_format is OutputFormat.JSON:
        emit_json([view.group_json(group) for group in groups])
        return
    if not groups:
        typer.echo("No stored duplicate groups. Run `imvera duplicates find`.")
        return
    for number, group in enumerate(groups, start=1):
        view.print_group(group, number)


@app.command("approve")
def approve(
    ctx: typer.Context,
    group_ids: GroupIdsArgument = None,
    keep: Annotated[
        Path | None,
        typer.Option(
            "--keep",
            help="The file to keep (default: the suggested keeper). Needs exactly one group.",
            dir_okay=False,
        ),
    ] = None,
    all_groups: Annotated[
        bool, typer.Option("--all", help="Approve every stored group (see --kind).")
    ] = False,
    kind: Annotated[
        DuplicateKind | None, typer.Option("--kind", help="With --all: only groups of this kind.")
    ] = None,
    dry_run: DryRunOption = False,
    output_format: FormatOption = OutputFormat.TEXT,
) -> None:
    """Approve removing the redundant copies in duplicate groups.

    Every copy except the keeper (and other paths to the keeper's file) is approved;
    `imvera duplicates remove` then moves them to the trash. Approvals survive later
    `duplicates find` runs and lapse when a file's content changes.
    """
    if bool(group_ids) == all_groups:
        msg = "Pass group ids or --all."
        raise ImveraError(msg)
    if keep is not None and len(group_ids or []) != 1:
        msg = "--keep needs exactly one group id."
        raise ImveraError(msg)

    state = get_state(ctx)
    with state.open_database(write_mode(dry_run)) as db, db.session() as session:
        with session.begin():
            groups = _select_groups(load_groups(session, kind), group_ids, all_groups)
            ranking = _keeper_ranking(session, state.settings.deduplication)
        approvals = [
            plan_approval(group, _member_at(group, keep) if keep else None, ranking.rank)
            for group in groups
        ]
        if not dry_run:
            with session.begin():
                save_approvals(session, approvals)

    if output_format is OutputFormat.JSON:
        emit_json({"dry_run": dry_run, "approved": [_approval_json(a) for a in approvals]})
        return
    count = sum(len(approval.redundant) for approval in approvals)
    verb = "Would approve" if dry_run else "Approved"
    typer.echo(f"{verb} removing {plural(count, 'file')} from {plural(len(approvals), 'group')}.")
    for approval in approvals:
        typer.echo(f"#{approval.group.id}: keep {approval.keeper.path}")
        for member in approval.redundant:
            typer.echo(f"  trash  {member.path}")
    if count and not dry_run:
        typer.echo("Run `imvera duplicates remove` to move them to the trash.")


@app.command("unapprove")
def unapprove(
    ctx: typer.Context,
    group_ids: GroupIdsArgument = None,
    all_groups: Annotated[bool, typer.Option("--all", help="Withdraw every approval.")] = False,
    dry_run: DryRunOption = False,
    output_format: FormatOption = OutputFormat.TEXT,
) -> None:
    """Withdraw removal approvals for the files in duplicate groups."""
    if bool(group_ids) == all_groups:
        msg = "Pass group ids or --all."
        raise ImveraError(msg)
    state = get_state(ctx)
    with (
        state.open_database(write_mode(dry_run)) as db,
        db.session() as session,
        session.begin(),
    ):
        approved = approved_file_ids(session)
        if all_groups:
            file_ids = approved
        else:
            groups = _select_groups(load_groups(session), group_ids, all_groups=False)
            file_ids = {m.file_id for g in groups for m in g.members} & approved
        if not dry_run:
            delete_approvals(session, file_ids)

    if output_format is OutputFormat.JSON:
        emit_json({"dry_run": dry_run, "withdrawn": len(file_ids)})
    else:
        verb = "Would withdraw" if dry_run else "Withdrew"
        typer.echo(f"{verb} {plural(len(file_ids), 'approval')}.")


@dataclass(frozen=True, slots=True)
class _Trashed:
    removal: Removal
    item: TrashItem | None  # None in a dry run


@app.command("remove")
def remove(
    ctx: typer.Context,
    dry_run: DryRunOption = False,
    output_format: FormatOption = OutputFormat.TEXT,
) -> None:
    """Move redundant duplicate copies to the trash.

    Works on the groups stored by the last `imvera duplicates find`. Groups found by a
    method listed in `deduplication.auto_remove` are cleaned up directly; others only for
    the files approved with `imvera duplicates approve`. The keeper of each group stays:
    the oldest copy of exact duplicates, the best copy by deduplication.keeper.order of
    near and ai ones.

    Each file is checked by SHA-256 before and after the move and waits in the trash
    (`trash.directory`): `imvera restore` brings it back, and `imvera trash purge` deletes
    it once `trash.retention` has passed. Exits with 1 if any file could not be moved.
    """
    state = get_state(ctx)
    result = run_remove(state, dry_run=dry_run)
    directory = state.settings.trash.path
    if output_format is OutputFormat.JSON:
        emit_json(_removal_json(result.plan, result.trashed, result.failures, dry_run, directory))
    else:
        _print_removal(result.plan, result.trashed, result.failures, dry_run, directory)
    if result.failures:
        raise typer.Exit(1)


@dataclass(frozen=True, slots=True)
class RemoveResult:
    plan: RemovalPlan
    trashed: list[_Trashed]
    failures: list[tuple[str, str]]
    """(path, message) of the files that could not be moved."""

    @property
    def trashed_bytes(self) -> int:
        return sum(t.removal.size_bytes for t in self.trashed)


def run_remove(state: AppState, *, dry_run: bool) -> RemoveResult:
    """`imvera duplicates remove` without the output (also a step of `imvera watch`)."""
    settings = state.settings
    trashed: list[_Trashed] = []
    failures: list[tuple[str, str]] = []
    with state.open_database(write_mode(dry_run)) as db, db.session() as session:
        with session.begin():
            ranking = _keeper_ranking(session, settings.deduplication)
            plan = plan_removals(session, settings.deduplication.auto_remove, ranking.rank)
        if dry_run:
            return RemoveResult(plan, [_Trashed(removal, None) for removal in plan.removals], [])
        with session.begin():
            delete_approvals(session, plan.stale_approvals)
        trash = Trash(settings.trash, chunk_size=settings.hashing.chunk_size)
        if plan.removals:
            _prepare_trash_directory(settings.trash.path)
        for removal in plan.removals:
            try:
                item = trash.move(session, _trash_request(removal))
            except FileOperationError as exc:
                failures.append((removal.path, str(exc)))
                continue
            with session.begin():
                delete_approvals(session, [removal.file_id])
            trashed.append(_Trashed(removal, item))
    return RemoveResult(plan, trashed, failures)


def _require_model(settings: DeduplicationSettings) -> None:
    if not settings.ai.model:
        msg = (
            "No vision model configured: set deduplication.ai.model (and base_url) in the "
            "config file. See `imvera config show`."
        )
        raise ImveraError(msg)


def _keeper_ranking(session: Session, settings: DeduplicationSettings) -> KeeperRanking:
    """The best-copy ranking from deduplication.keeper, with the stored assessments of the
    configured vision model."""
    assessments: dict[int, Assessment] = {}
    if settings.ai.model and AI_KEEPER_CRITERIA.intersection(settings.keeper.order):
        assessments = load_assessments(session, settings.ai.model, ASSESSOR_VERSION)
    return KeeperRanking.from_settings(settings.keeper, assessments)


def _select_groups(
    groups: list[Group], group_ids: list[int] | None, all_groups: bool
) -> list[Group]:
    if all_groups:
        return groups
    by_id = {group.id: group for group in groups}
    wanted = list(dict.fromkeys(group_ids or []))
    if unknown := [group_id for group_id in wanted if group_id not in by_id]:
        msg = (
            f"No stored duplicate group {', '.join(f'#{i}' for i in unknown)} (with at least "
            "two present members). See `imvera duplicates list`."
        )
        raise ImveraError(msg)
    return [by_id[group_id] for group_id in wanted]


def _member_at(group: Group, path: Path) -> GroupMember:
    candidates = set(catalog_path_candidates(path))
    member = next((m for m in group.members if m.path in candidates), None)
    if member is None:
        msg = f"{path} is not in duplicate group #{group.id}."
        raise ImveraError(msg)
    return member


def _prepare_trash_directory(directory: Path) -> None:
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        msg = f"Cannot create the trash directory {directory}: {exc.strerror or exc}"
        raise ImveraError(msg) from exc


def _trash_request(removal: Removal) -> TrashRequest:
    return TrashRequest(
        file_id=removal.file_id,
        image_id=removal.image_id,
        path=removal.path,
        sha256=removal.sha256,
        keeper_image_id=removal.keeper_image_id,
        keeper_path=removal.keeper_path,
        keeper_size_bytes=removal.keeper_size_bytes,
        reason=removal.reason,
    )


@dataclass(frozen=True, slots=True)
class _GroupView:
    """Renders groups with their keeper, approvals and whether removal is automatic."""

    auto_remove: Collection[AutoRemoveMethod]
    approved: frozenset[int]
    ranking: KeeperRanking

    def keeper(self, group: Group) -> GroupMember:
        return suggested_keeper(group, self.ranking.rank)

    def chosen_by(self, group: Group) -> list[str]:
        """The keeper criteria that decided a near or ai group's keeper."""
        if group.kind is DuplicateKind.EXACT:
            return []
        return list(self.ranking.deciding_criteria(keeper_order(group)))

    def assessment(self, member: GroupMember) -> Assessment | None:
        return self.ranking.assessments.get(member.image_id)

    def details(self, member: GroupMember) -> list[str]:
        """Size and assessment notes for one member of a near or ai group."""
        notes = [f"{member.width}x{member.height}"] if member.width else []
        notes.append(format_bytes(member.size_bytes))
        if assessment := self.assessment(member):
            notes.append(f"quality {assessment.quality}")
            if assessment.watermark:
                notes.append("watermark")
            if assessment.obscured:
                notes.append("hidden parts")
        return notes

    def marker(self, keeper: GroupMember, member: GroupMember) -> str:
        if member == keeper:
            return "keep"
        if member.storage_key == keeper.storage_key:
            return "link"  # same physical file as the keeper
        return "trash" if member.file_id in self.approved else ""

    def removal_note(self, group: Group) -> str:
        return "auto-remove" if is_auto_removable(group, self.auto_remove) else "needs approval"

    def group_json(self, group: Group) -> dict[str, Any]:
        keeper = self.keeper(group)
        return {
            "id": group.id,
            "kind": group.kind.value,
            "auto_remove": is_auto_removable(group, self.auto_remove),
            "keeper_chosen_by": self.chosen_by(group),
            "members": [
                {
                    "file_id": m.file_id,
                    "image_id": m.image_id,
                    "path": m.path,
                    "size_bytes": m.size_bytes,
                    "sha256": m.sha256,
                    "width": m.width,
                    "height": m.height,
                    "is_keeper": m == keeper,
                    "same_file_as_keeper": m != keeper and m.storage_key == keeper.storage_key,
                    "approved_for_removal": m.file_id in self.approved,
                    "phash_distance": m.phash_distance,
                    "dhash_distance": m.dhash_distance,
                    "mirrored": m.mirrored,
                    "assessment": _assessment_json(self.assessment(m)),
                }
                for m in group.members
            ],
        }

    def print_group(self, group: Group, number: int) -> None:
        label = f"#{group.id}" if group.id is not None else f"{number}"
        keeper = self.keeper(group)
        note = self.removal_note(group)
        typer.echo("")
        if group.kind is DuplicateKind.EXACT:
            first = group.members[0]
            copies = plural(group.redundant_copies + 1, "copy", "copies")
            links = len(group.members) - group.redundant_copies - 1
            extra = f" (+{plural(links, 'hardlink/symlink path')})" if links else ""
            typer.echo(
                f"[exact {label}] {copies}{extra}, sha256 {first.sha256[:12]}, "
                f"{format_bytes(first.size_bytes)} each; {note}"
            )
            for member in group.members:
                typer.echo(f"  {self.marker(keeper, member):<5}  {member.path}")
        elif group.kind is DuplicateKind.AI:
            typer.echo(
                f"[ai {label}] {len({m.image_id for m in group.members})} images the vision "
                f"model judged the same photo; {note}:"
            )
            for member in group.members:
                details = ", ".join(self.details(member))
                typer.echo(f"  {self.marker(keeper, member):<5}  {member.path}  ({details})")
        else:
            typer.echo(
                f"[near {label}] {len({m.image_id for m in group.members})} images; {note}; "
                "distances to the first one:"
            )
            for member in group.members:
                mirrored = ", mirrored" if member.mirrored else ""
                details = ", ".join(self.details(member))
                typer.echo(
                    f"  {self.marker(keeper, member):<5}  {member.path}  ({details}, "
                    f"phash {member.phash_distance}, dhash {member.dhash_distance}{mirrored})"
                )
        if chosen_by := self.chosen_by(group):
            typer.echo(f"  keeper chosen by: {', '.join(chosen_by)}")


def _assessment_json(assessment: Assessment | None) -> dict[str, Any] | None:
    if assessment is None:
        return None
    return {
        "watermark": assessment.watermark,
        "obscured": assessment.obscured,
        "quality": assessment.quality,
        "reason": assessment.reason,
    }


def _report_json(report: DuplicateReport, view: _GroupView) -> dict[str, Any]:
    return {
        "dry_run": report.dry_run,
        "near_enabled": report.near_enabled,
        "redundant_copies": report.redundant_copies,
        "redundant_bytes": report.redundant_bytes,
        "outdated_hashes": report.outdated_hashes,
        "exact": [view.group_json(group) for group in report.exact],
        "near": [view.group_json(group) for group in report.near],
    }


def _print_report(report: DuplicateReport, view: _GroupView) -> None:
    if report.dry_run:
        typer.echo("Dry run: groups were not stored.")
    copies = plural(report.redundant_copies, "redundant copy", "redundant copies")
    typer.echo(
        f"Exact duplicates: {plural(len(report.exact), 'group')}, "
        f"{copies} ({format_bytes(report.redundant_bytes)})"
    )
    if report.near_enabled:
        typer.echo(f"Near duplicates: {plural(len(report.near), 'group')}")
        if report.outdated_hashes:
            typer.echo(
                f"  {plural(report.outdated_hashes, 'image')} skipped: hashed by an older "
                "version or with other hashing.perceptual settings. Run `imvera scan` to "
                "re-hash them."
            )
    else:
        typer.echo("Near duplicates: not checked")
    for number, group in enumerate([*report.exact, *report.near], start=1):
        view.print_group(group, number)


def _pair_json(pair: CandidatePair) -> dict[str, Any]:
    return {
        "image_a": pair.image_a,
        "image_b": pair.image_b,
        "path_a": pair.path_a,
        "path_b": pair.path_b,
        "phash_distance": pair.phash_distance,
        "dhash_distance": pair.dhash_distance,
        "mirrored": pair.mirrored,
    }


def _ai_report_json(report: AiCheckReport, view: _GroupView, base_url: str) -> dict[str, Any]:
    return {
        "dry_run": report.dry_run,
        "model": report.model,
        "base_url": base_url,
        "judge_version": report.judge_version,
        "min_confidence": report.min_confidence,
        "candidates": report.candidates,
        "already_checked": report.already_checked,
        "linked": report.linked,
        "pending": report.pending,
        "outdated_hashes": report.outdated_hashes,
        "checked": [
            {
                **_pair_json(item.pair),
                "verdict": item.judgement.verdict.value,
                "confidence": item.judgement.confidence,
                "reason": item.judgement.reason,
            }
            for item in report.checked
        ],
        "failed": [{**_pair_json(item.pair), "message": item.message} for item in report.failed],
        "stopped": report.stopped,
        "groups": [view.group_json(group) for group in report.groups],
    }


def _print_ai_report(report: AiCheckReport, view: _GroupView, base_url: str) -> None:
    if report.dry_run:
        typer.echo("Dry run: nothing was sent to the model, and nothing was stored.")
    typer.echo(f"Model: {report.model} at {base_url}")
    typer.echo(
        f"Candidate pairs: {report.candidates} ({report.already_checked} checked before, "
        f"{report.linked} already grouped through other pairs)"
    )
    if report.outdated_hashes:
        typer.echo(
            f"  {plural(report.outdated_hashes, 'image')} skipped: hashed by an older version "
            "or with other hashing.perceptual settings. Run `imvera scan` to re-hash them."
        )
    if report.dry_run:
        typer.echo(f"Would ask about {plural(report.pending, 'pair')}.")
    else:
        counts = ", ".join(
            f"{report.verdict_count(verdict)} {verdict.value}" for verdict in AiVerdict
        )
        asked = len(report.checked) + len(report.failed)
        typer.echo(f"Asked about {plural(asked, 'pair')}: {counts}, {len(report.failed)} failed")
        if report.pending:
            typer.echo(
                f"{plural(report.pending, 'pair')} left for later runs (--limit or "
                "deduplication.ai.max_pairs)."
            )
    echo_list(
        "Same photo:",
        [
            f"{item.pair.path_a}  ~  {item.pair.path_b}  ({item.judgement.confidence:.2f}: "
            f"{item.judgement.reason or 'no reason given'})"
            for item in report.checked
            if item.judgement.verdict is AiVerdict.SAME
        ],
    )
    echo_list(
        f"Failed ({len(report.failed)}):",
        [f"{item.pair.path_a}  ~  {item.pair.path_b}: {item.message}" for item in report.failed],
    )
    if report.stopped is not None:
        typer.echo(f"Stopped early: {report.stopped}", err=True)
    stored = "" if report.dry_run else "; see `imvera duplicates list --kind ai`"
    typer.echo(
        f"AI duplicate groups (same photo, confidence >= {report.min_confidence:g}): "
        f"{plural(len(report.groups), 'group')}{stored}"
    )
    for number, group in enumerate(report.groups, start=1):
        view.print_group(group, number)


def _rank_report_json(
    report: AssessmentReport, groups: list[Group], view: _GroupView, base_url: str
) -> dict[str, Any]:
    return {
        "dry_run": report.dry_run,
        "model": report.model,
        "base_url": base_url,
        "assessor_version": report.assessor_version,
        "order": list(view.ranking.order),
        "pictures": report.targets,
        "already_assessed": report.already_assessed,
        "pending": report.pending,
        "assessed": [
            {
                "image_id": item.target.image_id,
                "path": item.target.path,
                **(_assessment_json(item.assessment) or {}),
            }
            for item in report.assessed
        ],
        "failed": [
            {"image_id": item.target.image_id, "path": item.target.path, "message": item.message}
            for item in report.failed
        ],
        "stopped": report.stopped,
        "groups": [view.group_json(group) for group in groups],
    }


def _print_rank_report(
    report: AssessmentReport, groups: list[Group], view: _GroupView, base_url: str
) -> None:
    if report.dry_run:
        typer.echo("Dry run: nothing was sent to the model, and nothing was stored.")
    typer.echo(f"Model: {report.model} at {base_url}")
    typer.echo(
        f"Pictures in near and ai groups: {report.targets} ({report.already_assessed} "
        "assessed before)"
    )
    if report.dry_run:
        typer.echo(f"Would assess {plural(report.pending, 'picture')}.")
    else:
        typer.echo(
            f"Assessed {plural(len(report.assessed), 'picture')}, {len(report.failed)} failed"
        )
        if report.pending:
            typer.echo(
                f"{plural(report.pending, 'picture')} left for later runs (--limit or "
                "deduplication.keeper.max_images)."
            )
    echo_list(
        f"Failed ({len(report.failed)}):",
        [f"{item.target.path}: {item.message}" for item in report.failed],
    )
    if report.stopped is not None:
        typer.echo(f"Stopped early: {report.stopped}", err=True)
    typer.echo(
        f"Keepers by {', '.join(view.ranking.order) or 'the largest picture'} "
        f"({plural(len(groups), 'group')}):"
    )
    for number, group in enumerate(groups, start=1):
        view.print_group(group, number)


def _approval_json(approval: Approval) -> dict[str, Any]:
    return {
        "group_id": approval.group.id,
        "kind": approval.group.kind.value,
        "keeper": approval.keeper.path,
        "files": [member.path for member in approval.redundant],
    }


def _pending_json(pending: PendingGroup) -> dict[str, Any]:
    return {
        "group_id": pending.group.id,
        "kind": pending.group.kind.value,
        "suggested_keeper": pending.keeper.path,
        "files": [member.path for member in pending.redundant],
    }


def _removal_json(
    plan: RemovalPlan,
    trashed: list[_Trashed],
    failures: list[tuple[str, str]],
    dry_run: bool,
    directory: Path,
) -> dict[str, Any]:
    return {
        "dry_run": dry_run,
        "trash_directory": str(directory),
        "removed": [
            {
                "path": t.removal.path,
                "keeper": t.removal.keeper_path,
                "kind": t.removal.kind.value,
                "approved": t.removal.approved,
                "size_bytes": t.removal.size_bytes,
                "trash_id": t.item.id if t.item else None,
                "trash_path": t.item.trash_path if t.item else None,
                "purge_after": t.item.purge_after.isoformat() if t.item else None,
            }
            for t in trashed
        ],
        "removed_bytes": sum(t.removal.size_bytes for t in trashed),
        "skipped": [{"path": s.path, "reason": s.reason} for s in plan.skipped],
        "failed": [{"path": path, "message": message} for path, message in failures],
        "awaiting_approval": [_pending_json(pending) for pending in plan.awaiting_approval],
    }


def _print_removal(
    plan: RemovalPlan,
    trashed: list[_Trashed],
    failures: list[tuple[str, str]],
    dry_run: bool,
    directory: Path,
) -> None:
    size = format_bytes(sum(t.removal.size_bytes for t in trashed))
    lines = [f"{t.removal.path}  (keeps {t.removal.keeper_path})" for t in trashed]
    if dry_run:
        typer.echo("Dry run: nothing was moved.")
        typer.echo(
            f"Would move {plural(len(trashed), 'file')} ({size}) to the trash in {directory}."
        )
        echo_list("Would move:", lines)
    else:
        typer.echo(f"Moved {plural(len(trashed), 'file')} ({size}) to the trash in {directory}.")
        if trashed and (item := trashed[-1].item):
            typer.echo(
                "`imvera restore` brings them back; `imvera trash purge` deletes them after "
                f"{item.purge_after:%Y-%m-%d %H:%M} UTC."
            )
        echo_list("Moved:", lines)
    echo_list(f"Skipped ({len(plan.skipped)}):", [f"{s.path}: {s.reason}" for s in plan.skipped])
    echo_list(f"Failed ({len(failures)}):", [f"{path}: {message}" for path, message in failures])
    if plan.awaiting_approval:
        echo_list(
            f"Awaiting approval ({plural(len(plan.awaiting_approval), 'group')}; see "
            "`imvera duplicates list`, then `imvera duplicates approve ID`):",
            [
                f"#{p.group.id} ({p.group.kind.value}): keep {p.keeper.path}, remove "
                f"{plural(len(p.redundant), 'file')}"
                for p in plan.awaiting_approval
            ],
        )
