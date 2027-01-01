"""`imvera duplicates ai-check`: candidate pairs, the OpenAI-compatible judge, verdicts and
ai groups. No real model runs: a fake judge stands in for it, and the real judge talks to a
fake OpenAI-compatible server on localhost."""

import base64
import io
import json
import random
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar, Protocol

import pytest
import yaml
from PIL import Image
from typer.testing import CliRunner, Result

import imvera.cli.duplicates
from imvera.cli import app
from imvera.config import load_settings
from imvera.deduplication import AiVerdict, HashedImage, near_duplicate_pairs
from imvera.deduplication.ai_judge import (
    JudgeError,
    JudgeUnavailableError,
    OpenAIDuplicateJudge,
    PairJudgement,
    encode_image,
    parse_judgement,
)
from imvera.quality import Assessment
from imvera.quality.ai_assessor import OpenAIImageAssessor
from imvera.tagging.models import PairModel, loaded

type Sizes = frozenset[tuple[int, int]]
type Decide = Callable[[Sizes], PairJudgement | Exception]

# --- candidate pairs ----------------------------------------------------------------------


def _flip_bits(value: int, count: int, rng: random.Random) -> int:
    for bit in rng.sample(range(64), count):
        value ^= 1 << bit
    return value


def _brute_force_pairs(
    images: list[HashedImage], phash: int, dhash: int, mirrored: bool
) -> set[tuple[int, int]]:
    def close(p1: int, d1: int, p2: int, d2: int) -> bool:
        return (p1 ^ p2).bit_count() <= phash and (d1 ^ d2).bit_count() <= dhash

    found: set[tuple[int, int]] = set()
    for i, one in enumerate(images):
        for other in images[i + 1 :]:
            match = close(one.phash, one.dhash, other.phash, other.dhash)
            if mirrored:
                for a, b in ((one, other), (other, one)):
                    if b.phash_mirror is not None and b.dhash_mirror is not None:
                        match = match or close(a.phash, a.dhash, b.phash_mirror, b.dhash_mirror)
            if match:
                found.add((min(one.image_id, other.image_id), max(one.image_id, other.image_id)))
    return found


@pytest.mark.parametrize(("phash", "dhash"), [(2, 3), (6, 8), (14, 18)])
@pytest.mark.parametrize("mirrored", [False, True])
def test_pairs_match_brute_force(phash: int, dhash: int, mirrored: bool) -> None:
    rng = random.Random(phash * 100 + dhash)
    images: list[HashedImage] = []
    for cluster in range(40):
        base_p, base_d = rng.getrandbits(64), rng.getrandbits(64)
        mirror_p, mirror_d = rng.getrandbits(64), rng.getrandbits(64)
        for member in range(rng.randrange(1, 5)):
            image_id = cluster * 10 + member
            has_mirror = rng.random() < 0.8
            if rng.random() < 0.2:  # a flipped copy: its hashes are the original's mirror ones
                own_p, own_d, m_p, m_d = mirror_p, mirror_d, base_p, base_d
            else:
                own_p, own_d, m_p, m_d = base_p, base_d, mirror_p, mirror_d
            images.append(
                HashedImage(
                    image_id,
                    _flip_bits(own_p, rng.randrange(0, 12), rng),
                    _flip_bits(own_d, rng.randrange(0, 14), rng),
                    _flip_bits(m_p, rng.randrange(0, 12), rng) if has_mirror else None,
                    _flip_bits(m_d, rng.randrange(0, 14), rng) if has_mirror else None,
                )
            )
    images.append(HashedImage(999, images[0].phash, images[0].dhash))  # identical hashes

    pairs = near_duplicate_pairs(
        images, phash_max_distance=phash, dhash_max_distance=dhash, match_mirrored=mirrored
    )

    keys = [(pair.image_a, pair.image_b) for pair in pairs]
    assert len(keys) == len(set(keys))
    assert set(keys) == _brute_force_pairs(images, phash, dhash, mirrored)
    assert all(pair.image_a < pair.image_b for pair in pairs)
    sums = [pair.phash_distance + pair.dhash_distance for pair in pairs]
    assert sums == sorted(sums)


def test_pairs_are_not_transitive() -> None:
    a = HashedImage(1, 0, 0)
    b = HashedImage(2, 0b111, 0)  # 3 bits from a
    c = HashedImage(3, 0b111111, 0)  # 3 bits from b, 6 from a

    pairs = near_duplicate_pairs([a, b, c], phash_max_distance=3, dhash_max_distance=0)

    assert [(p.image_a, p.image_b, p.phash_distance) for p in pairs] == [(1, 2, 3), (2, 3, 3)]


# --- answers and pictures -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ('{"verdict": "same", "confidence": 0.93, "reason": "Same shot, resized."}', "same"),
        ('```json\n{"verdict": "Similar", "confidence": 0.8, "reason": "x"}\n```', "similar"),
        (
            (
                '<think>{"verdict": "same"} maybe?</think> Answer: '
                '{"verdict": "different", "confidence": "70%", "reason": "other people"}'
            ),
            "different",
        ),
    ],
)
def test_parse_judgement(answer: str, expected: str) -> None:
    judgement = parse_judgement(answer)
    assert judgement.verdict is AiVerdict(expected)
    assert 0 <= judgement.confidence <= 1


def test_percentages_are_scaled() -> None:
    assert parse_judgement('{"verdict": "same", "confidence": 85}').confidence == 0.85


@pytest.mark.parametrize(
    "answer",
    [
        "",
        "They look the same to me.",
        '{"verdict": "duplicate", "confidence": 0.9}',
        '{"verdict": "same"}',
        '{"verdict": "same", "confidence": 3000}',
    ],
)
def test_unusable_answers_are_errors(answer: str) -> None:
    with pytest.raises(JudgeError):
        parse_judgement(answer)


def test_encode_image_scales_down_and_flattens_transparency() -> None:
    picture = Image.new("RGBA", (800, 400), (0, 0, 0, 0))

    url = encode_image(picture, max_size=200, quality=80)

    assert url.startswith("data:image/jpeg;base64,")
    decoded = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert decoded.size == (200, 100)
    darkest, _ = decoded.convert("L").getextrema()
    assert not isinstance(darkest, tuple)
    assert darkest > 240  # transparent areas became white


# --- the judge against a fake OpenAI-compatible server ------------------------------------


def completion(content: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "fake-vision",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ],
    }


def api_error(message: str) -> dict[str, Any]:
    return {"error": {"message": message, "type": "invalid_request_error"}}


SAME = completion('{"verdict": "same", "confidence": 0.95, "reason": "Same photo."}')


@dataclass
class FakeServer:
    url: str = ""
    requests: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    replies: list[tuple[int, dict[str, Any]]] = field(
        default_factory=list[tuple[int, dict[str, Any]]]
    )
    default: tuple[int, dict[str, Any]] = (200, SAME)


@pytest.fixture
def fake_api(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeServer]:
    """An OpenAI-compatible chat completions endpoint on localhost, like a local model
    server. Replies come from `replies` in order, then `default`."""
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "OPENAI_BASE_URL", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    state = FakeServer()
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                state.requests.append(
                    {
                        "path": self.path,
                        "body": body,
                        "authorization": self.headers["Authorization"],
                    }
                )
                status, payload = state.replies.pop(0) if state.replies else state.default
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - signature
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    state.url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def judge_config(base_url: str, **overrides: Any) -> dict[str, Any]:
    ai = load_settings().deduplication.ai.model_dump()
    return {**ai, "base_url": base_url, "model": "fake-vision", "max_retries": 0, **overrides}


def test_judge_sends_both_pictures_and_reads_the_verdict(
    fake_api: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MY_KEY", "secret-key")
    config = judge_config(fake_api.url, api_key_env="MY_KEY", max_image_size=64, temperature=0)
    pair = (Image.new("RGB", (640, 480), "red"), Image.new("RGB", (480, 640), "blue"))

    with loaded(OpenAIDuplicateJudge(), config) as judge:
        judgement = judge.process(pair)

    assert judgement == PairJudgement(AiVerdict.SAME, 0.95, "Same photo.")
    (request,) = fake_api.requests
    assert request["path"] == "/v1/chat/completions"
    assert request["authorization"] == "Bearer secret-key"
    body = request["body"]
    assert body["model"] == "fake-vision"
    assert body["temperature"] == 0
    assert body["response_format"]["type"] == "json_schema"
    content = body["messages"][-1]["content"]
    urls = [part["image_url"]["url"] for part in content if part["type"] == "image_url"]
    assert len(urls) == 2
    sizes = [Image.open(io.BytesIO(base64.b64decode(u.split(",", 1)[1]))).size for u in urls]
    assert sizes == [(64, 48), (48, 64)]


@pytest.mark.parametrize(
    ("response_format", "expected"), [("json_object", {"type": "json_object"}), ("none", None)]
)
def test_response_format_is_configurable(
    fake_api: FakeServer, response_format: str, expected: dict[str, str] | None
) -> None:
    config = judge_config(fake_api.url, response_format=response_format)
    pair = (Image.new("RGB", (8, 8)), Image.new("RGB", (8, 8)))

    with loaded(OpenAIDuplicateJudge(), config) as judge:
        judge.process(pair)

    body = fake_api.requests[0]["body"]
    assert body.get("response_format") == expected
    assert "temperature" not in body


def test_local_servers_need_no_api_key(fake_api: FakeServer) -> None:
    with loaded(OpenAIDuplicateJudge(), judge_config(fake_api.url)) as judge:
        judge.process((Image.new("RGB", (8, 8)), Image.new("RGB", (8, 8))))

    assert fake_api.requests[0]["authorization"] == "Bearer no-key"


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (401, JudgeUnavailableError),
        (404, JudgeUnavailableError),
        (400, JudgeError),
        (500, JudgeError),
    ],
)
def test_server_errors(fake_api: FakeServer, status: int, error: type[Exception]) -> None:
    fake_api.default = (status, api_error("nope"))

    with (
        loaded(OpenAIDuplicateJudge(), judge_config(fake_api.url)) as judge,
        pytest.raises(error, match="nope") as caught,
    ):
        judge.process((Image.new("RGB", (8, 8)), Image.new("RGB", (8, 8))))
    assert isinstance(caught.value, JudgeUnavailableError) == (error is JudgeUnavailableError)


def test_assessor_sends_one_picture_and_reads_the_assessment(fake_api: FakeServer) -> None:
    """The image assessor (`imvera duplicates rank`) talks to the same kind of server."""
    fake_api.default = (
        200,
        completion('{"watermark": true, "obscured": false, "quality": 6, "reason": "logo"}'),
    )
    config = judge_config(fake_api.url, max_image_size=64)

    with loaded(OpenAIImageAssessor(), config) as assessor:
        assessment = assessor.process(Image.new("RGB", (640, 480), "red"))

    assert assessment == Assessment(watermark=True, obscured=False, quality=6, reason="logo")
    (request,) = fake_api.requests
    body = request["body"]
    assert body["model"] == "fake-vision"
    assert body["response_format"]["json_schema"]["name"] == "image_assessment"
    content = body["messages"][-1]["content"]
    assert [part["type"] for part in content] == ["text", "image_url"]


def test_unreachable_server_is_unavailable(fake_api: FakeServer) -> None:
    config = judge_config("http://127.0.0.1:9/v1", timeout=5)

    with (
        loaded(OpenAIDuplicateJudge(), config) as judge,
        pytest.raises(JudgeUnavailableError, match="Cannot reach"),
    ):
        judge.process((Image.new("RGB", (8, 8)), Image.new("RGB", (8, 8))))
    assert fake_api.requests == []


# --- the command --------------------------------------------------------------------------


class FakeJudge(PairModel[PairJudgement]):
    """Decides by picture sizes, which identify the test photos."""

    name: ClassVar[str] = "fake"
    version: ClassVar[str] = "1"

    def __init__(self, decide: Decide) -> None:
        self.decide = decide
        self.asked: list[Sizes] = []
        self.loaded_with: dict[str, Any] | None = None

    def load(self, config: Any) -> None:
        self.loaded_with = dict(config)

    def process(self, pair: tuple[Image.Image, Image.Image]) -> PairJudgement:
        sizes = frozenset(image.size for image in pair)
        self.asked.append(sizes)
        result = self.decide(sizes)
        if isinstance(result, Exception):
            raise result
        return result

    def unload(self) -> None:
        self.loaded_with = None


class UseJudge(Protocol):
    """Make `imvera duplicates ai-check` use a FakeJudge deciding with `decide`."""

    def __call__(self, decide: Decide = ..., /) -> FakeJudge: ...


BIG, MEDIUM, SMALL = (640, 480), (480, 360), (320, 240)


def same(_: Sizes) -> PairJudgement:
    return PairJudgement(AiVerdict.SAME, 0.9, "same shot")


def medium_is_another_shot(sizes: Sizes) -> PairJudgement:
    if MEDIUM in sizes:
        return PairJudgement(AiVerdict.SIMILAR, 0.9, "other pose")
    return PairJudgement(AiVerdict.SAME, 0.9, "resized copy")


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    return tmp_path / "config.yaml"


@pytest.fixture
def configure(config_file: Path) -> Callable[..., None]:
    """Write the config file: catalog in tmp_path, EXIF off, a fake model, one request at
    a time (so the order of questions is predictable)."""

    def write(ai: dict[str, Any] | None = None, **sections: Any) -> None:
        config: dict[str, Any] = {
            "catalog": {"database": "catalog.db", "workers": 2},
            "metadata": {"read_exif": False},
            **sections,
        }
        dedup = config.setdefault("deduplication", {})
        dedup["ai"] = {"model": "fake-vision", "concurrency": 1, **(ai or {})}
        config_file.write_text(yaml.safe_dump(config))

    write()
    return write


@pytest.fixture
def invoke(
    configure: Callable[..., None],  # noqa: ARG001 - writes the default config file
    config_file: Path,
) -> Callable[..., Result]:
    runner = CliRunner()

    def run(*args: str | Path, expect: int = 0) -> Result:
        result = runner.invoke(app, ["--config", str(config_file), *map(str, args)])
        assert result.exit_code == expect, result.output
        return result

    return run


@pytest.fixture
def use_judge(monkeypatch: pytest.MonkeyPatch) -> UseJudge:
    def install(decide: Decide = same, /) -> FakeJudge:
        judge = FakeJudge(decide)
        monkeypatch.setattr(imvera.cli.duplicates, "OpenAIDuplicateJudge", lambda: judge)
        return judge

    return install


@pytest.fixture
def shots(photos: Path, render_photo: Callable[..., Image.Image]) -> Path:
    """One picture at three sizes (near-identical hashes), and an unrelated picture."""
    picture = render_photo(1)
    picture.save(photos / "big.jpg", quality=95)
    picture.resize(MEDIUM).save(photos / "medium.jpg", quality=90)
    picture.resize(SMALL).save(photos / "small.jpg", quality=85)
    render_photo(2).save(photos / "other.jpg")
    return photos


def as_json(result: Result) -> Any:
    return json.loads(result.stdout)


def group_paths(group: dict[str, Any]) -> list[str]:
    return sorted(Path(member["path"]).name for member in group["members"])


def test_ai_check_groups_what_the_model_calls_the_same_photo(
    invoke: Callable[..., Result], use_judge: UseJudge, shots: Path
) -> None:
    invoke("scan", shots)
    judge = use_judge(medium_is_another_shot)

    report = as_json(invoke("duplicates", "ai-check", "--format", "json"))

    assert report["candidates"] == 3  # the three sizes, pairwise; `other` is too different
    assert len(judge.asked) == 3
    assert judge.loaded_with is None  # unloaded again
    verdicts = {
        frozenset(Path(c[k]).name for k in ("path_a", "path_b")): c["verdict"]
        for c in report["checked"]
    }
    assert verdicts == {
        frozenset({"big.jpg", "small.jpg"}): "same",
        frozenset({"big.jpg", "medium.jpg"}): "similar",
        frozenset({"medium.jpg", "small.jpg"}): "similar",
    }
    (group,) = report["groups"]
    assert group_paths(group) == ["big.jpg", "small.jpg"]
    assert group["kind"] == "ai"
    assert group["auto_remove"] is False  # `ai` is not in auto_remove by default

    (stored,) = as_json(invoke("duplicates", "list", "--kind", "ai", "--format", "json"))
    assert group_paths(stored) == ["big.jpg", "small.jpg"]
    keeper = next(m for m in stored["members"] if m["is_keeper"])
    assert Path(keeper["path"]).name == "big.jpg"  # the largest picture stays


def test_verdicts_are_reused(
    invoke: Callable[..., Result], use_judge: UseJudge, shots: Path
) -> None:
    invoke("scan", shots)
    use_judge(medium_is_another_shot)
    invoke("duplicates", "ai-check")
    again = use_judge(medium_is_another_shot)

    report = as_json(invoke("duplicates", "ai-check", "--format", "json"))

    assert again.asked == []
    assert report["already_checked"] == 3
    assert [group_paths(g) for g in report["groups"]] == [["big.jpg", "small.jpg"]]


def test_pairs_already_joined_are_not_asked(
    invoke: Callable[..., Result], use_judge: UseJudge, shots: Path
) -> None:
    invoke("scan", shots)
    judge = use_judge(same)

    report = as_json(invoke("duplicates", "ai-check", "--format", "json"))

    assert len(judge.asked) == 2  # the third pair is joined through the first two
    assert report["linked"] == 1
    assert [group_paths(g) for g in report["groups"]] == [["big.jpg", "medium.jpg", "small.jpg"]]


def test_low_confidence_does_not_group(
    invoke: Callable[..., Result],
    use_judge: UseJudge,
    shots: Path,
    configure: Callable[..., None],
) -> None:
    invoke("scan", shots)
    use_judge(lambda _: PairJudgement(AiVerdict.SAME, 0.6, "probably"))

    assert as_json(invoke("duplicates", "ai-check", "--format", "json"))["groups"] == []

    # A lower threshold groups them from the stored verdicts, without asking again.
    configure(ai={"min_confidence": 0.5})
    judge = use_judge(same)
    report = as_json(invoke("duplicates", "ai-check", "--format", "json"))
    assert judge.asked == []
    assert len(report["groups"]) == 1


def test_limit(invoke: Callable[..., Result], use_judge: UseJudge, shots: Path) -> None:
    invoke("scan", shots)
    judge = use_judge(medium_is_another_shot)

    report = as_json(invoke("duplicates", "ai-check", "--limit", "1", "--format", "json"))

    assert len(judge.asked) == 1
    assert report["pending"] == 2
    assert "left for later runs" in invoke("duplicates", "ai-check", "--limit", "1").stdout


def test_dry_run_asks_and_stores_nothing(
    invoke: Callable[..., Result], use_judge: UseJudge, shots: Path
) -> None:
    invoke("scan", shots)
    judge = use_judge(same)

    report = as_json(invoke("duplicates", "ai-check", "--dry-run", "--format", "json"))

    assert report["dry_run"] is True
    assert report["pending"] == 3
    assert judge.asked == []
    assert judge.loaded_with is None
    assert as_json(invoke("duplicates", "list", "--kind", "ai", "--format", "json")) == []


def test_find_keeps_ai_groups(
    invoke: Callable[..., Result], use_judge: UseJudge, shots: Path
) -> None:
    invoke("scan", shots)
    use_judge(same)
    invoke("duplicates", "ai-check")

    invoke("duplicates", "find")

    kinds = [g["kind"] for g in as_json(invoke("duplicates", "list", "--format", "json"))]
    assert "ai" in kinds
    assert "near" in kinds


def test_ai_groups_need_approval_unless_auto_removed(
    invoke: Callable[..., Result],
    use_judge: UseJudge,
    shots: Path,
    configure: Callable[..., None],
) -> None:
    configure(deduplication={"near": {"enabled": False}})
    invoke("scan", shots)
    use_judge(medium_is_another_shot)
    invoke("duplicates", "find")
    invoke("duplicates", "ai-check")

    plan = as_json(invoke("duplicates", "remove", "--dry-run", "--format", "json"))
    assert plan["removed"] == []
    (pending,) = plan["awaiting_approval"]
    assert pending["kind"] == "ai"
    assert Path(pending["suggested_keeper"]).name == "big.jpg"

    configure(deduplication={"near": {"enabled": False}, "auto_remove": ["exact", "ai"]})
    plan = as_json(invoke("duplicates", "remove", "--dry-run", "--format", "json"))
    assert [Path(r["path"]).name for r in plan["removed"]] == ["small.jpg"]
    assert plan["removed"][0]["kind"] == "ai"


def test_unusable_server_stops_the_run(
    invoke: Callable[..., Result], use_judge: UseJudge, shots: Path
) -> None:
    invoke("scan", shots)
    answers: list[PairJudgement | Exception] = [
        PairJudgement(AiVerdict.SAME, 0.9, "same"),
        JudgeUnavailableError("Cannot reach the server"),
    ]
    judge = use_judge(lambda _: answers.pop(0))

    result = invoke("duplicates", "ai-check", "--format", "json", expect=1)

    report = as_json(result)
    assert "Cannot reach" in report["stopped"]
    assert len(judge.asked) == 2
    assert len(report["checked"]) == 1
    # The verdict from before the failure was stored and is not asked about again.
    again = use_judge(same)
    invoke("duplicates", "ai-check")
    assert len(again.asked) == 1


def test_repeated_failures_stop_the_run(
    invoke: Callable[..., Result],
    use_judge: UseJudge,
    photos: Path,
    render_photo: Callable[..., Image.Image],
) -> None:
    picture = render_photo(1)
    for size in range(300, 300 + 8 * 20, 20):  # 8 sizes: 28 candidate pairs
        picture.resize((size, size * 3 // 4)).save(photos / f"{size}.png")
    invoke("scan", photos)
    judge = use_judge(lambda _: JudgeError("no JSON verdict in the answer"))

    result = invoke("duplicates", "ai-check", "--limit", "0", expect=1)

    assert len(judge.asked) == 5
    assert "5 requests in a row failed" in result.output


def test_ai_check_needs_a_model(
    invoke: Callable[..., Result], configure: Callable[..., None], shots: Path
) -> None:
    invoke("scan", shots)
    configure(ai={"model": ""})

    result = invoke("duplicates", "ai-check", expect=1)

    assert "deduplication.ai.model" in result.output


def test_ai_check_against_a_local_openai_compatible_server(
    invoke: Callable[..., Result],
    configure: Callable[..., None],
    fake_api: FakeServer,
    shots: Path,
) -> None:
    """End to end: the real judge, as with Ollama or LM Studio on localhost."""
    configure(ai={"base_url": fake_api.url, "max_retries": 0, "concurrency": 2})
    invoke("scan", shots)

    result = invoke("duplicates", "ai-check")

    assert len(fake_api.requests) == 2  # the third pair was already joined
    assert "AI duplicate groups (same photo, confidence >= 0.8): 1 group" in result.stdout
    assert "[ai 1] 3 images" in result.stdout
