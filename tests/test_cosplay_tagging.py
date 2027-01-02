import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import onnxruntime  # type: ignore[import-untyped]  # noqa: TID253
import pytest
import yaml
from PIL import Image
from typer.testing import CliRunner

from imvera.cli import app
from imvera.errors import ImveraError
from imvera.tagging import COSPLAY_SOURCE, AppliedTag, TagName, outranked_tags
from imvera.tagging.cosplay_tagger import CosplayTagger, to_pixels

LABELS = ["2B", "Frieren", "Raiden Shogun"]
runner = CliRunner()


class FakeSession:
    """Stands in for ONNX Runtime: reddish pictures are 2B, others are a toss-up."""

    revision = "a" * 40

    def __init__(self, _path: Path, providers: list[str]) -> None:
        assert providers == ["CPUExecutionProvider"]

    def get_modelmeta(self) -> SimpleNamespace:
        metadata = {"labels": json.dumps(LABELS), "revision": self.revision}
        return SimpleNamespace(custom_metadata_map=metadata)

    def get_inputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(shape=[1, 3, 8, 8])]

    def run(self, _outputs: None, feeds: dict[str, Any]) -> list[Any]:
        red, _, blue = feeds["pixels"][0].mean(axis=(1, 2))
        scores = [0.9, 0.06, 0.04] if red > blue else [0.3, 0.3, 0.4]
        return [np.array([scores], dtype=np.float32)]


@pytest.fixture
def model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(onnxruntime, "InferenceSession", FakeSession)
    path = tmp_path / "cosplay.onnx"
    path.write_bytes(b"model")
    return path


@pytest.fixture
def config_file(tmp_path: Path, photos: Path, model: Path) -> Path:
    """Two cataloged pictures: red.png (a confident 2B) and blue.png (unsure)."""
    Image.new("RGB", (32, 64), "red").save(photos / "red.png")
    Image.new("RGB", (32, 64), "blue").save(photos / "blue.png")
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "catalog": {"database": str(tmp_path / "catalog.db")},
                "scanner": {"roots": [str(photos)]},
                "metadata": {"read_exif": False},
                "tagging": {"order": ["cosplay"], "cosplay": {"model": str(model)}},
            }
        )
    )
    invoke(path, "scan")
    return path


def invoke(config_file: Path, *args: str) -> str:
    result = runner.invoke(app, ["--config", str(config_file), *args])
    assert result.exit_code == 0, result.output
    return result.stdout


def tag(config_file: Path, *args: str) -> dict[str, Any]:
    (report,) = json.loads(invoke(config_file, "tag", "--format", "json", *args))
    return report  # type: ignore[no-any-return]


def test_the_whole_picture_is_squashed_to_the_input_size() -> None:
    picture = Image.new("RGB", (40, 10), "blue")
    picture.paste("red", (0, 0, 20, 10))

    pixels = to_pixels(picture, (8, 8))

    assert pixels.shape == (1, 3, 8, 8)
    assert pixels.dtype == np.float32
    assert pixels[0, :, 0, 0].tolist() == [1, 0, 0]
    assert pixels[0, :, 7, 7].tolist() == [0, 0, 1]


def test_tagger_returns_characters_best_first(model: Path) -> None:
    tagger = CosplayTagger()
    tagger.load({"model": model, "min_confidence": 0.5})

    best, *rest = tagger.process(Image.new("RGB", (8, 8), "red"))

    assert best.tag == TagName("character", "2B")
    assert best.confidence == pytest.approx(0.9)
    assert [p.tag.name for p in rest] == ["Frieren", "Raiden Shogun"]
    assert tagger.tagger_version == "1-aaaaaaaaaaaa"


@pytest.mark.parametrize("path", [None, Path("/nowhere/model.onnx")])
def test_a_missing_model_is_explained(path: Path | None) -> None:
    with pytest.raises(ImveraError, match="No cosplay model"):
        CosplayTagger().load({"model": path, "min_confidence": 0.5})


def test_a_file_that_is_no_model_is_explained(tmp_path: Path) -> None:
    path = tmp_path / "broken.onnx"
    path.write_bytes(b"not a model")

    with pytest.raises(ImveraError, match=r"Cannot load the cosplay model .*broken\.onnx"):
        CosplayTagger().load({"model": path, "min_confidence": 0.5})


def test_only_confident_characters_are_stored(config_file: Path, photos: Path) -> None:
    report = tag(config_file)

    tags = {Path(item["path"]).name: item["tags"] for item in report["tagged"]}
    assert tags == {
        "red.png": [{"tag": "character:2B", "confidence": pytest.approx(0.9)}],
        "blue.png": [],
    }
    listed = invoke(config_file, "tag", "list", str(photos / "red.png"))
    assert "character:2B  (cosplay-characters 0.90)" in listed


def test_pictures_are_tagged_once_per_model_revision(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert tag(config_file, "--dry-run")["pending"] == 2
    assert len(tag(config_file)["tagged"]) == 2
    assert tag(config_file)["already_tagged"] == 2
    assert tag(config_file)["tagged"] == []

    monkeypatch.setattr(FakeSession, "revision", "b" * 40)

    assert len(tag(config_file)["tagged"]) == 2


def test_watch_tags_cosplay_without_a_vision_model(config_file: Path, photos: Path) -> None:
    invoke(config_file, "watch", "--once")

    assert "character:2B" in invoke(config_file, "tag", "list", str(photos / "red.png"))


def test_the_classifier_overrules_methods_listed_after_it() -> None:
    sure = AppliedTag(TagName("character", "2B"), COSPLAY_SOURCE, "1", 0.9)
    guess = AppliedTag(TagName("character", "A2"), "qwen3-vl", "1", 0.95)
    other = AppliedTag(TagName("general", "sword"), "qwen3-vl", "1", 0.8)

    assert outranked_tags([sure, guess, other], ["cosplay", "ai"]) == {guess}
    assert outranked_tags([sure, guess, other], ["ai", "cosplay"]) == {sure}
