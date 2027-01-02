"""Convert the GwenRB/cosplay-characters weights to the ONNX file the `cosplay` tagging
method loads (`imvera.tagging.cosplay_tagger`).

The model is published as PyTorch (timm) weights only. PyTorch is not a runtime dependency
of imvera, so this runs once, outside it. Download `config.json` and `model.safetensors` of
one revision of https://huggingface.co/GwenRB/cosplay-characters into a directory, then:

    uv run --no-project --with torch --with timm --with onnx --with onnxscript \\
        python tools/export_cosplay_model.py MODEL_DIR cosplay-characters.onnx --revision COMMIT

The result takes RGB pixels from 0 to 1 and returns one probability per character: the
normalisation and the softmax are part of the graph. The names and the revision are stored
in its metadata.
"""

import argparse
import json
from pathlib import Path

import onnx
import timm
import torch  # noqa: TID253 - a conversion script, not part of the package


class Classifier(torch.nn.Module):
    def __init__(self, model: torch.nn.Module, mean: list[float], std: list[float]) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.model((pixels - self.mean) / self.std).softmax(dim=1)


def export(model_dir: Path, output: Path, revision: str) -> None:
    model = timm.create_model(f"local-dir:{model_dir}", pretrained=True).float().eval()
    config = model.pretrained_cfg
    labels = list(config["label_names"])
    if len(labels) != model.num_classes:
        msg = f"{len(labels)} names for {model.num_classes} classes"
        raise ValueError(msg)
    classifier = Classifier(model, list(config["mean"]), list(config["std"])).eval()
    pixels = torch.rand(1, *config["input_size"])
    torch.onnx.export(
        classifier,
        (pixels,),
        output,
        input_names=["pixels"],
        output_names=["probabilities"],
        dynamo=True,
        external_data=False,
    )
    graph = onnx.load(output)
    onnx.helper.set_model_props(graph, {"labels": json.dumps(labels), "revision": revision})
    onnx.checker.check_model(graph)
    onnx.save(graph, output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert GwenRB/cosplay-characters to ONNX.")
    parser.add_argument("model_dir", type=Path, help="has config.json and model.safetensors")
    parser.add_argument("output", type=Path, help="the .onnx file to write")
    parser.add_argument("--revision", required=True, help="commit the weights were taken from")
    args = parser.parse_args()
    export(args.model_dir.resolve(), args.output, args.revision)


if __name__ == "__main__":
    main()
