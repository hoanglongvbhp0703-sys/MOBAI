#!/usr/bin/env python3
"""Export the three official checkpoints into the application asset contract."""
import argparse
from contextlib import chdir
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import onnx
import torch
from torch import nn
from torch.nn import functional as F

MIRAGE_SOURCE = "https://drive.google.com/file/d/13C-eso1XB5VlTUCmubzrEAB4b_aSsHzb/view"
MIRAGE_COMMIT = "926dc83646272a0d99b36f4bff496985ab064795"
YOLO_RELEASE = "https://github.com/ultralytics/assets/releases/download/v8.3.0/"


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def dynamic_gated_forward(block, source):
    """Use a fixed group count for the batch-one inference contract."""
    normalized = block.norm(source)
    gate, identity, channels = torch.split(block.gic1(normalized), block.split_indices, dim=1)
    size = block.kernel_size
    groups = block.split_indices[2]
    weights = block.kernel_generator(channels).reshape(groups, 1, size, size)
    filtered = F.conv2d(channels, weights, padding=size // 2, groups=groups)
    gated = block.act(gate / block.temperature) * torch.cat((identity, filtered), dim=1)
    return block.proj_out(block.drop_path(block.gic2(gated)) + source)


class RestorationGraph(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, source):
        model = self.model
        first = model.encoder_level1(model.patch_embed(source))
        second = model.encoder_level2(model.down1_2(first))
        third = model.encoder_level3(model.down2_3(second))
        latent = model.reduce_dim_level3(model.latent(model.down3_4(third)))
        merged = torch.cat((model.up4_3(latent), third), dim=1)
        decoded_third = model.decoder_level3(model.reduce_chan_level3(merged))
        merged = torch.cat((model.up3_2(decoded_third), second), dim=1)
        decoded_second = model.decoder_level2(model.reduce_chan_level2(merged))
        merged = torch.cat((model.up2_1(decoded_second), first), dim=1)
        return model.output(model.refinement(model.decoder_level1(merged))) + source


def publish(graph, checkpoint, destination, **metadata):
    if graph.suffix == ".onnx":
        onnx.checker.check_model(str(graph))
    metadata.update(
        precision="FP32",
        sha256=sha256(graph),
        checkpointSha256=sha256(checkpoint),
        schemaVersion=1,
    )
    manifest = destination / (graph.name + ".json")
    temporary = destination / (graph.name + ".tmp")
    temporary.write_bytes(graph.read_bytes())
    os.replace(temporary, destination / graph.name)
    temporary = manifest.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(metadata, indent=2) + "\n")
    os.replace(temporary, manifest)


def mirage(args, destination, directory):
    from types import MethodType

    repo = args.mirage_repo.resolve()
    revision = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    if revision != MIRAGE_COMMIT:
        raise ValueError(f"Expected upstream MIRAGE revision {MIRAGE_COMMIT}, got {revision}")
    if subprocess.check_output(["git", "-C", repo, "status", "--porcelain", "--untracked-files=no"], text=True).strip():
        raise ValueError("Use a clean copy of the pinned upstream MIRAGE code.")
    sys.path.insert(0, str(repo))
    from net.mirage_small import GatedCNNBlock, MIRAGE

    checkpoint = args.mirage.resolve()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    model = MIRAGE().eval()
    model.load_state_dict({key.removeprefix("net."): value for key, value in state.items()}, strict=True)
    graph = RestorationGraph(model).eval()
    height, width = args.mirage_static_shape or (64, 80)
    example = torch.linspace(0, 1, 3 * height * width, dtype=torch.float32).reshape(1, 3, height, width)
    with torch.inference_mode():
        reference = model(example)[0]
        for module in model.modules():
            if isinstance(module, GatedCNNBlock) and module.dynamic_conv:
                module.forward = MethodType(dynamic_gated_forward, module)
        torch.testing.assert_close(graph(example), reference, rtol=1e-4, atol=2e-5)
    target = directory / ("mirage-small-5deg-static.onnx" if args.mirage_static_shape else "mirage-small-5deg.onnx")
    axes = None if args.mirage_static_shape else {"image": {2: "height", 3: "width"}, "restored": {2: "height", 3: "width"}}
    with torch.no_grad():
        torch.onnx.export(graph, (example,), str(target), dynamo=False, opset_version=17,
                          input_names=["image"], output_names=["restored"], dynamic_axes=axes)
    publish(target, checkpoint, destination, model="MIRAGE Small 5-degradation", upstreamCommit=revision,
            source=MIRAGE_SOURCE, license="See upstream MIT code license and checkpoint terms.",
            inputLayout="NCHW", outputLayout="NCHW",
            shape=[1, 3, height, width] if args.mirage_static_shape else [1, 3, "height", "width"], range=[0, 1],
            padding="bottom/right reflection to multiple of 8; crop restored image to input dimensions",
            graphTransform="inference-only; original dynamic depthwise convolution with static channel groups for batch one")


def yolo(checkpoint, destination, directory, tflite):
    import shutil
    import ultralytics
    from ultralytics import YOLO

    if checkpoint.name not in {"yolo11n.pt", "yolo11n-seg.pt", "yolo11n-cls.pt"}:
        raise ValueError("Use official yolo11n.pt, yolo11n-seg.pt or yolo11n-cls.pt.")
    source = YOLO_RELEASE + checkpoint.name
    working = directory / checkpoint.name
    shutil.copyfile(checkpoint, working)
    model = YOLO(str(working))
    classification = checkpoint.stem.endswith("-cls")
    side = 224 if classification else 640
    graph = Path(model.export(format="onnx", imgsz=side, batch=1, dynamic=False, half=False,
                              nms=False, simplify=False, opset=17, device="cpu"))
    metadata = dict(model=checkpoint.stem, source=source, upstreamVersion="v8.3.0",
                    exporterVersion=ultralytics.__version__, license="AGPL-3.0 / Ultralytics Enterprise",
                    inputLayout="NCHW", outputLayout="NCHW", shape=[1, 3, side, side],
                    range=[0, 1], postprocess="raw YOLO11 COCO scores, class-aware NMS and optional mask prototypes")
    if classification:
        metadata.update(
            dataset="ImageNet-1K",
            labels=[model.names[index] for index in range(1000)],
            preprocess="RGB [0,1], bilinear resize shortest edge to 224 and center crop",
            postprocess="softmax probabilities in ImageNet-1K class order",
        )
    publish(graph, checkpoint, destination, **metadata)
    if tflite and not classification:
        from unittest.mock import patch
        from ultralytics.engine.exporter import Exporter

        # The Android app reads its own verified manifest, so TFLite metadata is optional.
        with chdir(directory), patch.object(Exporter, "_add_tflite_metadata", return_value=None):
            gpu_graph = Path(model.export(format="tflite", imgsz=640, batch=1, half=False, int8=False,
                                          nms=False, device="cpu")).resolve()
        standard_name = directory / (checkpoint.stem + ".tflite")
        shutil.copyfile(gpu_graph, standard_name)
        metadata.update(inputLayout="NHWC", outputLayout="NHWC", shape=[1, 640, 640, 3])
        publish(standard_name, checkpoint, destination, **metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirage", type=Path)
    parser.add_argument("--mirage-repo", type=Path)
    parser.add_argument("--mirage-static-shape", nargs=2, type=int, metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--yolo", type=Path, action="append", default=[])
    parser.add_argument("--yolo-tflite", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("app/src/main/assets/models"))
    args = parser.parse_args()
    if not args.mirage and not args.yolo:
        parser.error("Supply one or more checkpoint paths.")
    if bool(args.mirage) != bool(args.mirage_repo):
        parser.error("--mirage and --mirage-repo are required together.")
    if args.mirage_static_shape and (not args.mirage or any(value < 8 or value % 8 for value in args.mirage_static_shape)):
        parser.error("--mirage-static-shape requires MIRAGE and two positive multiples of 8.")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        if args.mirage:
            mirage(args, args.output, directory)
        for checkpoint in args.yolo:
            yolo(checkpoint, args.output, directory, args.yolo_tflite)


if __name__ == "__main__":
    main()
