#!/usr/bin/env python3
"""Package selected, aligned test pairs and optional COCO annotations for Android."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

import numpy as np
from PIL import Image

DATASETS = {"Noise": "BSD68", "Rain": "Rain100L", "Haze": "SOTS", "Blur": "GoPro", "LowLight": "LOL-v1"}


def checksum(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_image(source, destination):
    with Image.open(source) as image:
        rgb = image.convert("RGB")
        rgb.save(destination)
        return rgb.size


def package(selection, source_root, output):
    rows = json.loads(selection.read_text())
    images = []
    seen = set()
    for row in rows:
        group, name = row["group"], row["id"]
        if group not in DATASETS or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            raise ValueError(f"Invalid dataset group or image id: {group}, {name}")
        if (group, name) in seen or (row["split"] != "test" and not row["split"].startswith("test/")):
            raise ValueError(f"Duplicate image or non-test split: {group}/{name}")
        seen.add((group, name))
        if not row["source"].startswith("https://"):
            raise ValueError(f"Missing provenance for {name}")
        directory = output / group / name
        directory.mkdir(parents=True, exist_ok=True)
        clean, degraded = directory / "clean.png", directory / "input.png"
        dimensions = write_image(source_root / row["clean"], clean)
        extra = {}
        if group == "Noise":
            seed = row["seed"]
            with Image.open(clean) as image:
                pixels = np.asarray(image, dtype=np.float32)
                noise = np.random.default_rng(seed).normal(0, 25, pixels.shape)
                Image.fromarray(np.clip(np.rint(pixels + noise), 0, 255).astype(np.uint8)).save(degraded)
            extra.update(sigma=25, seed=seed, noise="numpy PCG64 Gaussian RGB, round and clip to [0,255]")
        elif write_image(source_root / row["input"], degraded) != dimensions:
            raise ValueError(f"Unaligned pair dimensions: {group}/{name}")

        def relative(path):
            return path.relative_to(output).as_posix()

        paths = [clean, degraded]
        if row.get("annotation"):
            if not row.get("annotationSource"):
                raise ValueError(f"Missing annotation provenance: {group}/{name}")
            source = selection.parent / row["annotation"]
            labels = json.loads(source.read_text())
            coco_id = row["cocoImageId"]
            declared = [image for image in labels["images"] if image["id"] == coco_id]
            if len(declared) != 1 or (declared[0]["width"], declared[0]["height"]) != dimensions:
                raise ValueError(f"Annotation and image dimensions differ: {group}/{name}")
            annotation = directory / "coco.json"
            shutil.copyfile(source, annotation)
            extra.update(annotation=relative(annotation), cocoImageId=coco_id, annotationSource=row["annotationSource"])
            paths.append(annotation)

        images.append(dict(id=f"{DATASETS[group]}-{name}", group=group, dataset=DATASETS[group],
                           upstreamImageId=name, split=row["split"], source=row["source"],
                           width=dimensions[0], height=dimensions[1], input=relative(degraded), clean=relative(clean),
                           sha256={relative(path): checksum(path) for path in paths}, **extra))
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / "manifest.tmp"
    temporary.write_text(json.dumps(dict(schemaVersion=1, images=images), indent=2) + "\n")
    temporary.replace(output / "manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("app/src/main/assets/datasets"))
    args = parser.parse_args()
    package(args.selection, args.source_root, args.output)
