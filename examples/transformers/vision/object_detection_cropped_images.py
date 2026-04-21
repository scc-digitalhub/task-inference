# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Example: object detection with optional cropped-image output.

Model: facebook/detr-resnet-50 (default)

Usage
-----
    python examples/transformers/vision/object_detection_cropped_images.py
    python examples/transformers/vision/object_detection_cropped_images.py path/to/image.jpg ./crops/
"""
from __future__ import annotations

import sys
from pathlib import Path

from task_inference import create_task
from task_inference.tasks.vision.object_detection import (
    ObjectDetectionInput,
    ObjectDetectionOutput,
)
from task_inference.utils import bytes_to_pil


def load_image(path: str) -> bytes:
    if path.startswith(("http://", "https://")):
        import urllib.request

        with urllib.request.urlopen(path) as response:
            return response.read()
    return Path(path).read_bytes()


def main() -> None:
    image_path = sys.argv[1] if len(sys.argv) > 1 else "./examples/object-detection.jpg"
    output_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("./object-detection-crops")
    image_bytes = load_image(image_path)

    print("Loading model…")
    task = create_task("transformers", "object-detection")

    inp = ObjectDetectionInput(
        images=[image_bytes],
        threshold=0.5,
        return_cropped_images=True,
    )
    print("Running object detection with cropped-image output…")
    resp = task(inp.to_inference_request())
    result = ObjectDetectionOutput.from_inference_response(resp)

    detections = result.detections[0] if result.detections else []
    print("\nResponse outputs:", [output.name for output in resp.outputs])
    print(f"Detected {len(detections)} object(s):")
    for i, detection in enumerate(detections, 1):
        box = detection.box
        print(
            f"  {i}. {detection.label:30s} score={detection.score:.3f} "
            f"box=({box.xmin:.0f}, {box.ymin:.0f}, {box.xmax:.0f}, {box.ymax:.0f})"
        )

    if result.cropped_images is None or not result.cropped_images or not result.cropped_images[0]:
        raise RuntimeError("Expected cropped_image output when return_cropped_images=True")

    output_dir.mkdir(parents=True, exist_ok=True)
    for i, crop_bytes in enumerate(result.cropped_images[0], 1):
        out_file = output_dir / f"crop_{i}.png"
        out_file.write_bytes(crop_bytes)
        print(f"  saved {out_file} size={bytes_to_pil(crop_bytes).size}")


if __name__ == "__main__":
    main()
