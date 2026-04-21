# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Example: image classification with optional original-image output.

Model: google/vit-base-patch16-224 (default)

Usage
-----
    python examples/transformers/vision/image_classification_original_image.py
    python examples/transformers/vision/image_classification_original_image.py path/to/image.jpg ./original.png
"""
from __future__ import annotations

import sys
from pathlib import Path

from task_inference import create_task
from task_inference.tasks.vision.image_classification import (
    ImageClassificationInput,
    ImageClassificationOutput,
)


def load_image(path: str) -> bytes:
    if path.startswith(("http://", "https://")):
        import urllib.request

        with urllib.request.urlopen(path) as response:
            return response.read()
    return Path(path).read_bytes()


def main() -> None:
    image_path = sys.argv[1] if len(sys.argv) > 1 else "./examples/image-classification.jpg"
    output_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("./classification-original-image.png")
    image_bytes = load_image(image_path)

    print("Loading model…")
    task = create_task("transformers", "image-classification")

    inp = ImageClassificationInput(
        images=[image_bytes],
        top_k=5,
        return_original_images=True,
    )
    print("Running image classification with original-image output…")
    resp = task(inp.to_inference_request())
    result = ImageClassificationOutput.from_inference_response(resp)

    print("\nResponse outputs:", [output.name for output in resp.outputs])
    print("Top predictions:")
    for i, prediction in enumerate(result.results[0], 1):
        print(f"  {i}. {prediction.label:40s}  {prediction.score:.4f}")

    if not result.original_images:
        raise RuntimeError("Expected original_image output when return_original_images=True")

    output_path.write_bytes(result.original_images[0])
    print(f"\nSaved original image to {output_path}")


if __name__ == "__main__":
    main()
