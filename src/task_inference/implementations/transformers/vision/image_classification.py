# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""HuggingFace Transformers reference implementation - image classification."""
from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from transformers import pipeline

from ....tasks.vision.image_classification import (
    ClassificationResult,
    ImageClassificationInput,
    ImageClassificationOutput,
    ImageClassificationTask,
)
from ..base import TransformersTaskMixin

_DEFAULT_MODEL = "google/vit-base-patch16-224"


class TransformersImageClassificationTask(TransformersTaskMixin, ImageClassificationTask):
    """Image classification using a HuggingFace ``image-classification`` pipeline.

    Parameters
    ----------
    model_name:
        Any ``image-classification`` compatible model on the Hub.
        Defaults to ``google/vit-base-patch16-224``.
    device:
        Inference device or a sequence of devices for parallel multi-GPU execution.
    """

    def __init__(
        self,
        model_name: str = _DEFAULT_MODEL,
        device: str | int | Sequence[str | int] = "cpu",
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._devices = self._normalize_devices(device)
        self._pipes = [
            pipeline("image-classification", model=model_name, device=dev)
            for dev in self._devices
        ]

    @staticmethod
    def _normalize_pipeline_results(raw_results: Any, *, expected: int) -> list[list[dict[str, Any]]]:
        """Normalize pipeline outputs to always be list-per-image."""
        if expected == 0:
            return []
        if not isinstance(raw_results, list):
            raise RuntimeError("Unexpected pipeline output type for image-classification")

        # HF pipelines may return list[dict] for a single input image.
        if expected == 1 and raw_results and isinstance(raw_results[0], dict):
            return [raw_results]

        if len(raw_results) != expected:
            raise RuntimeError("Pipeline output length does not match input batch size")
        return raw_results

    def _run_pipe_batch(
        self,
        pipe: Any,
        indexed_images: Sequence[tuple[int, Any]],
        top_k: int,
    ) -> list[tuple[int, list[dict[str, Any]]]]:
        """Run one sub-batch on a single pipeline and return index-aligned outputs."""
        images = [img for _, img in indexed_images]
        raw = pipe(images, top_k=top_k)
        normalized = self._normalize_pipeline_results(raw, expected=len(indexed_images))
        return [
            (idx, per_image)
            for (idx, _), per_image in zip(indexed_images, normalized, strict=True)
        ]

    def process(self, inputs: ImageClassificationInput) -> ImageClassificationOutput:
        pil_images = [self._raw_to_pil(img) for img in inputs.images]
        if not pil_images:
            return ImageClassificationOutput(results=[])

        if len(self._pipes) == 1:
            raw = self._pipes[0](pil_images, top_k=inputs.top_k)
            batch_results = self._normalize_pipeline_results(raw, expected=len(pil_images))
        else:
            assignments: list[list[tuple[int, Any]]] = [[] for _ in self._pipes]
            for idx, image in enumerate(pil_images):
                assignments[idx % len(self._pipes)].append((idx, image))

            indexed_results: dict[int, list[dict[str, Any]]] = {}
            with ThreadPoolExecutor(max_workers=len(self._pipes)) as executor:
                futures = [
                    executor.submit(self._run_pipe_batch, pipe, indexed_images, inputs.top_k)
                    for pipe, indexed_images in zip(self._pipes, assignments, strict=True)
                    if indexed_images
                ]
                for future in futures:
                    for idx, per_image in future.result():
                        indexed_results[idx] = per_image

            batch_results = [indexed_results[i] for i in range(len(pil_images))]

        # pipeline returns list[list[dict]] for a batch of images
        return ImageClassificationOutput(
            results=[
                [ClassificationResult(label=r["label"], score=float(r["score"])) for r in per_image]
                for per_image in batch_results
            ]
        )
