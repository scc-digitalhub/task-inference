# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Zero-shot object detection task - OIP v2 schema and conversion methods."""
from __future__ import annotations

from pydantic import BaseModel, Field

from ...protocol.v2 import Datatype, InferenceRequest, InferenceResponse, MetadataTensor, ParameterMetadata, RequestInput, ResponseOutput
from ...utils import crop_image, decode_image, encode_image
from ..base import BaseTask
from .base import OUT_ORIGINAL_IMAGE, PARAM_RETURN_ORIGINAL_IMAGES, VisionTaskOutput
from .object_detection import BoundingBox, DetectedObject

# ---------------------------------------------------------------------------
# OIP v2 tensor names
# ---------------------------------------------------------------------------

_IN_IMAGE = "image"                    # BYTES [-1]       images (batch)
_IN_CANDIDATE_LABELS = "candidate_labels"  # BYTES [-1]   candidate class labels
_OUT_LABELS = "label"                  # BYTES [-1, -1]   per-image detected class labels
_OUT_SCORES = "score"                  # FP32  [-1, -1]   per-image detection confidence scores
_OUT_BOXES = "box"                     # FP32  [-1, -1, 4] per-image bounding boxes
_OUT_CROPPED_IMAGE = "cropped_image"   # BYTES [-1, -1] optional per-detection cropped images
_PARAM_RETURN_CROPPED_IMAGES = "return_cropped_images"


# ---------------------------------------------------------------------------
# Python-level input / output schemas
# ---------------------------------------------------------------------------


class ZeroShotObjectDetectionInput(BaseModel):
    """Inputs for a zero-shot object detection request."""

    images: list[bytes] = Field(..., description="Raw image bytes")
    candidate_labels: list[str] = Field(..., min_length=1, description="Candidate class labels to detect")
    threshold: float = Field(0.1, ge=0.0, le=1.0, description="Confidence threshold for detections")
    return_cropped_images: bool = Field(
        False,
        description="If true, include per-detection cropped images in the response",
    )
    return_original_images: bool = Field(
        False,
        description="If true, include original input images in the response",
    )

    def to_inference_request(self) -> InferenceRequest:
        """Serialise to an OIP v2 :class:`InferenceRequest`."""
        return InferenceRequest(
            inputs=[
                RequestInput(
                    name=_IN_IMAGE,
                    shape=[len(self.images)],
                    datatype=Datatype.BYTES,
                    data=[encode_image(img) for img in self.images],
                ),
                RequestInput(
                    name=_IN_CANDIDATE_LABELS,
                    shape=[len(self.candidate_labels)],
                    datatype=Datatype.BYTES,
                    data=self.candidate_labels,
                ),
            ],
            parameters={
                "threshold": self.threshold,
                _PARAM_RETURN_CROPPED_IMAGES: self.return_cropped_images,
                PARAM_RETURN_ORIGINAL_IMAGES: self.return_original_images,
            },
        )

    @classmethod
    def from_inference_request(cls, request: InferenceRequest) -> "ZeroShotObjectDetectionInput":
        """Construct from an OIP v2 :class:`InferenceRequest`."""
        images = [decode_image(b) for b in (next(t for t in request.inputs if t.name == _IN_IMAGE).data or [])]
        label_inputs = [t for t in request.inputs if t.name == _IN_CANDIDATE_LABELS]
        candidate_labels = list(label_inputs[0].data or []) if label_inputs else []
        params = request.parameters or {}
        threshold = params.get("threshold", 0.1)
        return_cropped_images = params.get(_PARAM_RETURN_CROPPED_IMAGES, False)
        return_original_images = params.get(PARAM_RETURN_ORIGINAL_IMAGES, False)
        return cls(
            images=images,
            candidate_labels=candidate_labels,
            threshold=threshold,
            return_cropped_images=return_cropped_images,
            return_original_images=return_original_images,
        )


class ZeroShotObjectDetectionOutput(VisionTaskOutput):
    """Outputs of a zero-shot object detection request.

    ``detections`` is a list of per-image detection lists.
    """

    detections: list[list[DetectedObject]]
    cropped_images: list[list[bytes]] | None = Field(
        None,
        description="Optional per-detection cropped images",
    )
    include_cropped_images: bool = Field(False, exclude=True)

    def to_inference_response(self, model_name: str) -> InferenceResponse:
        """Convert to an OIP v2 :class:`InferenceResponse`."""
        labels = [[d.label for d in dets] for dets in self.detections]
        scores = [[d.score for d in dets] for dets in self.detections]
        boxes = [
            [v for d in dets for v in (d.box.xmin, d.box.ymin, d.box.xmax, d.box.ymax)]
            for dets in self.detections
        ]
        cropped_images = self.cropped_images
        if self.include_cropped_images and cropped_images is None and self.original_images is not None:
            cropped_images = [
                [
                    crop_image(
                        img,
                        det.box.xmin,
                        det.box.ymin,
                        det.box.xmax,
                        det.box.ymax,
                    )
                    for det in dets
                ]
                for img, dets in zip(self.original_images, self.detections, strict=False)
            ]
        n = len(self.detections)
        m = min(len(lbls) for lbls in labels) if labels else 0
        outputs = [
            ResponseOutput(name=_OUT_LABELS, shape=[n, m], datatype=Datatype.BYTES, data=labels),
            ResponseOutput(name=_OUT_SCORES, shape=[n, m], datatype=Datatype.FP32, data=scores),
            ResponseOutput(name=_OUT_BOXES, shape=[n, m, 4], datatype=Datatype.FP32, data=boxes),
        ]
        self._append_original_images_output(outputs)
        if self.include_cropped_images:
            self._append_optional_image_matrix_output(outputs, _OUT_CROPPED_IMAGE, cropped_images)
        return InferenceResponse(model_name=model_name, outputs=outputs)

    @classmethod
    def from_inference_response(cls, response: InferenceResponse) -> "ZeroShotObjectDetectionOutput":
        """Construct from an OIP v2 :class:`InferenceResponse`."""
        labels_per = response.get_output(_OUT_LABELS).data or []
        scores_per = response.get_output(_OUT_SCORES).data or []
        boxes_per = response.get_output(_OUT_BOXES).data or []
        original_images = cls._parse_optional_images_output(response, OUT_ORIGINAL_IMAGE)
        cropped_images = cls._parse_optional_image_matrix_output(response, _OUT_CROPPED_IMAGE)
        detections = []
        for lbls, scs, bxs in zip(labels_per, scores_per, boxes_per, strict=False):
            img_dets = []
            for i, (lbl, sc) in enumerate(zip(lbls, scs, strict=False)):
                xmin, ymin, xmax, ymax = bxs[i * 4 : i * 4 + 4]
                img_dets.append(
                    DetectedObject(
                        label=lbl,
                        score=sc,
                        box=BoundingBox(xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax),
                    )
                )
            detections.append(img_dets)
        return cls(detections=detections, original_images=original_images, cropped_images=cropped_images)


# ---------------------------------------------------------------------------
# Abstract task definition
# ---------------------------------------------------------------------------


class ZeroShotObjectDetectionTask(BaseTask[ZeroShotObjectDetectionInput, ZeroShotObjectDetectionOutput]):
    """Task definition for zero-shot object detection.

    OIP v2 request tensors
    ----------------------
    * ``image``             -- ``BYTES [-1]``       images (batch)
    * ``candidate_labels``  -- ``BYTES [-1]``       candidate class labels
    * parameter ``threshold`` -- ``float``

    OIP v2 response tensors
    -----------------------
    * ``label``  -- ``BYTES  [-1, -1]``      per-image list of detected class labels
    * ``score``  -- ``FP32   [-1, -1]``      per-image list of detection confidence scores
    * ``box``    -- ``FP32   [-1, -1, 4]``   per-image list of bounding boxes [xmin, ymin, xmax, ymax]
    """

    TASK_NAME = "zero-shot-object-detection"
    INPUT_SCHEMA = ZeroShotObjectDetectionInput
    OUTPUT_SCHEMA = ZeroShotObjectDetectionOutput

    METADATA_INPUTS = [
        MetadataTensor(name="image", datatype=Datatype.BYTES, shape=[-1]),
        MetadataTensor(name="candidate_labels", datatype=Datatype.BYTES, shape=[-1]),
    ]
    METADATA_OUTPUTS = [
        MetadataTensor(name="label", datatype=Datatype.BYTES, shape=[-1, -1]),
        MetadataTensor(name="score", datatype=Datatype.FP32, shape=[-1, -1]),
        MetadataTensor(name="box", datatype=Datatype.FP32, shape=[-1, -1, 4]),
        MetadataTensor(name=OUT_ORIGINAL_IMAGE, datatype=Datatype.BYTES, shape=[-1]),
        MetadataTensor(name=_OUT_CROPPED_IMAGE, datatype=Datatype.BYTES, shape=[-1, -1]),
    ]
    METADATA_PARAMETERS = [
        ParameterMetadata(
            name="threshold",
            datatype="fp64",
            required=False,
            default=0.1,
            description="Confidence threshold for detections",
        ),
        ParameterMetadata(
            name=_PARAM_RETURN_CROPPED_IMAGES,
            datatype="bool",
            required=False,
            default=False,
            description="If true, include per-detection cropped images",
        ),
        ParameterMetadata(
            name=PARAM_RETURN_ORIGINAL_IMAGES,
            datatype="bool",
            required=False,
            default=False,
            description="If true, include original input images in the response",
        ),
    ]
