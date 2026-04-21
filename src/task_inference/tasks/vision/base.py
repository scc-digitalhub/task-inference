# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for vision task output schemas."""
from __future__ import annotations

from pydantic import BaseModel, Field

from ...protocol.v2 import Datatype, InferenceResponse, ResponseOutput
from ...utils import decode_image, encode_image

_OUT_ORIGINAL_IMAGE = "original_image"
OUT_ORIGINAL_IMAGE = _OUT_ORIGINAL_IMAGE
_PARAM_RETURN_ORIGINAL_IMAGES = "return_original_images"
PARAM_RETURN_ORIGINAL_IMAGES = _PARAM_RETURN_ORIGINAL_IMAGES


class VisionTaskOutput(BaseModel):
    """Base output model for all vision tasks.

    Vision tasks may optionally include the original input images in the OIP
    response so downstream consumers can keep a direct input-output mapping.
    """

    original_images: list[bytes] | None = Field(
        None,
        description="Optional pass-through of the original input images",
    )
    include_original_images: bool = Field(False, exclude=True)

    def _append_original_images_output(
        self,
        outputs: list[ResponseOutput],
    ) -> None:
        """Append the optional ``original_image`` output tensor."""
        if not self.include_original_images or self.original_images is None:
            return
        outputs.append(
            ResponseOutput(
                name=_OUT_ORIGINAL_IMAGE,
                shape=[len(self.original_images)],
                datatype=Datatype.BYTES,
                data=[encode_image(img) for img in self.original_images],
            )
        )

    @staticmethod
    def _append_optional_image_matrix_output(
        outputs: list[ResponseOutput],
        tensor_name: str,
        image_matrix: list[list[bytes]] | None,
    ) -> None:
        """Append an optional nested image tensor shaped ``[-1, -1]``."""
        if image_matrix is None:
            return
        n = len(image_matrix)
        m = min(len(per_image) for per_image in image_matrix) if image_matrix else 0
        outputs.append(
            ResponseOutput(
                name=tensor_name,
                shape=[n, m],
                datatype=Datatype.BYTES,
                data=[[encode_image(img) for img in per_image] for per_image in image_matrix],
            )
        )

    @staticmethod
    def _parse_optional_images_output(
        response: InferenceResponse,
        tensor_name: str,
    ) -> list[bytes] | None:
        """Read an optional ``[-1]`` BYTES image tensor from a response."""
        try:
            tensor = response.get_output(tensor_name)
        except KeyError:
            return None
        data = tensor.data or []
        return [decode_image(img) for img in data]

    @staticmethod
    def _parse_optional_image_matrix_output(
        response: InferenceResponse,
        tensor_name: str,
    ) -> list[list[bytes]] | None:
        """Read an optional ``[-1, -1]`` BYTES image tensor from a response."""
        try:
            tensor = response.get_output(tensor_name)
        except KeyError:
            return None
        matrix = tensor.data or []
        return [[decode_image(img) for img in per_image] for per_image in matrix]
