# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Shared encode/decode helpers used by task schemas and implementations."""
from __future__ import annotations

import io
from pathlib import Path

from PIL import Image

# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

ImageLike = bytes | Path | str
"""Accepted image sources: raw bytes, a filesystem path, or a URL string."""


def load_image_bytes(source: ImageLike) -> bytes:
    """Return raw image bytes regardless of the *source* type.

    * ``bytes`` - returned as-is.
    * :class:`~pathlib.Path` / filesystem string - the file is read.
    """
    if isinstance(source, bytes):
        return source
    path = Path(source)
    return path.read_bytes()


def encode_image(source: ImageLike) -> str:
    """Return a bytes suitable for an OIP v2 ``BYTES`` tensor element."""
    return load_image_bytes(source) 


def decode_image(s: str) -> bytes:
    """Decode OIP v2 ``BYTES`` tensor element back to raw image bytes."""
    return s


def bytes_to_pil(image_bytes: bytes) -> Image.Image:
    """Open image bytes as a :class:`~PIL.Image.Image`."""
    return Image.open(io.BytesIO(image_bytes))


def pil_to_bytes(image: Image.Image, fmt: str = "PNG") -> bytes:
    """Serialise a :class:`~PIL.Image.Image` to bytes in the given *fmt*."""
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return buf.getvalue()


def crop_image(
    image_bytes: bytes,
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    fmt: str = "PNG",
) -> bytes:
    """Crop an image using pixel coordinates and return the cropped bytes.

    Coordinates are clamped to image bounds and normalised to ensure at least
    a 1x1 crop region.
    """
    image = bytes_to_pil(image_bytes)
    width, height = image.size

    x0 = int(round(min(xmin, xmax)))
    y0 = int(round(min(ymin, ymax)))
    x1 = int(round(max(xmin, xmax)))
    y1 = int(round(max(ymin, ymax)))

    left = max(0, min(width - 1, x0)) if width > 0 else 0
    top = max(0, min(height - 1, y0)) if height > 0 else 0
    right = max(left + 1, min(width, x1)) if width > 0 else 0
    bottom = max(top + 1, min(height, y1)) if height > 0 else 0

    cropped = image.crop((left, top, right, bottom))
    return pil_to_bytes(cropped, fmt=fmt)


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------

AudioLike = bytes | Path | str
"""Accepted audio sources: raw bytes or a filesystem path."""


def load_audio_bytes(source: AudioLike) -> bytes:
    """Return raw audio bytes regardless of the *source* type."""
    if isinstance(source, bytes):
        return source
    return Path(source).read_bytes()


def encode_audio(source: AudioLike) -> str:
    """Return a string suitable for an OIP v2 ``BYTES`` tensor element."""
    return load_audio_bytes(source) 


def decode_audio(b64: str) -> bytes:
    """Decode a OIP v2 ``BYTES`` tensor element back to raw audio bytes."""
    return b64 
