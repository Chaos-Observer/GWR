"""Full-frame RGB JPEG 2000 coding with a hard byte budget."""

from io import BytesIO
from math import isfinite
from numbers import Integral, Real

import numpy as np
from PIL import Image


JP2_MAGIC = b"\x00\x00\x00\x0cjP  \r\n\x87\n"


def encode_scenery(image, target_ratio) -> bytes:
    """Encode a nonempty H x W x 3 uint8 array into at most raw_bytes / ratio.

    The ratio is a finite real >= 1. ValueError means the input is invalid or
    this encoder cannot fit a full-frame JP2 in the requested byte budget.
    Identical inputs and Pillow/OpenJPEG builds use identical coding settings.
    """
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim != 3 or image.shape[2] != 3 or not image.size):
        raise ValueError("image must be a nonempty H x W x 3 uint8 RGB array")
    if (isinstance(target_ratio, bool) or not isinstance(target_ratio, Real)
            or not isfinite(target_ratio) or target_ratio < 1):
        raise ValueError("target_ratio must be a finite compression ratio >= 1")
    raw = image.nbytes
    budget = int(raw / float(target_ratio))
    if budget < 85:  # Mandatory JP2 boxes before the main codestream.
        raise ValueError(f"JP2 budget too small: {budget} bytes")
    frame = Image.fromarray(image)
    levels = min(6, min(frame.size).bit_length())

    def trial(rate, irreversible):
        with BytesIO() as out:
            layers = [rate * 4, rate] if budget >= 2048 else [rate]
            frame.save(out, format="JPEG2000", irreversible=irreversible,
                       num_resolutions=levels, mct=1, codeblock_size=(64, 64),
                       progression="LRCP", quality_mode="rates", quality_layers=layers)
            return out.getvalue()

    # Prefer exact reconstruction for generous budgets; use 9/7 for tighter ones.
    if target_ratio <= 4:
        lossless = trial(1, False)
        if len(lossless) <= budget:
            return lossless
        del lossless

    # OpenJPEG rates target the codestream, not its JP2 boxes. Correct the
    # requested payload by the measured excess, then verify the entire file.
    payload = max(1, budget - 85)
    while True:
        data = trial(raw / payload, True)
        if len(data) <= budget:
            return data
        if payload == 1:
            raise ValueError(f"cannot fit full-frame JP2 in budget of {budget} bytes")
        payload = max(1, payload - max(len(data) - budget, (payload + 49) // 50))


def decode_scenery(stream, target_resolution=None) -> np.ndarray:
    """Decode RGB JP2 bytes; optionally resample to (height, width)."""
    if not isinstance(stream, bytes) or not stream.startswith(JP2_MAGIC):
        raise ValueError("stream must be JP2 file bytes")
    with Image.open(BytesIO(stream), formats=["JPEG2000"]) as frame:
        if frame.mode != "RGB":
            raise ValueError("expected an RGB JP2 image")
        if target_resolution is not None:
            if (not isinstance(target_resolution, (tuple, list)) or len(target_resolution) != 2
                    or any(not isinstance(n, Integral) or isinstance(n, bool) or n <= 0
                           for n in target_resolution)):
                raise ValueError("target_resolution must contain positive integer (height, width)")
            height, width = map(int, target_resolution)
            if (width, height) != frame.size:
                return np.array(frame.resize((width, height), Image.Resampling.LANCZOS))
        return np.array(frame)
