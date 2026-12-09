"""Bounded, disclosed RGB normalization estimates for training exports."""

from __future__ import annotations

import subprocess
from typing import Any

import numpy as np


def rgb_statistics(
    stream: dict[str, Any], duration: float, frames: int = 8
) -> dict[str, Any]:
    """Uniformly sample eight presentation times, downsample to 32x32 RGB."""
    images = []
    for t in np.linspace(
        0, max(0, duration - 1 / max(1, stream["metadata"].get("fps_hint", 30))), frames
    ):
        source_time = (t - stream["offset"]) / stream["clock_scale"]
        if source_time < 0:
            raise ValueError("Camera does not cover the episode for statistics")
        output = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-protocol_whitelist",
                "file,pipe",
                "-ss",
                str(source_time),
                "-i",
                stream["path"],
                "-frames:v",
                "1",
                "-vf",
                "scale=32:32",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "pipe:1",
            ],
            capture_output=True,
            check=True,
            timeout=30,
        )
        if len(output.stdout) != 32 * 32 * 3:
            raise ValueError("Cannot decode an expected camera frame")
        images.append(
            np.frombuffer(output.stdout, dtype=np.uint8).reshape(32, 32, 3) / 255.0
        )
    values = np.stack(images)
    return {
        "min": values.min(axis=(0, 1, 2)).reshape(3, 1, 1).tolist(),
        "max": values.max(axis=(0, 1, 2)).reshape(3, 1, 1).tolist(),
        "mean": values.mean(axis=(0, 1, 2)).reshape(3, 1, 1).tolist(),
        "std": values.std(axis=(0, 1, 2)).reshape(3, 1, 1).tolist(),
        "count": [frames],
    }
