"""Bounded lossless mask-order conversion and shared skeleton contracts."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

MAX_MASK_PIXELS = 16_777_216


def dimensions(size: Any) -> tuple[int, int]:
    if (
        not isinstance(size, list | tuple)
        or len(size) != 2
        or any(type(v) is not int or v <= 0 for v in size)
        or size[0] * size[1] > MAX_MASK_PIXELS
    ):
        raise ValueError(
            "Mask dimensions must be positive and at most 16,777,216 pixels"
        )
    return size[0], size[1]


def runs_decode(counts: Any, size: Any, order: Literal["C", "F"] = "C") -> Any:
    h, w = dimensions(size)
    if (
        not isinstance(counts, list)
        or not counts
        or len(counts) > h * w + 1
        or any(type(v) is not int or v < 0 for v in counts)
        or sum(counts) != h * w
    ):
        raise ValueError("Mask RLE counts must cover exactly its declared dimensions")
    values = np.repeat(np.arange(len(counts), dtype=np.uint32) % 2, counts)
    return values.astype(np.uint8).reshape((h, w), order=order)


def runs_encode(mask: Any, order: Literal["C", "F"] = "C") -> list[int]:
    dimensions(list(mask.shape))
    flat = np.asarray(mask, dtype=np.uint8).ravel(order=order)
    if not np.isin(flat, [0, 1]).all():
        raise ValueError("Mask must be binary")
    boundaries = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    runs = np.diff(np.concatenate(([0], boundaries, [len(flat)]))).tolist()
    return ([0] if flat[0] else []) + runs


def native_mask(mask: Any) -> dict[str, Any]:
    if not np.any(mask):
        raise ValueError("Empty masks cannot represent a native foreground region")
    return {"size": list(mask.shape), "counts": runs_encode(mask), "order": "C"}


def compressed_counts(value: str, total: int) -> list[int]:
    """Decode COCO's signed 5-bit/delta RLE, validating before any allocation.

    Wire specification: cocodataset/cocoapi common/maskApi.c (rleFrString).
    This bounded decoder never passes unchecked run lengths to a C extension.
    """
    if len(value) > 7 * (total + 1):
        raise ValueError("Compressed mask exceeds its dimension bound")
    result: list[int] = []
    number = bits = covered = 0
    for character in value:
        code = ord(character) - 48
        if not 0 <= code <= 63 or bits >= 35:
            raise ValueError("Invalid compressed COCO RLE")
        number |= (code & 31) << bits
        bits += 5
        if code & 32:
            continue
        if code & 16:
            number -= 1 << bits
        if len(result) > 2:
            number += result[-2]
        if number < 0 or covered + number > total or len(result) > total:
            raise ValueError("Compressed COCO RLE exceeds image bounds")
        result.append(number)
        covered += number
        number = bits = 0
    if bits or covered != total:
        raise ValueError("Truncated or incomplete compressed COCO RLE")
    return result


def from_coco_rle(value: dict[str, Any], width: int, height: int) -> dict[str, Any]:
    h, w = dimensions(value.get("size"))
    if (w, h) != (width, height):
        raise ValueError("COCO mask dimensions do not match its image")
    counts = value.get("counts")
    if isinstance(counts, str):
        counts = compressed_counts(counts, h * w)
    return native_mask(runs_decode(counts, [h, w], "F"))


def to_coco_rle(g: dict[str, Any]) -> dict[str, Any]:
    return {
        "size": g["size"],
        "counts": runs_encode(runs_decode(g["counts"], g["size"]), "F"),
    }


def mask_bounds(g: dict[str, Any]) -> tuple[list[int], int]:
    pixels = runs_decode(g["counts"], g["size"])
    y, x = np.nonzero(pixels)
    if not len(x):
        raise ValueError("Mask must have foreground pixels")
    return [
        int(x.min()),
        int(y.min()),
        int(x.max() - x.min() + 1),
        int(y.max() - y.min() + 1),
    ], int(len(x))


def skeleton(g: dict[str, Any]) -> tuple[list[str], list[list[int]]]:
    points = g["points"]
    names = g.get("names", [f"point_{i + 1}" for i in range(len(points))])
    if (
        len(names) != len(points)
        or any(not isinstance(n, str) or not n for n in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Skeleton names must be unique and match the point count")
    edges = g.get("edges", [])
    if any(
        len(e) != 2 or any(type(i) is not int or not 0 <= i < len(points) for i in e)
        for e in edges
    ):
        raise ValueError("Skeleton edges must use zero-based point indices")
    return names, edges


def pose_box(g: dict[str, Any]) -> list[float]:
    if "bbox" in g:
        return list(g["bbox"])
    points = [p for p in g["points"] if len(p) == 2 or p[2] != 0]
    if not points:
        raise ValueError("An all-invisible pose requires an explicit bbox")
    x, y = [p[0] for p in points], [p[1] for p in points]
    box = [min(x), min(y), max(x) - min(x), max(y) - min(y)]
    if box[2] <= 0 or box[3] <= 0:
        raise ValueError("Degenerate pose needs an explicit positive-area bbox")
    return box
