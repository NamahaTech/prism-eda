"""Explicit linear box interpolation; masks and poses are never guessed."""

from __future__ import annotations

from typing import Any


def box_at(keyframes: list[dict[str, Any]], time: float) -> dict[str, Any] | None:
    """Resolve one object/camera track. Outside markers terminate visibility.

    Returns a derived value with source keyframe IDs; does not save an annotation.
    No extrapolation, no interpolation across uncertain or outside keyframes.
    """
    frames = sorted(keyframes, key=lambda a: a["start"])
    identities = {
        (a["episode_id"], a["stream_id"], a["object_id"], a["kind"]) for a in frames
    }
    if len(identities) != 1 or any(
        a["kind"] != "box" or not a["object_id"] for a in frames
    ):
        raise ValueError("Supply one nonempty box track for one object and camera")
    if len({a["start"] for a in frames}) != len(frames):
        raise ValueError("Track has duplicate timestamps")
    for a in frames:
        if a["start"] == time:
            return (
                None
                if a["attributes"].get("outside")
                else {
                    "geometry": dict(a["geometry"]),
                    "origin": a["origin"],
                    "source_ids": [a["id"]],
                }
            )
    left = next((a for a in reversed(frames) if a["start"] < time), None)
    right = next((a for a in frames if a["start"] > time), None)
    if (
        left is None
        or right is None
        or any(
            a["attributes"].get("outside") or a["status"] != "annotated"
            for a in (left, right)
        )
    ):
        return None
    fraction = (time - left["start"]) / (right["start"] - left["start"])
    return {
        "geometry": {
            k: left["geometry"][k]
            + fraction * (right["geometry"][k] - left["geometry"][k])
            for k in ("x", "y", "width", "height")
        },
        "origin": "interpolated",
        "source_ids": [left["id"], right["id"]],
    }
