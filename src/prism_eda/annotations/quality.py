"""Deterministic annotation coverage and integrity evidence, without media uploads."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

from prism_eda.artifacts import Artifact
from prism_eda.catalog.models import DatasetCatalog
from prism_eda.evidence.models import Evidence, EvidenceScope, Finding
from prism_eda.results import AnalysisResult, AnalysisStatus

if TYPE_CHECKING:
    from .project import AnnotationProject


def covered_duration(intervals: list[tuple[float, float]]) -> float:
    total, last = 0.0, 0.0
    for start, end in sorted(intervals):
        total += max(0, end - max(last, start))
        last = max(last, end)
    return total


def profile_annotations(project: AnnotationProject) -> AnalysisResult:
    records = project.snapshot()["records"]
    episodes = [r for r in records if r["type"] == "episode"]
    streams = [r for r in records if r["type"] == "stream"]
    annotations = [r for r in records if r["type"] == "annotation"]
    missing = [r["id"] for r in streams if not Path(r["path"]).is_file()]
    rows = []
    for episode in episodes:
        selected = [a for a in annotations if a["episode_id"] == episode["id"]]
        covered = covered_duration(
            [
                (a["start"], a["end"])
                for a in selected
                if a["kind"] in {"task", "segment"}
            ]
        )
        rows.append(
            {
                "episode": episode["name"],
                "episode_id": episode["id"],
                "duration_seconds": episode["duration"],
                "activity_seconds": covered,
                "coverage": covered / episode["duration"]
                if episode["duration"]
                else None,
                "annotations": len(selected),
                "split": episode["split"],
                "outcome": episode["outcome"],
            }
        )
    paths: dict[str, set[str]] = {}
    splits = {e["id"]: e["split"] for e in episodes}
    for s in streams:
        split = splits[s["episode_id"]]
        if split != "unassigned":
            # A shared v3 shard can legitimately contain disjoint episodes.
            key = json.dumps(
                [
                    str(Path(s["path"]).resolve()),
                    s["metadata"].get("episode_index"),
                    s["offset"],
                ]
            )
            paths.setdefault(key, set()).add(split)
    repeated = sum(len(v) > 1 for v in paths.values())
    counts = dict(sorted(Counter(a["kind"] for a in annotations).items()))
    labels = dict(
        sorted(Counter(a["label"] for a in annotations if a["label"]).items())
    )
    value = {
        "episodes": rows,
        "kind_counts": counts,
        "label_counts": labels,
        "missing_stream_ids": missing,
        "cross_split_references": repeated,
        "uncertain_count": sum(a["status"] == "uncertain" for a in annotations),
    }
    evidence = Evidence.create(
        kind="annotation_quality",
        scope=EvidenceScope(),
        value=value,
        method="exact_annotation_manifest_scan",
        description="Annotation coverage and referenced media integrity",
        assumptions=(
            "Coverage does not establish semantic correctness.",
            "Leakage checks compare references, not video pixels.",
        ),
    )
    findings = []
    for count, title, summary in (
        (
            len(missing),
            "Referenced media is missing",
            "Restore or relink missing media.",
        ),
        (
            repeated,
            "Media references span dataset splits",
            "Review shared recordings before training and evaluation.",
        ),
    ):
        if count:
            findings.append(
                Finding.create(
                    title=title,
                    summary=f"{count}: {summary}",
                    severity="high",
                    confidence=1,
                    evidence_ids=(evidence.id,),
                )
            )
    fingerprint = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
    return AnalysisResult(
        goal="annotation_profile",
        status=AnalysisStatus.COMPLETED,
        summary=f"{len(episodes)} episodes with {len(annotations)} annotations.",
        catalog=DatasetCatalog(fingerprint, "annotation_manifest", 0, 0, 0, ()),
        evidence=(evidence,),
        findings=tuple(findings),
        artifacts=(
            Artifact.create(
                kind="metric_table",
                title="Episode annotation coverage",
                data={
                    "columns": [
                        {"key": key, "label": key.replace("_", " ").title()}
                        for key in (list(rows[0]) if rows else [])
                    ],
                    "rows": rows,
                },
                evidence_ids=(evidence.id,),
                metadata={
                    "description": "Exact manifest coverage; overlaps count once."
                },
            ),
        ),
        assumptions=evidence.assumptions,
        metadata={
            "schema_version": 1,
            "kind_counts": counts,
            "label_counts": labels,
            "episode_count": len(episodes),
            "stream_count": len(streams),
            "annotation_count": len(annotations),
        },
    )
