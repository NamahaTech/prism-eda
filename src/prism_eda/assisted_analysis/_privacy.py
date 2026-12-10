"""Keep unrestricted recipe prose out of provider payloads under column policies."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from prism_eda.evidence.models import Evidence, Finding
from prism_eda.privacy.models import PrivacyPolicy


def restricted_columns(catalog: Any, privacy: PrivacyPolicy) -> set[str]:
    return {
        str(column.name)
        for table in catalog.tables
        for column in table.columns
        if privacy.safe_column_name(str(column.name)) != str(column.name)
    }


def safe_findings(
    findings: Sequence[Finding], evidence: Sequence[Evidence], restricted: set[str]
) -> tuple[Finding, ...]:
    """Retain fully disclosed findings; leave original local results untouched.

    Recipe prose is not safely aliasable after generation. Suppress a finding
    when its evidence scopes include protected columns or its text mentions one.
    Opaque evidence IDs remain available; no raw evidence payload is sent.
    """
    blocked = {
        item.id for item in evidence if restricted.intersection(item.scope.columns)
    }
    return tuple(
        f
        for f in findings
        if not blocked.intersection(f.evidence_ids)
        and not any(
            name in (f.title + " " + f.summary + " " + (f.recommendation or ""))
            for name in restricted
        )
    )
