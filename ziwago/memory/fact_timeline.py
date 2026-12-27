"""Opt-in bitemporal fact timeline separating valid_time vs acquisition_time.

Prevents fact revisions from masquerading as catastrophic forgetting and marks
REM-recombined bridges strictly as ``inferred`` instead of ``observed``
(Wave40 memory direction & Issue #18).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Provenance = Literal["observed", "inferred"]


@dataclass(frozen=True)
class FactRecord:
    fact_id: str
    subject: str
    predicate: str
    value: str
    valid_time: int
    acquisition_time: int
    provenance: Provenance
    source_tick: int

    def __post_init__(self) -> None:
        for name in ("fact_id", "subject", "predicate", "value"):
            val = getattr(self, name)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"{name} must be a nonempty string")
        for name in ("valid_time", "acquisition_time", "source_tick"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.provenance not in ("observed", "inferred"):
            raise ValueError(f"Unknown provenance: {self.provenance!r}")


class BitemporalFactLedger:
    """Append-only bitemporal fact store with strict revision vs forgetting audit."""

    def __init__(self) -> None:
        self._records: list[FactRecord] = []

    def append(self, record: FactRecord) -> None:
        if not isinstance(record, FactRecord):
            raise TypeError("record must be a FactRecord")
        if any(r.fact_id == record.fact_id for r in self._records):
            raise ValueError(f"Duplicate fact_id: {record.fact_id!r}")
        self._records.append(record)

    def query(self, subject: str, predicate: str, *,
              as_of_valid: int, as_of_acquisition: int,
              allow_inferred: bool = False) -> FactRecord | None:
        candidates = [
            r for r in self._records
            if r.subject == subject
            and r.predicate == predicate
            and r.valid_time <= as_of_valid
            and r.acquisition_time <= as_of_acquisition
            and (allow_inferred or r.provenance == "observed")
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda r: (r.valid_time, r.acquisition_time, r.source_tick))
        return candidates[-1]

    def classify_change(self, subject: str, predicate: str,
                        old_value: str, new_value: str,
                        *, valid_time_a: int, valid_time_b: int) -> str:
        """Distinguish genuine world revision from contradiction/forgetting."""
        if old_value == new_value:
            return "unchanged"
        if valid_time_b > valid_time_a:
            return "fact_revision"
        if valid_time_b == valid_time_a:
            return "contradiction_or_forgetting"
        return "retroactive_correction"
