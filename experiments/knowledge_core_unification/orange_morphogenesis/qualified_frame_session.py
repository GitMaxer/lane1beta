"""M449: process-local session leases over exact source maintenance.

A source-table owner identifies geometry, not which session owns a frame ID.
Two sessions can have the same source owner and epoch but different frames.
The new boundary prevents accidentally exchanging their frame capabilities.
It does not authenticate third parties or authorize native execution.
"""
from dataclasses import dataclass
from secrets import token_hex
from threading import RLock
from .source_maintenance_session import SourceMaintenanceSession

@dataclass(frozen=True)
class FrameSessionLease:
    session: str
    epoch: int
    source_owner: str
    source: str
    execution_permitted: bool = False

class QualifiedFrameSession:
    """Independent session namespace; exact current leases required on reads/writes."""
    def __init__(self, encoder, table, frames, *, cache_cells=False):
        self._lock = RLock()
        self._engine = SourceMaintenanceSession(encoder, table, frames, cache_cells=cache_cells)
        self._session = token_hex(32)

    @property
    def lease(self):
        with self._lock:
            epoch, owner, source = self._engine.source_identity
            return FrameSessionLease(self._session, epoch, owner, source)

    def _require(self, expected):
        if (type(expected) is not FrameSessionLease or type(expected.epoch) is not int
            or any(type(x) is not str for x in (expected.session, expected.source_owner, expected.source))
            or expected.execution_permitted is not False):
            raise ValueError("exact current local frame-session lease required")
        epoch, owner, source = self._engine.source_identity
        if (expected.session != self._session or expected.epoch != epoch
            or expected.source_owner != owner or expected.source != source):
            raise ValueError("exact current local frame-session lease required")

    def read(self, frame_id, *, expected):
        with self._lock:
            self._require(expected)
            return self._engine.decode_active(frame_id, expected_epoch=expected.epoch,
                                              expected_owner=expected.source_owner)

    def read_batch(self, frame_ids, *, expected, allow_missing=False):
        with self._lock:
            self._require(expected)
            return self._engine.decode_active_batch(frame_ids,expected_epoch=expected.epoch,
                    expected_owner=expected.source_owner,allow_missing=allow_missing)

    def revise(self, encoder, *, expected):
        with self._lock:
            self._require(expected)
            receipt = self._engine.update(encoder, expected_epoch=expected.epoch,
                                          expected_owner=expected.source_owner)
            return self.lease, receipt

    def snapshot(self, *, expected):
        with self._lock:
            self._require(expected)
            return self._engine.snapshot()
