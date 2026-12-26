"""Native checkpoint adapter for offline dual-path validation.

Caller must exclusively pause the core and isolate process-global RNG/cache
state between experiments. No live tensor references escape capture.
"""
from ziwago.organism.dual_path_validation import Checkpoint
from ziwago.organism.trainer_handoff import (
    HandoffError, _quiescent, _runtime_digests, _tick,
)


def capture_native_checkpoint(core, *, work: int = 0) -> Checkpoint:
    """Capture a canonical native fingerprint at a quiescent physical tick.

    The state payload is a fingerprint receipt, not a restorable snapshot.
    Work is caller supplied; this function does not measure execution cost.
    """
    if type(work) is not int or work < 0:
        raise ValueError("work must be a nonnegative integer")
    _quiescent(core)
    tick = _tick(core)
    digest, _, version = _runtime_digests(core)
    _quiescent(core)
    if _tick(core) != tick:
        raise HandoffError("Physical clock advanced during native capture")
    return Checkpoint(tick, {
        "format": "native-runtime-fingerprint-v1",
        "runtime_version": version,
        "runtime_sha256": digest,
    }, work)
