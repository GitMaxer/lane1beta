"""Research-only bounded physical admission; no target or score enters policy."""
from dataclasses import dataclass
from types import SimpleNamespace
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.evaluation.native_generation_probe import (
    _native_clock, _observe_raw_eos, _validate_observed_rollout)
from tools.probes.native_full_vocab_retention import digest

DOSES = (0, 3, 6, 12)

@dataclass(frozen=True)
class EventReceipt:
    prompt_sha256: str
    eventful: bool
    physical_ticks: int
    receipt_sha256: str

def choose_idle_dose(prompts, probe):
    """Probe each candidate from its own identical anchor; stop at first full coverage."""
    prompts = tuple(prompts)
    if not prompts or any(type(p) is not str or not p.strip() for p in prompts) or len(set(prompts)) != len(prompts):
        raise ValueError("unique nonempty training prompts required")
    pins = tuple(data_sha256(p) for p in prompts)
    attempts = []
    for dose in DOSES:
        rows = tuple(probe(dose, prompts))
        if (len(rows) != len(pins) or any(
            type(r) is not EventReceipt or r.prompt_sha256 != pin
            or type(r.eventful) is not bool or type(r.physical_ticks) is not int
            or r.physical_ticks <= 0 or type(r.receipt_sha256) is not str
            or len(r.receipt_sha256) != 64
            or any(c not in "0123456789abcdef" for c in r.receipt_sha256)
            for r, pin in zip(rows, pins, strict=True))):
            raise ValueError("invalid physical admission receipt")
        attempts.append((dose, rows))
        if all(r.eventful for r in rows):
            return dose, attempts
    return None, attempts

def scout_first_event(core, prompt, cache):
    """One real native greedy distribution; retain event availability, not answer."""
    if any((core.learning_enabled, core.life.learning_enabled,
            core.spiking_language_loop.learning_enabled)):
        raise RuntimeError("physical admission requires closed learning")
    owner = digest(core)
    start = _native_clock(core)
    with core.evaluation_context(external_backup_cache=cache):
        with _observe_raw_eos(core, strict=True, recovery_cap=1) as receipts:
            result = core.pure_neural_generate_response(
                prompt, max_tokens=1, use_ngrams=False, beam_width=1,
                branch_factor=1, mesh_recovery_extra_windows=1,
                release_adaptation=True, query_preparation_mode="phase")
        end = _native_clock(core)
        if (len(receipts) != 1 or receipts[0]["position"] != 0
                or receipts[0]["prefix"] != [] or result.get("query_preparation_mode") != "phase"):
            raise RuntimeError("not a single target-blind native first event")
        verified = _validate_observed_rollout(core, SimpleNamespace(prompt=prompt),
            result, receipts, start_tick=start, end_tick=end, max_tokens=1,
            recovery_cap=1, release_adaptation=True)
        row = EventReceipt(data_sha256(prompt), receipts[0]["eventful"], end-start,
                           verified["observed_receipt_sha256"])
    if digest(core) != owner or _native_clock(core) != start:
        raise RuntimeError("admission scout rollback failed")
    return row
