"""Wave49: scoped, read-only native interventions and passive evidence.

No live configuration, checkpoint field, target, score override or EOS mask.
The scope belongs to one exclusively evaluated Flat and is reset on exit.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import math

_SCOPE = ContextVar("native_recall_probe", default=None)
ARMS = ("baseline", "ahp_block_080", "gaba_tonic_075", "hippocampal_cues_off",
        "extra_dwell_1", "beam2", "baseline_repeat")


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Nonfinite native recall actuator")
    return float(value)


class _Probe:
    def __init__(self, core, arm, max_ticks, capture_context_discrimination=False, capture_role_addressing=False, residual_bank=None, capture_native_scores=False):
        self.core = core
        self.arm = arm
        self.max_ticks = max_ticks
        self.capture_context_discrimination = capture_context_discrimination
        self.capture_role_addressing = capture_role_addressing
        self.capture_native_scores = capture_native_scores
        self.query_rows = []
        self.hippo_rows = []
        self.executed_ticks = 0
        self.actuator_rows = []
        self.residual_bank = residual_bank
        self.residual_live = {}

    def admit_tick(self):
        # Before any physical mutation. Includes speculative beam execution.
        if self.executed_ticks >= self.max_ticks:
            raise TimeoutError("Wave49 executed physical tick budget exhausted")
        self.executed_ticks += 1

    def apply(self, ctx, phase, tick):
        if phase != "awake":
            return
        if self.arm == "ahp_block_080":
            # >.65 selects the existing explicit H1 block rather than the
            # column's histamine fallback; do not modify any other effectors.
            before = ctx.get("ahp_block")
            if before is not None:
                before = _number(before)
            ctx["ahp_block"] = .80
            field = "ahp_block"
        elif self.arm == "gaba_tonic_075":
            before = _number(ctx.get("gaba_tonic", 1.))
            ctx["gaba_tonic"] = before * .75
            field = "gaba_tonic"
        else:
            return
        self.actuator_rows.append({"tick": int(tick), "field": field,
                                   "native": before, "applied": ctx[field]})


def current_probe(core):
    probe = _SCOPE.get()
    if probe is None or probe.core is not core:
        return None
    if (getattr(core, "_evaluation_depth", 0) <= 0 or core.learning_enabled
            or core.life.learning_enabled):
        raise RuntimeError("Wave49 requires nonplastic read-only native evaluation")
    return probe


@contextmanager
def recall_probe(core, arm, max_ticks, *, capture_context_discrimination=False, capture_role_addressing=False, residual_bank=None, capture_native_scores=False):
    from .context_reinstatement import ARMS as REINSTATEMENT_ARMS
    from .episodic_residual import ARMS as RESIDUAL_ARMS, ResidualBank
    if (arm not in (*ARMS,*REINSTATEMENT_ARMS,*RESIDUAL_ARMS) or type(max_ticks) is not int or not 1 <= max_ticks <= 65536
            or type(capture_context_discrimination) is not bool
            or type(capture_role_addressing) is not bool or type(capture_native_scores) is not bool):
        raise ValueError("Invalid Wave49 physical budget or arm")
    if ((arm in RESIDUAL_ARMS) != (residual_bank is not None)
            or residual_bank is not None and (not isinstance(residual_bank,ResidualBank)
                or residual_bank.core is not core or not residual_bank.sealed)):
        raise ValueError("Wave60 requires a sealed, owner-bound residual bank")
    if _SCOPE.get() is not None:
        raise RuntimeError("Nested Wave49 scope")
    probe = _Probe(core, arm, max_ticks, capture_context_discrimination, capture_role_addressing, residual_bank, capture_native_scores)
    token = _SCOPE.set(probe)
    try:
        current_probe(core)
        yield probe
    finally:
        _SCOPE.reset(token)


def competition_receipt(logits, token_ids, eos, eventful):
    """Compare native scores without selecting, modifying or masking a token."""
    import torch

    if (not eventful or not isinstance(logits, torch.Tensor) or logits.ndim != 1
            or logits.numel() != len(token_ids) or eos not in token_ids
            or not bool(torch.isfinite(logits).all())):
        return {"available": False, "reason": "no_event_or_valid_logit_evidence"}
    idx = token_ids.index(eos)
    score = logits[idx]
    # The native greedy winner breaks ties by vocabulary column.
    rank = 1 + int((logits > score).sum()) + int((logits[:idx] == score).sum())
    alternatives = []
    for offset, segment in ((0, logits[:idx]), (idx+1, logits[idx+1:])):
        if segment.numel():
            best = int(segment.argmax())
            alternatives.append((float(segment[best]), offset+best))
    other = min(alternatives, key=lambda x: (-x[0], x[1])) if alternatives else None
    row = {"available": True, "eos_id": eos, "eos_rank": rank,
            "eos_logit": float(score), "argmax_id": token_ids[int(logits.argmax())],
            "best_non_eos_id": token_ids[other[1]] if other else None,
            "best_non_eos_logit": other[0] if other else None,
            "eos_minus_best_non_eos": float(score)-other[0] if other else None}
    scope = _SCOPE.get()
    if scope is not None and scope.capture_native_scores:
        from .decoder_margin import score_receipt
        row["wave67_scores"] = score_receipt(logits,token_ids)
    return row


def physical_receipt(frames):
    """Compact actual native frame evidence; no synthesized activity."""
    fields = ("valid", "cell_count", "supra_count", "refractory_blocked_supra_count",
              "metabolic_blocked_supra_count", "emitted_supra_count", "ca_before_mean",
              "ca_after_mean", "atp_before_mean", "atp_after_mean",
              "ahp_conductance_used_mean")
    rows = []
    for frame in frames:
        telemetry = getattr(frame, "recurrent_telemetry", {}) or {}
        zones = getattr(frame, "refractory_dwell_by_zone", None) or {}
        chemistry = telemetry.get("global_chemistry", {}) or {}
        rows.append({"tick_id": int(frame.tick_id),
                     "active_zones": list(frame.active_zone_ids),
                     "gaba_tonic": chemistry.get("gaba_tonic"),
                     "zones": [{**{"zone_id": int(zone)},
                                **{k: row[k] for k in fields if k in row}}
                               for zone, row in sorted(zones.items()) if isinstance(row, dict)]})
    return rows
