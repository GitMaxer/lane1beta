"""Wave50: experimental native SLL credit balancing, never a decoding rule.

A fresh, owner-bound training scope observes only consumed, scored Mesh
prediction receipts. The two class means use prior native NLL, not token
frequency or a synthetic loss. No extra update, target exposure at inference,
or gain above the existing physiological ceiling.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import math

_SCOPE = ContextVar("native_token_balance", default=None)
KINDS = ("content", "eos")


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


class TokenErrorBalance:
    """Bounded class-wise EMA of observed pre-update NLL."""
    def __init__(self):
        self._mean = dict.fromkeys(KINDS)
        self._counts = dict.fromkeys(KINDS, 0)

    def gain(self, kind, native, *, enabled):
        if kind not in KINDS or not _finite(native) or not 0 <= native <= 2.2 or type(enabled) is not bool:
            raise ValueError("Invalid native token credit control")
        own = self._mean[kind]
        others = self._mean[KINDS[1-KINDS.index(kind)]]
        # Missing evidence is NOT zero error. No intervention until both
        # classes have consumed genuine scored events.
        factor = 1.
        if enabled and own is not None and others is not None and others > own:
            factor = .5 + .5 * own / others
        return {"kind": kind, "native_gain": float(native), "factor": factor,
                "applied_gain": float(native)*factor,
                "prior_mean_nll": dict(self._mean), "prior_scored": dict(self._counts)}

    def observe(self, kind, receipt):
        if kind not in KINDS:
            raise ValueError("Invalid token class")
        status = receipt["loss_status"]
        loss = receipt["loss"]
        if status != "scored":
            if loss is not None or status not in ("eventless", "not_updated", "not_computed_by_scope"):
                raise ValueError("Unscored token cannot supply a native loss")
            return
        if receipt["mesh_event_available"] is not True or not _finite(loss) or loss < 0:
            raise ValueError("Native eventful finite nonnegative NLL required")
        previous = self._mean[kind]
        self._mean[kind] = float(loss) if previous is None else .75*previous + .25*float(loss)
        self._counts[kind] += 1


class _TrainingScope:
    def __init__(self, core, max_ticks, balance, episodic_contrast=None, physiology=None):
        self.core = core
        self.max_ticks = max_ticks
        self.balance = balance
        self.episodic_contrast = episodic_contrast
        if physiology is None:
            self.physiology = None
        else:
            from .physiological_stabilization import PhysiologicalStabilizer
            self.physiology = PhysiologicalStabilizer(physiology)
        self.query_rows = []
        self.executed_ticks = 0
        self.errors = TokenErrorBalance()

    def admit_tick(self):
        if self.executed_ticks >= self.max_ticks:
            raise TimeoutError("Wave50 executed training tick budget exhausted")
        self.executed_ticks += 1

    def control(self, target, eos, native):
        return self.errors.gain("eos" if target == eos else "content", native,
                                enabled=self.balance)

    def consume(self, control, receipt, update):
        self.errors.observe(control["kind"], receipt)
        return {**control, "enabled": self.balance,
                "readout_applied_delta_norm": update.get("readout_applied_delta_norm"),
                "mesh_credit_event_ticks": update.get("mesh_credit_event_ticks")}


def current_training_scope(core, *, physical_tick=False):
    scope = _SCOPE.get()
    if scope is None or scope.core is not core:
        return None
    # Query preparation deliberately closes cortical plasticity for a real
    # native tick even inside the training wrapper. Those ticks still count;
    # only active training may consume or modify token credit.
    if (getattr(core, "_evaluation_depth", 0) or not core.learning_enabled
            or not core.life.learning_enabled or (not physical_tick and not core.life.training_active)):
        raise RuntimeError("Wave50 scope is restricted to active native training")
    return scope


@contextmanager
def token_training_scope(core, *, max_ticks, balance, episodic_contrast=None, physiology=None):
    if (type(max_ticks) is not int or not 1 <= max_ticks <= 8192
            or type(balance) is not bool
            or (episodic_contrast is not None and type(episodic_contrast) is not bool)):
        raise ValueError("Invalid Wave50 training scope")
    if _SCOPE.get() is not None:
        raise RuntimeError("Nested Wave50 training scope")
    if (getattr(core, "_evaluation_depth", 0) or not core.learning_enabled
            or not core.life.learning_enabled or core.life.training_active):
        raise RuntimeError("Wave50 requires a paused learning-enabled native owner")
    scope = _TrainingScope(core, max_ticks, balance, episodic_contrast, physiology)
    token = _SCOPE.set(scope)
    try:
        yield scope
    finally:
        _SCOPE.reset(token)
