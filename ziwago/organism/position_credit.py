"""Wave55: causal, bounded teacher credit; no decoding or token-logit rule."""
from collections import Counter
import math

KINDS = ("onset", "continuation", "eos")


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


class PositionCreditBalance:
    """One consumed native receipt per opportunity. Only past scores count."""

    def __init__(self, *, enabled):
        if type(enabled) is not bool:
            raise ValueError("Invalid position-credit switch")
        self.enabled = enabled
        self.nll = dict.fromkeys(KINDS)
        self.error = dict.fromkeys(KINDS)
        self.scored = dict.fromkeys(KINDS, 0)
        self.tokens = Counter()
        self._pending = None

    def control(self, target, position, eos, native):
        if (self._pending is not None or any(type(v) is not int or v < 0 for v in (target, position, eos))
                or not _number(native) or not 0 <= native <= 2.2):
            raise ValueError("Invalid or outstanding position-credit opportunity")
        kind = "eos" if target == eos else "onset" if position == 0 else "continuation"
        difficulty, recurrence = 1., 1.
        if self.enabled and all(self.scored.values()):
            max_nll, max_error = max(self.nll.values()), max(self.error.values())
            n = self.nll[kind] / max_nll if max_nll > 0 else 1.
            e = self.error[kind] / max_error if max_error > 0 else 1.
            difficulty = max(.5, min(1., (n+e)/2))
            if len(self.tokens) >= 2:
                recurrence = max(.5, min(1., math.sqrt((1+min(self.tokens.values()))/
                                                        (1+self.tokens[target]))))
        factor = difficulty*recurrence
        out = {"enabled": self.enabled, "kind": kind, "target": target, "position": position,
               "native_gain": float(native), "factor": factor, "applied_gain": float(native)*factor,
               "difficulty_factor": difficulty, "recurrence_factor": recurrence,
               "prior_nll": dict(self.nll), "prior_error": dict(self.error),
               "prior_scored": dict(self.scored), "prior_target_scored": self.tokens[target]}
        self._pending = out
        return out

    def consume(self, control, receipt):
        if (control is not self._pending or control is None
                or receipt["target_token_id"] != control["target"]
                or receipt["target_position"] != control["position"]):
            raise ValueError("Misaddressed or already consumed position credit")
        status, loss = receipt["loss_status"], receipt["loss"]
        if status == "scored":
            predicted = receipt["predicted_before_update"]
            if (receipt["mesh_event_available"] is not True or not _number(loss) or loss < 0
                    or type(predicted) is not int or predicted < 0):
                raise ValueError("Native eventful finite score required")
            k = control["kind"]
            error = float(predicted != control["target"])
            self.nll[k] = float(loss) if self.nll[k] is None else .75*self.nll[k]+.25*loss
            self.error[k] = error if self.error[k] is None else .75*self.error[k]+.25*error
            self.scored[k] += 1
            self.tokens[control["target"]] += 1
        elif status not in ("eventless", "not_updated", "not_computed_by_scope") or loss is not None:
            raise ValueError("Unscored receipt cannot contribute evidence")
        self._pending = None
        return {**control, "scored": status == "scored"}
