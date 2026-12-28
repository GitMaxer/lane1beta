"""Wave56: structural transition credit behind the native teacher boundary.

Structural distinct/shared positions are derived only from pinned supervised
train sequences. They are NOT semantic, punctuation or inference labels.
"""
from collections import Counter
import math
from .position_credit import PositionCreditBalance

KINDS = ("onset", "distinct_transition", "shared_transition", "unresolved_transition", "eos")
MODES = ("position_aware", "transition_balance", "transition_contrast")


class TransitionPlan:
    def __init__(self, sequences, eos):
        if type(eos) is not int or eos < 0 or len(sequences) < 2:
            raise ValueError("At least two supervised sequences required")
        self.eos = eos
        self.sequences = {}
        for key, ids in sequences.items():
            seq = tuple(ids)
            if (not isinstance(key,str) or not key or not seq
                    or any(type(t) is not int or t < 0 or t == eos for t in seq)):
                raise ValueError("Invalid pinned transition sequence")
            self.sequences[key] = (*seq,eos)
        self.by_position = {}
        for seq in self.sequences.values():
            for pos, t in enumerate(seq[1:-1],1):
                self.by_position.setdefault(pos,Counter())[t] += 1
        self.shared_tokens = frozenset(next(iter(c)) for c in self.by_position.values()
                                      if len(c)==1 and sum(c.values())>=2)

    def kind(self, key, prefix, target, position, eos):
        seq = self.sequences.get(key)
        if (seq is None or type(position) is not int or not 0 <= position < len(seq)
                or tuple(prefix) != seq[:position] or type(target) is not int
                or target != seq[position] or eos != self.eos):
            raise ValueError("Transition teacher differs from pinned sequence")
        if target == eos:
            return "eos"
        if position == 0:
            return "onset"
        counts = self.by_position[position]
        if len(counts) > 1:
            return "distinct_transition"
        return "shared_transition" if sum(counts.values()) >= 2 else "unresolved_transition"


class TransitionCredit:
    """Compare Wave55 with two independent, bounded extensions.

    A missed distinguishable transition may use the original native gain.
    Correct shared transitions with prior real success receive half the
    Wave55 gain (floor .25 native). Contrast only redistributes CE negative
    mass to an actual wrong shared/EOS/repeating winner, never forward logits.
    """
    def __init__(self, plan, mode):
        if not isinstance(plan,TransitionPlan) or mode not in MODES:
            raise ValueError("Invalid transition-credit controller")
        self.plan, self.mode = plan, mode
        self.base = PositionCreditBalance(enabled=True)
        self.shared_success = Counter()
        self._pending = None

    def control(self, key, prefix, target, position, eos, native, predicted):
        if self._pending is not None or (predicted is not None and
                (type(predicted) is not int or predicted < 0)):
            raise ValueError("Invalid or outstanding transition prediction")
        kind = self.plan.kind(key,prefix,target,position,eos)
        base = self.base.control(target,position,eos,native)
        factor = base["factor"]
        previous = self.shared_success[(position,target)]
        wrong = predicted is not None and predicted != target
        reason = "wave55"
        if self.mode != "position_aware":
            if kind == "distinct_transition" and wrong:
                factor, reason = 1., "missed_distinct"
            elif kind == "shared_transition" and previous > 0 and predicted == target:
                factor, reason = max(.25,.5*factor), "mastered_shared"
        distractor = ("eos" if predicted == eos else
                     "shared_token" if predicted in self.plan.shared_tokens else
                     "immediate_repeat" if prefix and predicted == prefix[-1] else None)
        requested = .5 if (self.mode == "transition_contrast" and kind == "distinct_transition"
                            and wrong and distractor is not None) else 0.
        row = {"mode":self.mode,"kind":kind,"key":key,"target":target,"position":position,
               "predicted_id":predicted,"native_gain":float(native),"wave55":dict(base),
               "gain_factor":factor,"applied_gain":float(native)*factor,"gain_reason":reason,
               "prior_shared_success":previous,"distractor":distractor if wrong else None,
               "requested_fraction":requested}
        self._pending = (row,base,tuple(prefix))
        return row

    def consume(self, control, receipt, update):
        if (self._pending is None or control is not self._pending[0]
                or tuple(receipt["prefix_ids"]) != self._pending[2]
                or receipt["target_token_id"] != control["target"]
                or receipt["target_position"] != control["position"]):
            raise ValueError("Misaddressed or already consumed transition credit")
        scored = receipt["loss_status"] == "scored"
        requested = control["requested_fraction"]
        actual = (update or {}).get("wave52_contrastive_credit")
        if scored and receipt["predicted_before_update"] != control["predicted_id"]:
            raise ValueError("Teacher prediction differs from consumed native score")
        if requested and scored:
            if (not isinstance(actual,dict) or actual.get("status") != "applied"
                    or actual.get("requested_fraction") != requested or actual.get("applied_fraction") != requested
                    or actual.get("foil_token_id") != control["predicted_id"]
                    or actual["foil_token_id"] == control["target"]
                    or any(type(actual.get(k)) not in (int,float) or not math.isfinite(actual[k])
                        for k in ("target_credit_before","target_credit_after","negative_mass_before",
                                  "negative_mass_after","foil_credit_before","foil_credit_after"))
                    or actual["target_credit_before"] != actual["target_credit_after"]
                    or abs(actual["negative_mass_before"]-actual["negative_mass_after"]) > 1e-5
                    or actual["foil_credit_after"] > actual["foil_credit_before"]):
                raise ValueError("Native contrast failed mass/foil verification")
        elif actual is not None:
            raise ValueError("Unrequested or eventless native contrast")
        self.base.consume(self._pending[1],receipt)
        if scored and control["kind"] == "shared_transition" and control["predicted_id"] == control["target"]:
            self.shared_success[(control["position"],control["target"])] += 1
        self._pending = None
        return {**control,"scored":scored,"native_contrast":actual}
