"""Wave57: separate sequence-final surface and EOS credit, training only."""
from collections import Counter
import math
from .transition_credit import TransitionCredit, TransitionPlan

MODES = ("wave56", "closure_balance", "closure_contrast")
BOUNDARIES = ("interior", "surface_end", "eos")
MARGIN_FLOOR = .15


class ClosureCredit(TransitionCredit):
    """Preserve Wave56 locally; recover only weak terminal teacher credit.

    Margin is target minus the strongest OTHER native score, not a decoder
    override. Strong, eventless and nonterminal events keep Wave56 control.
    """
    def __init__(self, plan, mode):
        if mode not in MODES or not isinstance(plan,TransitionPlan):
            raise ValueError("Invalid closure controller")
        super().__init__(plan,"transition_contrast")
        self.closure_mode = mode
        self.boundary_margin = {}
        self.boundary_counts = Counter()

    def control(self,key,prefix,target,position,eos,native,predicted,margin):
        if (predicted is None) != (margin is None) or (margin is not None and
                (type(margin) not in (int,float) or not math.isfinite(margin)
                 or (predicted==target and margin<0) or (predicted!=target and margin>0))):
            raise ValueError("Invalid native target/competitor margin")
        row = super().control(key,prefix,target,position,eos,native,predicted)
        seq = self.plan.sequences[key]
        boundary = ("eos" if target==eos else "surface_end" if position==len(seq)-2
                    else "interior")
        pair = (boundary,target)
        prior = self.boundary_margin.get(pair)
        base_factor,base_fraction = row["gain_factor"],row["requested_fraction"]
        factor,requested = base_factor,base_fraction
        weak = margin is not None and margin < MARGIN_FLOOR
        risk = None if margin is None else max(0.,min(1.,(MARGIN_FLOOR-margin)/MARGIN_FLOOR))
        reason = "wave56"
        boundary_foil = None
        if self.closure_mode!="wave56" and boundary!="interior" and weak:
            # Prior consumed native evidence moderates a still-weak current
            # score. Never uses evaluation success or unscored presentation.
            if prior is not None:
                risk = max(risk,.5*max(0.,min(1.,(MARGIN_FLOOR-prior)/MARGIN_FLOOR)))
            floor = .55+.15*risk if boundary=="surface_end" else .45+.20*risk
            factor = max(base_factor,floor)
            if factor>base_factor:
                reason = "weak_surface_end" if boundary=="surface_end" else "weak_eos"
            if self.closure_mode=="closure_contrast" and predicted!=target:
                if boundary=="surface_end" and (predicted==eos or bool(prefix) and predicted==prefix[-1]):
                    boundary_foil = "premature_eos" if predicted==eos else "repeated_prefix"
                elif boundary=="eos" and prefix and predicted==prefix[-1]:
                    boundary_foil = "repeated_terminal_surface"
                if boundary_foil is not None:
                    requested = max(base_fraction,.25)
        row.update(closure_mode=self.closure_mode,boundary=boundary,competition_margin=margin,
                   prior_boundary_margin=prior,prior_boundary_scored=self.boundary_counts[pair],
                   closure_weak=weak,closure_risk=risk,closure_reason=reason,
                   boundary_foil=boundary_foil,wave56_gain_factor=base_factor,
                   wave56_requested_fraction=base_fraction,gain_factor=factor,
                   applied_gain=float(native)*factor,requested_fraction=requested)
        return row

    def consume(self,control,receipt,update):
        result = super().consume(control,receipt,update)
        if result["scored"]:
            margin = result["competition_margin"]
            if margin is None:
                raise ValueError("Scored closure event lacks physical competition")
            pair=(result["boundary"],result["target"])
            previous=self.boundary_margin.get(pair)
            self.boundary_margin[pair]=margin if previous is None else .75*previous+.25*margin
            self.boundary_counts[pair]+=1
        return result
