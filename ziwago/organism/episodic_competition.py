"""Wave58: teacher-only competing interior credit, behind native SLL."""
from .closure_credit import ClosureCredit, MARGIN_FLOOR

MODES = ("closure_balance", "closure_contrast", "episodic_competition")


class EpisodicCompetitionCredit(ClosureCredit):
    """Use the focused balance control and only an actual competing winner.

    Other events' pinned train tokens at the exact position define alternative
    interior claims. No target is sent into free recall or forward scores.
    """
    def __init__(self, plan, mode):
        if mode not in MODES:
            raise ValueError("Invalid episodic competition mode")
        super().__init__(plan,"closure_balance" if mode=="episodic_competition" else mode)
        self.episodic_mode=mode

    def control(self,key,prefix,target,position,eos,native,predicted,margin):
        row=super().control(key,prefix,target,position,eos,native,predicted,margin)
        alternatives=tuple(sorted({seq[position] for event,seq in self.plan.sequences.items()
            if event!=key and 0<position<len(seq)-2 and seq[position]!=target}))
        eligible=(row["boundary"]=="interior" and row["kind"]=="distinct_transition"
                  and margin is not None and margin<MARGIN_FLOOR and predicted in alternatives)
        base=row["requested_fraction"]
        # Do not change the already full gain on a missed distinct target;
        # redistribute a bounded part of the existing CE negative mass.
        if self.episodic_mode=="episodic_competition" and eligible:
            row["requested_fraction"]=max(base,.25)
        row.update(episodic_mode=self.episodic_mode, competing_train_ids=list(alternatives),
                   competing_winner=predicted if eligible else None,
                   wave57_requested_fraction=base, competition_extra=row["requested_fraction"]>base)
        return row
