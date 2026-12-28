"""Wave59 teacher-only shared-token interference, with consumed evidence."""
from collections import Counter
from .closure_credit import ClosureCredit, MARGIN_FLOOR

MODES = ("closure_contrast", "shared_suppression", "shared_margin")


class SharedInterferenceCredit(ClosureCredit):
    """Do not increase Wave57 contrast or suppress weak closure/EOS credit."""
    def __init__(self, plan, mode):
        if mode not in MODES:
            raise ValueError("Invalid shared-token policy")
        super().__init__(plan, "closure_contrast")
        self.shared_mode = mode
        self.interference = Counter()

    def control(self, key, prefix, target, position, eos, native, predicted, margin):
        row = super().control(key, prefix, target, position, eos, native, predicted, margin)
        base = row["gain_factor"]
        shared_miss = (row["kind"] == "distinct_transition" and row["boundary"] == "interior"
                       and predicted != target and predicted in self.plan.shared_tokens)
        prior = self.interference[target]
        total = sum(self.interference.values())
        factor = base
        if (self.shared_mode != "closure_contrast" and row["kind"] == "shared_transition"
                and prior and row["prior_shared_success"] and predicted == target
                and margin is not None and margin >= MARGIN_FLOOR):
            factor = max(.25, base * (1.-.5*min(1.,prior/2.)))
        if (self.shared_mode == "shared_margin" and row["kind"] == "distinct_transition"
                and row["boundary"] == "interior" and total and predicted == target
                and margin is not None and 0 <= margin < MARGIN_FLOOR):
            factor = max(base,.85+.15*(MARGIN_FLOOR-margin)/MARGIN_FLOOR)
        row.update(wave59_mode=self.shared_mode, wave59_base_factor=base,
                   wave59_base_fraction=row["requested_fraction"], shared_miss=shared_miss,
                   prior_token_interference=prior, prior_total_interference=total,
                   shared_damped=factor<base, weak_distinct_restored=factor>base,
                   gain_factor=factor, applied_gain=float(native)*factor)
        return row

    def consume(self, control, receipt, update):
        row = super().consume(control, receipt, update)
        if row["scored"] and row["shared_miss"]:
            self.interference[row["predicted_id"]] += 1
        return row
