Actual adversarial reproductions before patch:
- verify_positive_witness(...replace(outcome, execution_permitted=True)) returned True.
- clique state cap0 yielded bounded_observed_pairwise, empty group and zero states. No maximality claimed but the label wrongly sounded like an observed group.
- RuntimeError from external sensor escaped dispatch instead of a bounded terminal status.
- Malformed ProposedPair observations=() caused verify_group_receipt to raise ValueError instead of returning false.
Prior D01 and D02 receipts unchanged; previous source checksums archived in *_PRE_D03_SHA256SUMS.
