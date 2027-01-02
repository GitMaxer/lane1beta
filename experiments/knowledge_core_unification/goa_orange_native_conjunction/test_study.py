"""Study contract checks; native evidence is in the recorded receipts."""
from .study import matched_qualified,THRESHOLD,GAP


def test_match_requires_physical_dose_and_fixed_inputs():
    row=dict(dose_parity=dict(complete=True),same_input=True,same_ca3=True,same_ca3_history=True,same_ticks=True,same_presented_inputs=True)
    assert matched_qualified(row)
    for key in ('same_input','same_ca3','same_ca3_history','same_ticks','same_presented_inputs'):
        assert not matched_qualified({**row,key:False})
    assert not matched_qualified({**row,'dose_parity':{'complete':False}})


def test_frozen_threshold_margin():
    assert THRESHOLD==.2 and GAP==.05
