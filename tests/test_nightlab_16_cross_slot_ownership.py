"""Cross-slot equal-byte aliases must be rejected before any staging write."""
import copy
import pytest
import torch

from test_trainer_handoff import make_plan
from tools.probes.nightlab_round05_native_response import fixture
from ziwago.organism.trainer_handoff import (
    HandoffError, data_sha256, export_module, make_candidate, stage_module, verify_original,
)

def setup(mode):
    c = fixture(19, capacitance=.1, ff_strength=2., dwell=3)
    a, b = [z.w_ff for z in c.moe_cortex.columns[:2]]
    a.w_slow.zero_()
    b.w_slow.zero_()
    n = a.w_slow.numel()
    backing = torch.zeros(n * 2)
    if mode != "independent":
        a.w_slow = backing[:n].reshape_as(a.w_slow)
        b.w_slow = backing[(0 if mode == "overlap" else n):][:n].reshape_as(b.w_slow)
    plan = make_plan()
    plan['zone_corridors'] = [dict(zone=z,min=0.,max=1.,samples=2) for z in range(3)]
    return c, a, b, plan

def proposal(e, plan):
    p = copy.deepcopy(e['base_weights'])
    con = e['constraints']['w_ff']
    idx = int(con['mutable'].flatten().nonzero().flatten()[0])
    p['w_ff'].view(-1)[idx] = con['high']
    assert float(p['w_ff'].flatten()[idx]) != 0
    return make_candidate(e,p,learning_rule_id='fixture',live_refinement_mode='chemistry_gain_only',
                          pretrain_seconds=1.,training_case_ids=plan['fit_case_ids'])

def test_cross_slot_overlapping_views_reject_export():
    c,a,b,p=setup("overlap")
    try:
        initial=data_sha256(c.export_runtime_state()); version=a.w_slow._version
        assert a.w_slow is not b.w_slow
        with pytest.raises(HandoffError,match='Overlapping'): export_module(c,'cortex/0',p)
        assert a.w_slow._version==version and data_sha256(c.export_runtime_state())==initial
    finally: c.close()

def test_equal_byte_receiver_cross_slot_overlap_rejects_before_writes():
    c,a,b,p=setup("independent")
    try:
        e=export_module(c,'cortex/0',p); candidate=proposal(e,p)
        initial=data_sha256(c.export_runtime_state())
        b.w_slow=a.w_slow.view_as(a.w_slow)
        assert data_sha256(c.export_runtime_state())==initial
        version=a.w_slow._version
        with pytest.raises(HandoffError,match='Overlapping'): verify_original(c,e,candidate)
        with pytest.raises(HandoffError,match='Overlapping'):
            with stage_module(c,e,candidate,disposable=True): pytest.fail('must not enter')
        assert a.w_slow._version==version and data_sha256(c.export_runtime_state())==initial
    finally: c.close()

@pytest.mark.parametrize('mode',['independent','disjoint'])
def test_ordinary_disjoint_cross_slot_nonzero_write_and_restore(mode):
    c,a,b,p=setup(mode)
    try:
        e=export_module(c,'cortex/0',p); candidate=proposal(e,p)
        initial=data_sha256(c.export_runtime_state()); other=data_sha256(b.w_slow)
        with stage_module(c,e,candidate,disposable=True) as staged:
            assert staged['non_slot_state_sha256']==e['organism']['non_slot_state_sha256']
            assert data_sha256(a.w_slow)==data_sha256(candidate['weights']['w_ff'])
            assert data_sha256(b.w_slow)==other
        assert data_sha256(c.export_runtime_state())==initial
    finally: c.close()
