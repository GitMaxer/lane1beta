"""Native SLL score receipt owns the actual historical local-credit sources."""
import pytest
import torch

from ziwago.cortex.spiking_language import SpikingLanguageLoop, _PREDICTIONS
from ziwago.organism.trainer_handoff import data_sha256
from test_wave35_historical_dendritic_credit import owner, step, sha, receipt


def fixture(compact=False):
    m=owner()
    for c in m.columns:
        c.branch_credit_bool_enabled=compact
        c.pyr.cfg.c_m=.1
        c.w_ff.w_slow.fill_(2.)
        c.w_ff.mask.fill_(True)
        c.w_ff.enable_block_sparse=False
        c.dendrite.plateau.fill_(4.)
    a=step(m,1,torch.ones(8)*3.)
    for c in m.columns:c.dendrite.plateau.zero_()
    b=step(m,2,torch.ones(8)*3.)
    b.zone_event_frames=tuple(a.zone_event_frames)+tuple(b.zone_event_frames)
    assert any((f.mesh_final_source>=0).any() for f in b.zone_event_frames)
    loop=SpikingLanguageLoop(m,seed=20)
    loop.ensure_tokens([101,102])
    loop.predict(b,loop.token_ids)
    return m,b,loop


@pytest.mark.parametrize("change", ["zone_weights","active_ids","ring_act","ring_on","chem_da","chem_nmda","router_input","replace_slot","overwrite"])
def test_scored_native_credit_rejects_changed_sources_before_owner_mutation(change):
    m,b,loop=fixture(compact=True)
    f=b.zone_event_frames[0]
    if change=="zone_weights":
        f.zone_weights[0]=0.
    elif change=="active_ids":
        object.__setattr__(f,"active_zone_ids",(1,))
    elif change=="ring_act":
        receipt(m.columns[0],1)[8][2].zero_()
    elif change=="ring_on":
        receipt(m.columns[0],1)[8][3].logical_not_()
    elif change=="chem_da":
        f.chemistry.global_state["da_phasic"]=1.5
    elif change=="chem_nmda":
        f.chemistry.global_state["nmda_gain"]=1.4
    elif change=="router_input":
        f.router_input.mul_(2)
    elif change=="replace_slot":
        # Equal numerical values but a different, unowned receipt object.
        col=m.columns[0]
        i=col._trace_ring_tick_id.index(1)
        old=col._trace_ring[i]
        col._trace_ring[i]=tuple(list(old))
    else:
        for t in (3,4,5):step(m,t)
    before=sha(m);weights=data_sha256(loop.w_projector)
    with pytest.raises(ValueError,match="Changed weights, event"):
        loop.learn(b,102,loop.token_ids)
    assert sha(m)==before and data_sha256(loop.w_projector)==weights
    assert not getattr(b,"_credit_used",False)
    assert loop in _PREDICTIONS


@pytest.mark.parametrize("compact",[False,True])
def test_unmodified_native_scored_multiframe_still_learns_once(compact):
    m,b,loop=fixture(compact)
    out=loop.learn(b,102,loop.token_ids)
    assert out["updated"]
    assert loop not in _PREDICTIONS
    with pytest.raises(ValueError,match="consumed"):
        loop.learn(b,102,loop.token_ids)


def test_scored_legacy_no_frame_credit_pins_native_latest_receipt():
    m,b,loop=fixture()
    # Explicit nonclocked compatibility input consumes the latest owner trace.
    b.zone_event_frames=()
    loop.predict(b,loop.token_ids)
    receipt(m.columns[0],2)[8][2].zero_()
    before=sha(m)
    with pytest.raises(ValueError,match="Changed weights, event"):
        loop.learn(b,102,loop.token_ids)
    assert sha(m)==before and loop in _PREDICTIONS
