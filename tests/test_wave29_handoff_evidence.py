"""Exact hashing and stricter predeclared staged evidence (CPU protocol tests)."""
import hashlib
import pytest
import torch
from ziwago.organism import trainer_handoff as handoff
from ziwago.organism.trace_acceptance import _endpoint_gate
from test_trainer_handoff import make_plan

@pytest.mark.parametrize('kind',['transpose','strided3d','signed_zero','int16','bfloat16','complex64','expanded'])
def test_packed_logical_tensor_bytes_match_reference(monkeypatch, kind):
    # Small chunk triggers the same production recursion on tiny, strided views.
    monkeypatch.setattr(handoff, '_CHUNK', 64)
    base=torch.arange(120,dtype=torch.float32).reshape(10,12)
    if kind=='transpose': value=base.T
    elif kind=='strided3d': value=base.reshape(2,5,12).permute(2,0,1)
    elif kind=='signed_zero':
        base[0,0]=-0.;base[0,1]=float('nan');value=base.T
    elif kind=='int16':value=base.to(torch.int16).T
    elif kind=='bfloat16':value=base.to(torch.bfloat16).T
    elif kind=='complex64':value=torch.complex(base,-base).T
    else:value=base[0:1].expand(20,-1)
    actual=b''.join(bytes(chunk) for chunk in handoff._tensor_chunks(value))
    expected=value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    assert actual==expected
    assert handoff.data_sha256(value)==handoff.data_sha256(value.contiguous())

def _rows():
    # Each zone was seen at least once but insufficient exposure for new strict plan.
    return [{'tick':i,'zones':[{'active':z==i-1,'rate':.05 if z==i-1 else 0.} for z in range(2)],'feature_norms':{'decoder':1.}} for i in [1,2]]

def test_exposure_is_not_trainer_calibration_count():
    p=make_plan(); rows=_rows(); assert handoff._corridor_gate(rows,p)['pass']
    p['min_active_ticks_per_zone']=[2,2];handoff.validate_plan(p)
    r=handoff._corridor_gate(rows,p)
    assert not r['pass'] and r['missing_zones']==[] and r['insufficient_exposure_zones']==[0,1]
    assert handoff._corridor_gate(rows+rows,p)['pass']

@pytest.mark.parametrize('value',[True,0,3,[1],[1,False],[1,3],.5])
def test_invalid_exposure_plan(value):
    p=make_plan();p['min_active_ticks_per_zone']=value
    with pytest.raises(handoff.HandoffError,match='exposure'):handoff.validate_plan(p)

def test_zero_to_zero_is_not_positive_retention_evidence():
    p=make_plan(); old={'score':0.,'eventful':True,'positions':1};held={'score':0.,'eventful':True,'positions':1}
    base={'old-0':old,'old-1':old,'heldout-0':held};cand={**base,'heldout-0':{**held,'score':1.}}
    assert handoff._probe_gates(base,cand,p)['pass']
    assert handoff._probe_gates(base,cand,p)['baseline_unproven_retention']==['old-0','old-1']
    p['min_baseline_retention_score']=.5;p['min_heldout_gain']=.1;handoff.validate_plan(p)
    assert not handoff._probe_gates(base,cand,p)['pass']
    assert not _endpoint_gate(base,cand,p)['pass']
    good={**base,'old-0':{**old,'score':1.},'old-1':{**old,'score':1.}}
    good_c={**good,'heldout-0':{**held,'score':1.}}
    assert handoff._probe_gates(good,good_c,p)['pass']
    assert _endpoint_gate(good,good_c,p)['pass']

@pytest.mark.parametrize('value',[0,True,float('nan'),1.1,-.1])
def test_invalid_baseline_floor(value):
    p=make_plan();p['min_baseline_retention_score']=value
    with pytest.raises(handoff.HandoffError,match='floor'):handoff.validate_plan(p)


def test_unchanged_native_slots_do_not_increment_owner_versions_during_install():
    from test_full_flat_trainer import Shell
    from ziwago.organism.native_slot_bundle import export_native_bundle, make_native_bundle, stage_native_bundle, _inventory
    import copy
    core=Shell()
    source=export_native_bundle(core)
    proposals=copy.deepcopy(source['weights'])
    # Only the decoder is altered; normalised column support remains legal.
    proposals['decoder_sll']['w_projector'].zero_()
    proposals['decoder_sll']['w_projector'][0,:]=1.
    bundle=make_native_bundle(source, proposals, learning_rule_id='fixture',live_refinement_mode='chemistry_gain_only')
    owners,_,_,_,_=_inventory(core)
    versions={s:{n:w._version for n,w in weights.items()} for s,weights in owners.items()}
    with stage_native_bundle(core,source,bundle,disposable=True) as receipt:
        assert receipt['status']=='STAGED_ONLY'
        for s,weights in owners.items():
            for n,w in weights.items():
                assert handoff.data_sha256(w)==handoff.data_sha256(proposals[s][n])
                if s=='decoder_sll': assert w._version>versions[s][n]
                else: assert w._version==versions[s][n]
    assert export_native_bundle(core)['export_sha256']==source['export_sha256']
