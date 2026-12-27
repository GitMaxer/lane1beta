"""R16: typed zone identities, corridor prerequisite admission and phase seam."""
from copy import deepcopy
from pathlib import Path
import subprocess
import types
import pytest
import torch

from test_wave39_native_handoff import native_fixture, warmup, probe
from test_trainer_handoff import make_plan
from tools.probes.nightlab_round13_chem_twin import configure
from ziwago.organism import trainer_handoff as handoff

BASE='0c79da9d3798c06abfe514c7b555b0cef2665e96'


def digest(c):return handoff.data_sha256(c.export_runtime_state())


def prior():
    p=Path(handoff.__file__).resolve(); src=subprocess.check_output(['git','-C',str(p.parents[2]),'show',BASE+':ziwago/organism/trainer_handoff.py'],text=True)
    mod=types.ModuleType('_nightlab_r16_prior');mod.__file__=str(p);exec(compile(src,'<prior handoff>','exec'),mod.__dict__)
    return mod


@pytest.mark.parametrize('bad',[False,0.,torch.tensor(0)])
def test_plan_rejects_noncanonical_zone_address(bad):
    p=make_plan();p['zone_corridors'][0]['zone']=bad
    with pytest.raises(handoff.HandoffError,match='zone'):handoff.validate_plan(p)


@pytest.mark.parametrize('bad',[False,0.,torch.tensor(0)])
def test_native_staged_trial_rejects_noncanonical_zone_receipt_and_restores(bad):
    c,p,e,b=native_fixture();anchor=digest(c); seen=[]
    def malformed(core,ids,n):
        rows=warmup(core,ids,n);seen.extend(row['tick'] for row in rows)
        rows[0]['zones'][0]['zone']=bad
        return rows
    with pytest.raises(handoff.HandoffError,match='zone observation'):
        handoff.run_staged_trial(c,e,b,p,probe=probe,advance_warmup=malformed,
            evaluation_dataset_sha256=p['dataset_sha256'],disposable=True)
    assert seen==[1] and digest(c)==anchor
    handoff.verify_original(c,e,b)


def rows():
    return [{'tick':1,'zones':[{'active':True,'rate':.05},{'active':True,'rate':.05}], 'feature_norms':{'decoder':1.}}]


@pytest.mark.parametrize('kind',['active-int','missing-feature','inactive-cached','missing-zone','spoof-address','minima-zero'])
def test_direct_corridor_helper_cannot_pass_malformed_observation(kind):
    p=make_plan();r=rows()
    if kind=='active-int':r[0]['zones'][0]['active']=1
    elif kind=='missing-feature':r[0]['feature_norms']={}
    elif kind=='inactive-cached':
        first=deepcopy(r[0]); first['zones'][0]['active']=False; r.insert(0,first)
    elif kind=='missing-zone':
        first=deepcopy(r[0]); first['zones'].pop(); r.insert(0,first)
    elif kind=='spoof-address':r[0]['zones'][0]['zone']=False
    else:
        p['min_active_ticks_per_zone']=0
        for z in r[0]['zones']:z.update(active=False,rate=0.)
    with pytest.raises(handoff.HandoffError):handoff._corridor_gate(r,p)


def test_no_new_phase_requirements_legacy_rows_and_exact_native_parity():
    c,p,e,b=native_fixture();old=prior();anchor=digest(c)
    # Same actual owner and source provenance, old and new evaluator code.
    # Only incomparable wall-clock measurements and independently checked
    # additive R16 provenance pins are removed; all prior gate and physical
    # receipts including zone fields remain exactly identical.
    rs=[]
    for mod in (old,handoff):
        x=mod.run_staged_trial(c,e,b,p,probe=probe,advance_warmup=warmup,
            evaluation_dataset_sha256=p['dataset_sha256'],disposable=True)
        assert digest(c)==anchor and x['status']=='PASS_STAGED_GATES' and x['x_ticks']==0
        rs.append({k:v for k,v in x.items() if not (k.startswith('measured_') or k=='total_trial_wall_seconds')})
    # The concurrently integrated staged-provenance patch adds these exact
    # fields. Verify every added pin before comparing the established schema.
    expected={"source_export_sha256":handoff.data_sha256(e),
              "candidate_artifact_sha256":handoff.data_sha256(b)}
    assert {k:rs[1].pop(k) for k in expected}==expected
    expected_stage={**expected,"candidate_payload_sha256":b["payload_sha256"]}
    assert {k:rs[1]["stage"].pop(k) for k in expected_stage}==expected_stage
    assert handoff.data_sha256(rs[0])==handoff.data_sha256(rs[1])
    assert handoff._corridor_gate(rows()+rows(),p)['pass'] # explicitly positional legacy exposure helper


def native_phase_row(c):
    out=c.life.tick(c,torch.ones(64),route_lock_ids=[0,1]);frame=out.zone_event_frames[0]
    return {'tick':frame.tick_id,'case_id':'fit-0','seconds':.01,
        'chemistry_phase':frame.chemistry.phase,
        'zones':[{'zone':z,'active':z in frame.active_zone_ids,'rate':float(frame.spikes_by_zone[z].float().mean())} for z in range(2)],
        'feature_norms':{'decoder':float(frame.mesh_activity.norm())}}


@pytest.mark.parametrize('fake',['nrem','invalid'])
def test_optional_phase_receipt_anchored_to_actual_native_end_phase(fake):
    c=configure(733,'boundary');p=make_plan();p['zone_corridors']=[{'zone':i,'samples':1,'min':0.,'max':1.} for i in range(2)]
    p['feature_norm_corridors']['decoder'].update(min=0.,max=100.)
    anchor=digest(c)
    with c.evaluation_context():
        start=c.chemistry.tick; r=native_phase_row(c)
        assert c.chemistry.phase==r['chemistry_phase']=='rem'
        admitted=handoff._validate_trace(c,p,start,[r],1)
        assert admitted[0]['chemistry_phase']=='rem'
        r['chemistry_phase']=fake
        with pytest.raises(handoff.HandoffError,match='phase'):handoff._validate_trace(c,p,start,[r],1)
    assert digest(c)==anchor


def test_phase_missing_remains_unknown_and_clock_mismatch_rejected():
    c=configure(733,'boundary');p=make_plan();anchor=digest(c)
    with c.evaluation_context():
        start=c.chemistry.tick
        r=native_phase_row(c);s=native_phase_row(c)
        del r['chemistry_phase'];s['chemistry_phase']=None
        admitted=handoff._validate_trace(c,p,start,[r,s],2)
        assert 'chemistry_phase' not in admitted[0] and admitted[1]['chemistry_phase'] is None
        s['tick']=r['tick']
        with pytest.raises(handoff.HandoffError,match='continuous physical tick'):
            handoff._validate_trace(c,p,start,[r,s],2)
    assert digest(c)==anchor


def test_native_trace_clock_budget_requires_canonical_int_even_when_bool_equal():
    c=configure(733,'boundary');p=make_plan();anchor=digest(c)
    with c.evaluation_context():
        start=c.chemistry.tick;r=native_phase_row(c)
        assert start==0 and c.chemistry.tick==1
        assert handoff._validate_trace(c,p,start,[r],1)
        with pytest.raises(handoff.HandoffError,match='clock'):
            handoff._validate_trace(c,p,False,[r],True)
    assert digest(c)==anchor
