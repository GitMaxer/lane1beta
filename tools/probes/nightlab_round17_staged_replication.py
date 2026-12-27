"""Independent actual owner, source pin, and artifact verifier overhead probe."""
import json
from pathlib import Path
import statistics
import time
from unittest.mock import patch
import torch

from test_v19_spiking_language import tiny_core
from test_trainer_handoff import make_plan
from test_wave39_native_handoff import native_fixture,probe,warmup
from tools.probes.nightlab_round16_staged_provenance import prior_module,ordinary_parity
from ziwago.organism import trainer_handoff as handoff

BASE='7e72626fd730b9c0cef1be363265b69b188d6f8e'


def dig(c):return handoff.data_sha256(c.export_runtime_state())


def owner_sha(c,slot):return handoff.data_sha256(handoff._module(c,slot)[1])


def actual_fixture(slot):
    if slot=='decoder_sll':return native_fixture()[:4]
    c=tiny_core();p=make_plan();p['settling_ticks']=p['stable_ticks']=1
    e=handoff.export_module(c,slot,p);w={k:v.clone() for k,v in e['base_weights'].items()}
    if slot.startswith('cortex/'):
        name='w_ff';i=int(e['constraints'][name]['mutable'].flatten().nonzero()[0]);w[name].flatten()[i]+=.01
    else:
        # Same normalized support, two positive entries exchange mass.
        q=w['zone_connection_weights'][0,0];q[0]+=.05;q[1]-=.05
    b=handoff.make_candidate(e,w,learning_rule_id='external-probe',live_refinement_mode='chemistry_gain_only',
        pretrain_seconds=10.,training_case_ids=['fit-0'])
    return c,p,e,b


def same_geometry_wrong_slot(mod):
    c,p,e,b=actual_fixture('cortex/0');anchor=dig(c)
    before={s:owner_sha(c,s) for s in ('cortex/0','cortex/1','mesh')};actual_installed=None
    try:
        with mod.stage_module(c,e,b,disposable=True):
            actual_installed=owner_sha(c,'cortex/0');assert actual_installed==b['payload_sha256']
            # Same geometry/keys: old rollback silently copies the wrong owner.
            e['slot_id']='cortex/1'
        status='STAGED_ONLY';err=None
    except Exception as exc:status='REJECTED';err=f'{type(exc).__name__}: {exc}'
    after={s:owner_sha(c,s) for s in before}
    return dict(status=status,error=err,original_sha=anchor,restored_sha=dig(c),raw_restored=anchor==dig(c),
                original_slots=before,after_slots=after,installed_sha=actual_installed)


def mesh_rollback_out_of_contract(mod,drift=False):
    c,p,e,b=actual_fixture('mesh');anchor=dig(c);before=owner_sha(c,'mesh');payload=b['payload_sha256']
    try:
        with mod.stage_module(c,e,b,disposable=True):
            assert owner_sha(c,'mesh')==payload!=before
            # The pinned Mesh payload must restore even if caller corrupts
            # metadata and a *different* physiology field outside the contract.
            if drift:c.chemistry.process_s=.31
            e['slot_id']='cortex/0';b['manifest']['bad']=object()
            raise RuntimeError('deliberate body error')
        status='STAGED_ONLY';err=None
    except Exception as exc:status='REJECTED';err=f'{type(exc).__name__}: {exc}'
    return dict(status=status,error=err,original_sha=anchor,restored_sha=dig(c),raw_restored=anchor==dig(c),
                original_mesh=before,after_mesh=owner_sha(c,'mesh'),installed_mesh=payload,retained_pressure=c.chemistry.process_s)


def source_pin():
    """Standalone-only: add/remove harmless file in isolated checkout package."""
    c,p,e,b=actual_fixture('decoder_sll');anchor=dig(c);source=e['organism']['runtime_source_sha256']
    path=Path(handoff.__file__).resolve().parents[1]/'_nightlab_r17_temporary_source_pin.py'
    assert not path.exists();before_versions=c.spiking_language_loop.w_projector._version
    try:
        path.write_text('# temporary independent source pin probe; never import\n')
        changed=handoff.runtime_source_sha256();assert changed!=source
        try:
            with handoff.stage_module(c,e,b,disposable=True):raise AssertionError('must reject before write')
            error=None
        except handoff.HandoffError as exc:error=str(exc)
        assert error and dig(c)==anchor and c.spiking_language_loop.w_projector._version==before_versions
    finally:path.unlink()
    assert handoff.runtime_source_sha256()==source
    with handoff.stage_module(c,e,b,disposable=True) as receipt:
        assert receipt['candidate_payload_sha256']==b['payload_sha256']
    assert dig(c)==anchor
    return dict(source_original=source,source_changed=changed,source_restored=handoff.runtime_source_sha256(),
                rejected_before_weight_assignment=True,error=error,original_sha=anchor,restored_sha=dig(c))


def timing_stats(rows):
    a=sorted(rows)
    return dict(n=len(a),median_ms=statistics.median(a)*1000,
                p10_ms=a[int(.1*(len(a)-1))]*1000,p90_ms=a[int(.9*(len(a)-1))]*1000)


def measure(call,n=20,warmup_count=3):
    for _ in range(warmup_count):call()
    rows=[]
    for _ in range(n):t=time.perf_counter();call();rows.append(time.perf_counter()-t)
    return timing_stats(rows)


def bytes_tree(value):
    seen=set()
    def walk(v):
        if isinstance(v,torch.Tensor):
            if id(v) in seen:return 0
            seen.add(id(v));return v.numel()*v.element_size()
        if isinstance(v,dict):return sum(walk(a) for a in v.values())
        if isinstance(v,(tuple,list)):return sum(walk(a) for a in v)
        return 0
    return walk(value)


def bench():
    result={}
    for slot in ('decoder_sll','cortex/0','mesh'):
        c,p,e,b=actual_fixture(slot);anchor=dig(c);pins=handoff._staged_artifact_pins(e,b)
        hash_time=measure(lambda:handoff._check_staged_artifact_pins(e,b,pins),n=40)
        verify_time=measure(lambda:handoff.verify_original(c,e,b),n=5,warmup_count=1)
        assert dig(c)==anchor
        result[slot]=dict(artifact_tensor_bytes=bytes_tree((e,b)),hash_only=hash_time,full_verify=verify_time,exact_state=True)
    # Distinct synthetic arrays with the decoder-like 516 x V geometry. Not
    # a native export/candidate or a G3 runtime benchmark, only hash bandwidth.
    for v in (8192,50257):
        x=torch.zeros(516,v,dtype=torch.float32);y=x.clone();y[0,0]=1
        e={'base_weights':{'w_projector':x},'constraints':{'token_ids':list(range(v))}};b={'weights':{'w_projector':y}};pins=handoff._staged_artifact_pins(e,b)
        result[f'synthetic_decoder_516x{v}']=dict(artifact_tensor_bytes=bytes_tree((e,b)),hash_only=measure(lambda:handoff._check_staged_artifact_pins(e,b,pins),n=12,warmup_count=2),scope='synthetic tensor trees, not valid candidate or GPU/G3')
    return result


def actual_trial_overhead():
    c,p,e,b=actual_fixture('decoder_sll');anchor=dig(c);spans=[];warm_times=[];physical=[];m=handoff._staged_artifact_pins
    def timed(*args):
        t=time.perf_counter();r=m(*args);spans.append((t,time.perf_counter()));return r
    def warm(c,ids,n):
        t=time.perf_counter();r=warmup(c,ids,n);warm_times.append((t,time.perf_counter()));physical.extend(v['tick'] for v in r);return r
    with patch.object(handoff,'_staged_artifact_pins',timed):
        rr=handoff.run_staged_trial(c,e,b,p,probe=probe,advance_warmup=warm,evaluation_dataset_sha256=p['dataset_sha256'],disposable=True)
    overlap=sum(max(0.,min(z,d)-max(a,b)) for a,z in spans for b,d in warm_times)
    assert overlap==0 and dig(c)==anchor
    return dict(actual_pins_calls=len(spans),pin_seconds=sum(z-a for a,z in spans),warm_callback_seconds=sum(z-a for a,z in warm_times),
                reported_warm_wall_seconds=rr['measured_total_warmup_wall_seconds'],pin_overlap_with_physical_warm_callbacks_seconds=overlap,
                actual_warmup_ticks=physical,raw_restored=True,total_trial_seconds=rr['total_trial_wall_seconds'])


def main():
    old=prior_module()
    return dict(base=BASE,torch=torch.__version__,same_geometry_wrong_slot=dict(prior=same_geometry_wrong_slot(old),candidate=same_geometry_wrong_slot(handoff)),
                mesh_exception=dict(artifact_only=mesh_rollback_out_of_contract(handoff),non_slot_drift=mesh_rollback_out_of_contract(handoff,True)),
                ordinary=ordinary_parity(old,handoff),source_pin=source_pin(),measured_verifier_overhead=bench(),actual_trial_overhead=actual_trial_overhead())


if __name__=='__main__':print(json.dumps(main(),sort_keys=True,allow_nan=False))
