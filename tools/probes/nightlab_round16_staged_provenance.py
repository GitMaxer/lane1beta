"""Actual native staged handoff artifact drift controls, offline disposable only."""
from __future__ import annotations

import copy
import json
import subprocess
import types
from pathlib import Path
import torch

from ziwago.organism import trainer_handoff as handoff
from test_wave39_native_handoff import native_fixture,probe as protocol_probe,warmup as protocol_warmup

BASE='0c79da9d3798c06abfe514c7b555b0cef2665e96'


def prior_module():
    path=Path(handoff.__file__).resolve()
    src=subprocess.check_output(['git','-C',str(path.parents[2]),'show',
                                 BASE+':ziwago/organism/trainer_handoff.py'],text=True)
    obj=types.ModuleType('_nightlab_prior_staged_provenance');obj.__file__=str(path)
    exec(compile(src,'<pinned prior staged provenance>','exec'),obj.__dict__)
    return obj


def digest(c):return handoff.data_sha256(c.export_runtime_state())


def mutate(mod,export,candidate,kind):
    if kind=='payload':
        # Valid, same-anchor, distinct normalized projector; regenerate both
        # duplicated hashes exactly as a well-formed replacement artifact would.
        candidate['weights']['w_projector'].neg_()
        candidate['payload_sha256']=mod.data_sha256(candidate['weights'])
        candidate['manifest']['payload_sha256']=candidate['payload_sha256']
    elif kind=='cost_rule':
        candidate['reported_pretrain_seconds']=1e10
        candidate['learning_rule_id']='distillation-v2'
        candidate['manifest']['learning_rule_id']='distillation-v2'
    elif kind=='plan':
        export['acceptance_plan_sha256']='f'*64
        candidate['source_export_sha256']=mod.data_sha256(export)
        candidate['acceptance_plan_sha256']=export['acceptance_plan_sha256']
    else:raise ValueError('unknown mutation')


def adversarial(mod,phase,kind):
    c,p,e,b=native_fixture(max_norm=1.04 if kind=='cost_rule' else 100.)
    if kind=='cost_rule':
        # The existing actual fixture needs a settling tick at norm <=1.04.
        # A stringent cost gate must reject the original reported duration;
        # replacing it after warmup used to make the same trial pass.
        p['max_warmup_to_pretrain_ratio']=1e-8
        e=mod.export_module(c,'decoder_sll',p)
        b=mod.make_candidate(e,b['weights'],learning_rule_id='bptt-v1',
                             live_refinement_mode='chemistry_gain_only',
                             pretrain_seconds=10.,training_case_ids=['fit-0'])
    original=digest(c)
    initial_payload=b['payload_sha256'];initial_export=mod.data_sha256(e);initial_candidate=mod.data_sha256(b)
    version0=c.spiking_language_loop.w_projector._version
    rows=[];warmup_calls=0;mutations=0
    def apply():
        nonlocal mutations
        mutate(mod,e,b,kind);mutations+=1
    def probe(core,case):
        row=protocol_probe(core,case)
        rows.append(dict(case=case,actual_owner_payload=mod.data_sha256({'w_projector':core.spiking_language_loop.w_projector}),
                         candidate_declared_payload=b['payload_sha256'],physical_tick=core.chemistry.tick))
        n=len(rows)
        if (phase=='baseline' and n==1) or (phase=='endpoint' and n==4) or (phase=='final_endpoint' and n==10):apply()
        return row
    def warmup(core,ids,n):
        nonlocal warmup_calls
        warmup_calls+=1;rows_out=protocol_warmup(core,ids,n)
        if phase=='warmup' and warmup_calls==1:apply()
        return rows_out
    try:
        result=mod.run_staged_trial(c,e,b,p,probe=probe,advance_warmup=warmup,
                                  evaluation_dataset_sha256=p['dataset_sha256'],disposable=True)
        status=result['status'];error=None
        report={k:result[k] for k in ('candidate_payload_sha256','acceptance_plan_sha256','reported_pretrain_seconds','stage','x_ticks','cost_gate_pass','measured_warmup_wall_cost_ratio_to_reported_pretrain')}
    except Exception as exc:
        status='REJECTED';error=f'{type(exc).__name__}: {exc}';report=None
    return dict(phase=phase,kind=kind,status=status,error=error,initial_payload=initial_payload,
                initial_export=initial_export,initial_candidate=initial_candidate,
                final_artifact_payload=b['payload_sha256'],final_artifact_plan=e['acceptance_plan_sha256'],
                final_export=mod.data_sha256(e),final_candidate=mod.data_sha256(b),
                mutations=mutations,actual_native_probe_rows=rows,warmup_calls=warmup_calls,
                report=report,raw_restored=digest(c)==original,original_sha=original,restored_sha=digest(c),
                actual_version_delta=c.spiking_language_loop.w_projector._version-version0)


def direct_slot_drift(mod):
    c,p,e,b=native_fixture();original=digest(c)
    try:
        with mod.stage_module(c,e,b,disposable=True):
            e['slot_id']='mesh'
        status='STAGED_ONLY';error=None
    except Exception as exc:
        status='REJECTED';error=f'{type(exc).__name__}: {exc}'
    return dict(status=status,error=error,raw_restored=digest(c)==original,original_sha=original,restored_sha=digest(c),
                owner_payload=mod.data_sha256({'w_projector':c.spiking_language_loop.w_projector}),
                original_payload=mod.data_sha256(e['base_weights']))


def ordinary_parity(old,new):
    c,p,e,b=native_fixture();original=digest(c)
    def probe(c,case):
        out=c.life.tick(c,torch.ones(64)*3.)
        loop=c.spiking_language_loop;scores=loop.predict(out,loop.token_ids).detach().clone()
        event=bool(loop.last_spike_nonzero);choice=int(loop.token_ids[int(scores.argmax())]) if event else None
        target=7 if case!='old-1' else 9
        return dict(eventful=event,score=float(choice==target),observed_output=dict(
            token=choice,raw_logits=scores.tolist(),physical_ticks=[f.tick_id for f in out.zone_event_frames]))
    results=[]
    for mod in (old,new):
        r=mod.run_staged_trial(c,e,b,p,probe=probe,advance_warmup=protocol_warmup,
            evaluation_dataset_sha256=p['dataset_sha256'],disposable=True)
        # Exclude only measured wall time from the exact raw result comparison.
        results.append({k:v for k,v in r.items() if not (k.startswith('measured_') or k=='total_trial_wall_seconds')})
        assert digest(c)==original
    normalized=copy.deepcopy(results[1])
    provenance={key:normalized.pop(key) for key in ('source_export_sha256','candidate_artifact_sha256')}
    stage_provenance={key:normalized['stage'].pop(key) for key in
                      ('candidate_payload_sha256','source_export_sha256','candidate_artifact_sha256')}
    assert provenance['source_export_sha256']==new.data_sha256(e)
    assert provenance['candidate_artifact_sha256']==new.data_sha256(b)
    assert stage_provenance=={**provenance,'candidate_payload_sha256':b['payload_sha256']}
    return dict(prior_sha=new.data_sha256(results[0]),candidate_sha=new.data_sha256(normalized),
                exact=new.data_sha256(results[0])==new.data_sha256(normalized),
                additive_provenance=provenance,actual_installed_provenance=stage_provenance,
                native_report=results[1],original_sha=original,restored_sha=digest(c))


def main():
    old=prior_module();cases=(('baseline','payload'),('endpoint','payload'),('final_endpoint','payload'),
                             ('warmup','payload'),('warmup','cost_rule'),('endpoint','plan'))
    result=dict(base=BASE,torch=torch.__version__,adversarial=[
        dict(prior=adversarial(old,*case),candidate=adversarial(handoff,*case)) for case in cases],
        cost_without_drift=dict(prior=adversarial(old,'never','cost_rule'),candidate=adversarial(handoff,'never','cost_rule')),
        direct_slot_drift=dict(prior=direct_slot_drift(old),candidate=direct_slot_drift(handoff)),
        ordinary=ordinary_parity(old,handoff))
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':main()
