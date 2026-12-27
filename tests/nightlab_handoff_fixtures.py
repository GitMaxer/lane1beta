"""Current-revision native transaction regression fixtures; no archived artifacts."""
from __future__ import annotations
import torch
from test_v19_spiking_language import tiny_core
from test_trainer_handoff import make_plan
from test_wave39_native_handoff import native_fixture, probe as protocol_probe, warmup as protocol_warmup
from ziwago.organism import trainer_handoff as handoff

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
