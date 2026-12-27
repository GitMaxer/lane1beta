"""Actual tiny native single-module stage prior/candidate forensic comparison.

Prior source is the pinned Git object, loaded into an offline temporary
namespace. Both methods run against the same disposable owner and same
current source fingerprint; no checkout, live release or trainer change.
"""
from __future__ import annotations

import copy
import json
import subprocess
import types
from pathlib import Path
import torch

from ziwago.organism import trainer_handoff as handoff
from test_wave39_native_handoff import native_fixture,warmup,probe as protocol_probe
from test_nightlab_14_module_handoff import cortical
from test_trainer_handoff import make_plan

BASE='dc442fcebc97d23aa29ef7a722ead54165440213'


def prior_module():
    path=Path(handoff.__file__).resolve()
    root=path.parents[2]
    source=subprocess.check_output(['git','-C',str(root),'show',BASE+':ziwago/organism/trainer_handoff.py'],text=True)
    module=types.ModuleType('_nightlab_prior_handoff')
    module.__file__=str(path)
    exec(compile(source,'<pinned prior handoff>','exec'),module.__dict__)
    return module


def mk(mod,e,w,ids=None):
    return mod.make_candidate(e,w,learning_rule_id='bptt-v1',live_refinement_mode='chemistry_gain_only',
                              pretrain_seconds=10.,training_case_ids=ids or ['fit-0'])


def digest(c):return handoff.data_sha256(c.export_runtime_state())


def mark_case(mod,c,p,e,b):
    v=c.spiking_language_loop.w_projector._version
    raw=digest(c);calls=0
    def probe(core,case):
        nonlocal calls
        calls+=1
        return protocol_probe(core,case)
    try:
        r=mod.run_staged_trial(c,e,b,p,probe=probe,advance_warmup=warmup,
                    evaluation_dataset_sha256=p['dataset_sha256'],disposable=True)
        status=r['status'];error=None;x=r['x_ticks']
    except mod.HandoffError as exc:
        status='REJECTED_BEFORE_OR_DURING_STAGE';error=str(exc);x=None
    return dict(status=status,error=error,x_ticks=x,case_probe_calls=calls,
                projector_version_delta=c.spiking_language_loop.w_projector._version-v,
                restored=digest(c)==raw,original_sha=raw,restored_sha=digest(c))


def consistent_native_probe(c,case):
    out=c.life.tick(c,torch.ones(64)*3.)
    loop=c.spiking_language_loop
    scores=loop.predict(out,loop.token_ids).detach().clone()
    event=bool(loop.last_spike_nonzero)
    choice=int(loop.token_ids[int(scores.argmax())]) if event else None
    target=7 if case!='old-1' else 9
    return dict(eventful=event,score=float(choice==target),
                observed_output=dict(token=choice,raw_logits=scores.tolist(),
                                     physical_ticks=[f.tick_id for f in out.zone_event_frames]))


def normalized(result):
    # Wall-clock timings vary and are reported by original native API; they
    # are not numerical parity data. All endpoint scores/raw outputs, actual
    # tick receipts, gates and stage SHA remain in comparison.
    return {k:v for k,v in result.items() if not (k.startswith('measured_') or k=='total_trial_wall_seconds')}


def main():
    old=prior_module();c,p,e,b=native_fixture();original=digest(c);rows={}
    for kind in ('topology','binding_slice','fit','corridors'):
        a=copy.deepcopy(e);ids=['fit-0']
        if kind=='topology':a['organism']['topology']['columns']=999
        elif kind=='binding_slice':a['binding_slice']=[0,2]
        elif kind=='fit':a['fit_case_ids']=['heldout-0'];ids=['heldout-0']
        else:a['norm_corridors']['zone_rates'][0]['max']=.123
        rows[kind]={}
        for label,mod in [('prior',old),('candidate',handoff)]:
            v=mk(mod,a,b['weights'],ids)
            rows[kind][label]=mark_case(mod,c,p,a,v)
    results=[]
    for mod in (old,handoff):
        results.append(normalized(mod.run_staged_trial(c,e,b,p,probe=consistent_native_probe,
            advance_warmup=warmup,evaluation_dataset_sha256=p['dataset_sha256'],disposable=True)))
        assert digest(c)==original
    parity=dict(equal=handoff.data_sha256(results[0])==handoff.data_sha256(results[1]),
                old_sha=handoff.data_sha256(results[0]),candidate_sha=handoff.data_sha256(results[1]),
                native_result=results[1])
    storage={}
    for mode in ('independent','overlap','disjoint'):
        c2,col,_=cortical(mode);n=col.w_fb.w_slow.numel();storage[mode]={}
        for label,mod in [('prior',old),('candidate',handoff)]:
            original2=digest(c2);v0=col.w_fb.w_slow._version
            try:
                ex=mod.export_module(c2,'cortex/0',make_plan())
                w={k:v.clone() for k,v in ex['base_weights'].items()}
                if mode=='overlap':
                    ids=ex['constraints']['w_fb']['mutable'].flatten().nonzero().flatten()
                    idx=int(ids[ids>=n//2][0]);w['w_fb'].view(-1)[idx]=.01
                can=mk(mod,ex,w)
                with mod.stage_module(c2,ex,can,disposable=True):pass
                status='STAGED_ONLY';err=None
            except mod.HandoffError as exc:status='REJECTED';err=str(exc)
            storage[mode][label]=dict(status=status,error=err,
                shared_version_delta=col.w_fb.w_slow._version-v0,
                restored=digest(c2)==original2,original_sha=original2,restored_sha=digest(c2))
    print(json.dumps(dict(torch=torch.__version__,base=BASE,manifest=rows,
                          genuine_native_endpoint_parity=parity,storage=storage),indent=2,allow_nan=False))

if __name__=='__main__':main()
