"""Actual native staged-attribution identity witness, CPU synthetic owner.

Two independently valid same-anchor native bundles are admitted separately.
A caller-owned evaluator can accidentally replace one while the current stage
uses a detached packaged subset. Test rejection before subsequent arms.
No production checkpoint, useful language, or commit of staged weights.
"""
from __future__ import annotations
import argparse
import copy
import json
import random
import numpy as np
import torch

from tools.probes.nightlab_round13_teacher_alignment import owner
from tools.probes.nightlab_round05_native_response import controlled_inputs
from ziwago.organism.trainer_handoff import data_sha256, HandoffError
from ziwago.organism.native_slot_bundle import export_native_bundle,make_native_bundle,run_native_ablation
from ziwago.organism.trace_acceptance import run_trace_attribution,FORMAT


def fixture():
    core=owner(19)
    source=export_native_bundle(core)
    def make(index):
        payload=copy.deepcopy(source['weights'])
        w=payload['decoder_sll']['w_projector'];w[:,index].neg_()
        return make_native_bundle(source,payload,learning_rule_id='fixture-bptt',
                                  live_refinement_mode='chemistry_gain_only')
    a,b=make(1),make(2)
    assert a['bundle_sha256']!=b['bundle_sha256']
    return core,source,a,b


def _rng_sha():
    state=np.random.get_state()
    return data_sha256((random.getstate(),state[0],state[1].tolist(),
                        state[2],state[3],state[4],torch.get_rng_state()))


def read(core,case='held'):
    """Actual physical dwell under caller's existing read-only transaction."""
    loop=core.spiking_language_loop;tick0=int(core.chemistry.tick)
    x=controlled_inputs(2)[0 if case=='held' else 1]
    out=core.life.present(core,x,plastic_override=False,
        hippocampal_learning_override=False,route_lock_ids=[0,1])
    out.language_onset=True
    logits=loop.predict(out,loop.token_ids)
    event=bool(loop.last_spike_nonzero);target=1 if case=='held' else 2
    selected=int(logits.argmax()) if event else None
    frames=out.zone_event_frames
    assert len(frames)==3 and core.chemistry.tick-tick0==3
    return {'loss':float(-logits.log_softmax(0)[target]) if event else 0.,
            'positions':1,'score':float(event and selected==target),
            'eventful':event,'observed_output':str(selected) if event else '',
            'actual_ticks':core.chemistry.tick-tick0,
            'physical_sha':data_sha256([(f.tick_id,f.active_zone_ids,f.spikes_by_zone,
                f.mesh_final_source,f.zone_afferents,f.mesh_activity) for f in frames]),
            'feature_sha':data_sha256(loop.last_features),'logit_sha':data_sha256(logits),
            'projector_sha':data_sha256(loop.w_projector)}


def stage_trial(mode):
    core,source,a,b=fixture()
    anchor=data_sha256(core.export_runtime_state());rng=_rng_sha()
    a_sha=a['bundle_sha256'];b_sha=b['bundle_sha256']
    a_projector=data_sha256(a['packages']['decoder_sll']['payload']['w_projector'])
    b_projector=data_sha256(b['packages']['decoder_sll']['payload']['w_projector'])
    seen=[]
    def probe(c):
        with c.evaluation_context():r=read(c)
        seen.append(r)
        if mode=='swap' and len(seen)==2:
            a.clear();a.update(copy.deepcopy(b))
        elif mode=='last_payload' and len(seen)==4:
            # Mutate bytes without updating the header after the final full
            # arm. Existing ablation package is independent from source dict.
            a['packages']['decoder_sll']['payload']['w_projector'][:,3].neg_()
        return r
    try:
        result=run_native_ablation(core,source,a,probe,disposable=True)
        outcome={'accepted':True,'result':result}
    except HandoffError as e:
        outcome={'accepted':False,'error':str(e)}
    exact=data_sha256(core.export_runtime_state());assert exact==anchor
    assert _rng_sha()==rng
    assert export_native_bundle(core)['export_sha256']==source['export_sha256']
    return {'mode':mode,'raw_anchor':anchor,'raw_restored':exact,'rng_restored':True,
        'admitted_bundle_sha':a_sha,'alternate_bundle_sha':b_sha,'current_bundle_sha':a['bundle_sha256'],
        'admitted_projector_sha':a_projector,'alternate_projector_sha':b_projector,
        'seen':seen,'outcome':outcome}


def acceptance_plan(core):
    return {'format':FORMAT,'dataset_sha256':'d'*64,'fit_case_ids':['fit'],'warmup_case_ids':['fit'],
            'heldout_case_ids':['held'],'retention_case_ids':['old'],'settling_ticks':1,'stable_ticks':3,
            'min_heldout_score':.1,'min_heldout_gain':.1,'max_case_retention_drop':0.05,
            'min_fidelity_ratio':.25,
            'zone_corridors':[{'zone':i,'samples':1,'min':0.,'max':1.} for i in range(core.moe_cortex.n_columns)],
            'feature_norm_corridors':{'combined':{'samples':1,'min':0.,'max':1e6}}}


def acceptance_trial(mode):
    core,source,a,b=fixture();p=acceptance_plan(core)
    anchor=data_sha256(core.export_runtime_state());rng=_rng_sha()
    a_sha=a['bundle_sha256'];b_sha=b['bundle_sha256']
    low={'anchor':{'held':{'loss':4.,'positions':1}},'candidate':{'held':{'loss':3.,'positions':1}}}
    low_sha=data_sha256(low);seen=[]
    def probe(c,case):
        r=read(c,case);seen.append(r)
        # 3 endpoints x 2 cases per arm. Replace candidate after decoder-only
        # (second arm), while the staged bundle remains its independent copy.
        if len(seen)==12:
            if mode=='swap':a.clear();a.update(copy.deepcopy(b))
            elif mode=='low_mutation':low['candidate']['held']['loss']=2.
        return {k:r[k] for k in ('loss','positions','score','eventful','observed_output')}
    def warmup(c,ids,count):
        assert ids==('fit',)
        rows=[]
        for _ in range(count):
            z=int(c.chemistry.tick)%3;time0=float(c.chemistry.time_ms)
            out=c.life.tick(c,controlled_inputs(1)[0],route_lock_ids=[z,(z+1)%3],
                            hippocampal_learning_override=False)
            f=out.zone_event_frames[-1]
            rows.append({'case_id':'fit','tick':f.tick_id,'seconds':(float(c.chemistry.time_ms)-time0)/1000.,
                         'zones':[{'zone':i,'active':i in f.active_zone_ids,
                                   'rate':float(f.spikes_by_zone[i].float().mean())} for i in range(3)],
                         'feature_norms':{'combined':float(out.combined_spikes.norm())}})
        return rows
    try:
        result=run_trace_attribution(core,source,a,p,probe=probe,advance_warmup=warmup,
            expected_plan_sha256=data_sha256(p),evaluation_dataset_sha256=p['dataset_sha256'],
            low_fidelity=low,disposable=True)
        # Exclude only real warmup wall clock telemetry from deterministic parity.
        for arm in result['attribution']['arms'].values():
            arm['probe'].pop('warmup_wall_seconds_by_offset')
        outcome={'accepted':True,'result':result}
    except HandoffError as e:
        outcome={'accepted':False,'error':str(e)}
    restored=data_sha256(core.export_runtime_state());assert restored==anchor
    assert _rng_sha()==rng
    assert export_native_bundle(core)['export_sha256']==source['export_sha256']
    return {'mode':mode,'raw_anchor':anchor,'raw_restored':restored,'rng_restored':True,
        'admitted_bundle_sha':a_sha,'alternate_bundle_sha':b_sha,'current_bundle_sha':a['bundle_sha256'],
        'admitted_low_sha':low_sha,'current_low_sha':data_sha256(low),'seen':seen,'outcome':outcome}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scope',choices=('stage','acceptance'),default='stage')
    p.add_argument('--mode',choices=('normal','swap','last_payload','low_mutation'),default='normal')
    args=p.parse_args();torch.set_num_threads(1)
    print(json.dumps(stage_trial(args.mode) if args.scope=='stage' else acceptance_trial(args.mode),
                     sort_keys=True,allow_nan=False))
