"""Actual integrated supervised language credit/provenance, disposable CPU."""
from __future__ import annotations

from functools import wraps
import json
from pathlib import Path
import argparse
from unittest.mock import patch
import torch

from test_nightlab_10_language_credit import owner, present, digest
from train_ziwago_v14_pure_synaptic_dialogue import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import _PREDICTIONS


def training(telemetry):
    c,l=owner(telemetry=telemetry);anchor=digest(c);native=type(l).predict;rows=[]
    @wraps(native)
    def observed(loop,out,*args,**kwargs):
        logits=native(loop,out,*args,**kwargs);frames=out.zone_event_frames
        rows.append({'physical_ticks':[f.tick_id for f in frames],
                     'actual_winners':sum(int((f.mesh_final_source>=0).sum()) for f in frames),
                     'reported_winners':loop.last_mesh_winner_count,'eventful':loop.last_spike_nonzero,
                     'physical_sha':data_sha256([(f.tick_id,f.active_zone_ids,f.mesh_final_source,f.mesh_activity,f.zone_afferents,f.spikes_by_zone) for f in frames]),
                     'score_sha':data_sha256(logits),'feature_sha':data_sha256(loop.last_features)})
        return logits
    with patch.object(type(l),'predict',observed):
        r=c.train_wave_with_neuromodulator_reward([TokenizedDialogPair('real-cpu',[1,3],[1,2])],training_modules=['spiking'])
    state=c.export_runtime_state();assert l not in _PREDICTIONS
    model={k:data_sha256(getattr(l,k)) for k in ('w_projector','temporal_encoder','mesh_vector_encoder')}
    model['mesh_cortex_raw_state']=data_sha256(state['moe_cortex']);model['core_raw_state']=data_sha256(state['core'])
    return {'anchor_sha':anchor,'state_sha':data_sha256(state),'model':model,'tick':int(c.chemistry.tick),
            'rows':rows,'counter':{k:r[k] for k in ('spiking_token_updates','spiking_eventless_tokens','spiking_mesh_winner_tokens','spiking_mesh_winner_count','spiking_readout_update_norm_sum','spiking_readout_applied_delta_norm_sum')},
            'receipts':r['pair_training_statuses'][0]['token_credit_receipts']},state


def direct(telemetry):
    c,l=owner(telemetry=telemetry);out=present(c)
    scores=l.predict(out,l.token_ids);before=digest(c)
    result=l.learn(out,1,l.token_ids);assert l not in _PREDICTIONS
    return {'prelearn_sha':before,'postlearn_sha':digest(c),'result':result,
            'ticks':[f.tick_id for f in out.zone_event_frames],
            'physical_sha':data_sha256([(f.tick_id,f.active_zone_ids,f.mesh_final_source,f.mesh_activity,f.zone_afferents,f.spikes_by_zone) for f in out.zone_event_frames]),
            'scores_sha':data_sha256(scores),'actual_winners':sum(int((f.mesh_final_source>=0).sum()) for f in out.zone_event_frames)}


def eventless():
    c,l=owner(telemetry=False)
    for col in c.moe_cortex.columns:col.pyr.theta.copy_(col.pyr.theta_base+1e6)
    out=present(c,plastic=False);scores=l.predict(out,l.token_ids);before=digest(c)
    result=l.learn(out,1,l.token_ids)
    assert result['loss'] is None and not result['updated'] and l not in _PREDICTIONS
    return {'before_learn_sha':before,'after_learn_sha':digest(c),'result':result,'ticks':[f.tick_id for f in out.zone_event_frames],
            'winner_count':sum(int((f.mesh_final_source>=0).sum()) for f in out.zone_event_frames),'scores_sha':data_sha256(scores)}


def differences(a,b,path='$'):
    """List raw leaf paths only. No normalized or filtered equality claim."""
    if torch.is_tensor(a) and torch.is_tensor(b):
        if data_sha256(a)!=data_sha256(b):yield {'path':path,'base_sha':data_sha256(a),'candidate_sha':data_sha256(b),'shape':list(a.shape)}
    elif isinstance(a,dict) and isinstance(b,dict):
        if set(a)!=set(b):yield {'path':path,'base_keys':sorted(map(str,set(a)-set(b))),'candidate_keys':sorted(map(str,set(b)-set(a)))}
        for k in a.keys() & b.keys():yield from differences(a[k],b[k],f'{path}.{k}')
    elif isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)):
        if len(a)!=len(b):yield {'path':path,'base_length':len(a),'candidate_length':len(b)}
        for i,(l,r) in enumerate(zip(a,b)):yield from differences(l,r,f'{path}[{i}]')
    elif data_sha256(a)!=data_sha256(b):yield {'path':path,'base':repr(a),'candidate':repr(b)}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--save-state-prefix',type=Path);parser.add_argument('--compare-state-prefix',type=Path);parser.add_argument('--direct-only',action='store_true');args=parser.parse_args()
    torch.set_num_threads(1)
    if args.direct_only:
        print(json.dumps({str(flag):direct(flag) for flag in (True,False)},sort_keys=True,allow_nan=False));return
    out={'eventless':eventless(),'training':{}}
    for telemetry in (True,False):
        row,state=training(telemetry);out['training'][str(telemetry)]=row
        if args.save_state_prefix:torch.save(state,str(args.save_state_prefix)+f'.{telemetry}.pt')
        if args.compare_state_prefix:
            base=torch.load(str(args.compare_state_prefix)+f'.{telemetry}.pt',map_location='cpu',weights_only=True)
            row['raw_difference_paths']=sorted(differences(base,state),key=lambda d:d['path'])
    print(json.dumps(out,sort_keys=True,allow_nan=False))

if __name__=='__main__':main()
