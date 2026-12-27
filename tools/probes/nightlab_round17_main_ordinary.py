"""Cross-revision normal native CPU trajectories; no checkpoint or trainer."""
import argparse
import dataclasses
import json
import random

import numpy as np
import torch

from test_v19_spiking_language import tiny_core,SparselyGatedCorticalMoE,OrganismPhysiology,SONReflectiveColumn
from ziwago.organism.integrated import IntegrationConfig
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.organism.trainer_handoff import data_sha256


def native(seed,chemistry):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    c=tiny_core()
    c.moe_cortex=SparselyGatedCorticalMoE(3,128,64,seed=seed,collect_telemetry=True)
    for i,col in enumerate(c.moe_cortex.columns):
        col.pyr.cfg.stochastic=False;col.pyr.cfg.c_m=.1
        col.w_ff.w_slow.zero_();col.w_ff.w_fast.zero_()
        col.w_ff.mask.fill_(True);col.w_ff.enable_block_sparse=False
        col.w_ff.w_slow[i*32:(i+2)*32].fill_(2.)
    c.chemistry=OrganismPhysiology(3)
    c.son_column=SONReflectiveColumn(n_son_neurons=32,n_observed_columns=3,d_vec=64,seed=seed)
    c.spiking_language_loop=CoincidenceLanguageLoop(c.moe_cortex,seed=seed+1)
    c.spiking_language_loop.ensure_tokens(list(range(32)))
    c.spiking_language_loop.learning_enabled=False
    c.enable_integrated_organism(IntegrationConfig(ticks_per_token=2,language_full_window=True))
    c._neuromod_reference=c._raw_neuromod_gains()
    c.chemistry_actuation_enabled=chemistry
    c.learning_enabled=False;c.life.training_active=False
    return c

def convert(v):
    if dataclasses.is_dataclass(v): return {f.name:convert(getattr(v,f.name)) for f in dataclasses.fields(v)}
    if isinstance(v,dict): return {k:convert(x) for k,x in v.items()}
    if isinstance(v,list): return [convert(x) for x in v]
    if isinstance(v,tuple): return tuple(convert(x) for x in v)
    return v

def state_receipt(c):
    value=c.export_runtime_state()
    return {'full':data_sha256(value),'components':{k:data_sha256(v) for k,v in value.items()},
            'sll_components':{k:data_sha256(v) for k,v in value['spiking_language_loop'].items()}}

def measure(c,x,route,position):
    kw=dict(plastic_override=False,hippocampal_learning_override=False)
    if route: kw['route_lock_ids']=[0,1]
    out=c.life.present(c,x,**kw);out.language_onset=position==0
    loop=c.spiking_language_loop
    scores=loop.predict(out,loop.token_ids).detach().clone()
    frames=[]
    for f in out.zone_event_frames:
        # Distinguish frame field hashes, not a floating-point tolerance.
        v=convert(f)
        frames.append({'tick':f.tick_id,'active':list(f.active_zone_ids),
                       'spikes':int(f.spikes_by_zone.count_nonzero()),
                       'actual_final_zonal_count':int((f.mesh_final_source>=0).count_nonzero()) if f.mesh_final_source is not None else None,
                       'field_sha':{k:data_sha256(t) for k,t in v.items()}})
    return {'frames':frames,'combined_sha':data_sha256(out.combined_spikes),
            'scores_sha':data_sha256(scores),'raw_scores':scores.tolist(),
            'feature_sha':data_sha256(loop.last_features),'eventful':bool(loop.last_spike_nonzero),
            'observed_mesh_winner_count':int(loop.last_mesh_winner_count),'collect_telemetry':bool(loop.collect_telemetry),
            'state':state_receipt(c)}

def experiment(seed,chemistry,route):
    c=native(seed,chemistry)
    try:
        initial=state_receipt(c); main=[]; replays=[]
        for i in range(3):
            x=torch.linspace(.05,.15,64).roll(5*i)
            main.append(measure(c,x,route,i))
            before=state_receipt(c)
            branches=[]
            for _ in range(2):
                with c.evaluation_context():
                    branches.append(measure(c,torch.ones(64)*.1,route,i+1))
                assert state_receipt(c)==before
            # same-owner evidence, not cross-process state hash inference
            assert branches[0]==branches[1]
            replays.append({'rollback_sha':before['full'],'repeat_exact':True,'branch':branches[0]})
        return {'seed':seed,'chemistry':chemistry,'locked':route,'initial':initial,
                'ordinary':main,'branches':replays,'final':state_receipt(c),
                'physical_ticks_after_rollback':c.chemistry.tick}
    finally: c.close()

def compare_receipts(a,b):
    """Check all paired fields except one independently verified corrected
    count and the three derived state/rollback hashes. No runtime omission.
    """
    from collections import Counter
    def changes(x,y,p=()):
        if type(x)!=type(y):yield p
        elif isinstance(x,dict):
            for k in x.keys()|y.keys():
                if k not in x or k not in y:yield (*p,k)
                else:yield from changes(x[k],y[k],(*p,k))
        elif isinstance(x,list):
            if len(x)!=len(y):yield p
            else:
                for i,(l,r) in enumerate(zip(x,y)):yield from changes(l,r,(*p,i))
        elif x!=y:yield p
    differences=Counter(tuple('*' if type(k)==int else k for k in p) for p in changes(a,b))
    allowed=set()
    for k in [('ordinary','*'),('branches','*','branch'),('final',)]:
        base=('experiments','*')+k
        if k==('final',):
            allowed.update([base+('full',),base+('components','spiking_language_loop'),base+('sll_components','last_mesh_winner_count')])
        else:
            allowed.update([base+('observed_mesh_winner_count',),base+('state','full'),base+('state','components','spiking_language_loop'),base+('state','sll_components','last_mesh_winner_count')])
    allowed.add(('experiments','*','branches','*','rollback_sha'))
    assert set(differences)==allowed
    assert len(a['experiments'])==len(b['experiments'])==8
    totals=Counter()
    for x,y in zip(a['experiments'],b['experiments']):
        assert (x['seed'],x['chemistry'],x['locked'])==(y['seed'],y['chemistry'],y['locked'])
        assert x['initial']==y['initial'] and x['physical_ticks_after_rollback']==y['physical_ticks_after_rollback']==6
        assert all(j['repeat_exact'] for j in x['branches']+y['branches'])
        for z,w in list(zip(x['ordinary'],y['ordinary']))+[(j['branch'],k['branch']) for j,k in zip(x['branches'],y['branches'])]:
            n=sum(f['actual_final_zonal_count'] for f in z['frames'])
            assert n==sum(f['actual_final_zonal_count'] for f in w['frames'])
            assert w['observed_mesh_winner_count']==n
            assert z['observed_mesh_winner_count']==0 and not z['collect_telemetry'] and not w['collect_telemetry']
            totals['positions']+=1;totals['ordinary_or_replayed_physical_ticks']+=len(z['frames'])
            totals['actual_winners']+=n;totals['main_count_sum']+=z['observed_mesh_winner_count'];totals['candidate_count_sum']+=w['observed_mesh_winner_count']
            totals['main_wrong']+=z['observed_mesh_winner_count']!=n;totals['candidate_wrong']+=w['observed_mesh_winner_count']!=n
            totals['eventful']+=w['eventful']
    return {'comparison':dict(totals),'allowed_changes':{'/'.join(k):n for k,n in sorted(differences.items())}}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare',nargs=2,metavar=('BASELINE_JSON','CANDIDATE_JSON'))
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.compare:
        from pathlib import Path
        print(json.dumps(compare_receipts(*(json.loads(Path(p).read_text()) for p in args.compare)),sort_keys=True))
    else:
        print(json.dumps({'torch':torch.__version__,'experiments':[experiment(s,ch,r)
            for s in (19,73) for ch in (False,True) for r in (False,True)]},
            sort_keys=True,allow_nan=False))
