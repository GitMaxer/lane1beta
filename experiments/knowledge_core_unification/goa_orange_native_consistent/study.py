"""N8 ordinary learner comparison using existing public 'consistent' mode.

No new source, training rule, decoder, threshold, GOA or HKB. Fixed original
A→B schedule and independent owners. Native and consistent both use the same
public teacher API and the corresponding native free preparation route.
"""
from pathlib import Path
import json,tempfile
import torch
from experiments.knowledge_core_unification.goa_orange_native_positive import positive as n4
from experiments.knowledge_core_unification.goa_orange_native_discriminative import study as n6
from experiments.knowledge_core_unification.goa_orange_native_ca3 import diagnostic as n7
from experiments.knowledge_core_unification.decoupled_hdc_zap.native import Trace,scoped_native_readout
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ziwago.app.data import TokenizedDialogPair

SOURCE='66a5ea80bb6f4e7f0225464f8af1554825a9c367'
N7_SOURCE='2d7a5bd5f18742c4cdf27433ad2c65b0441d6284'
SEEDS=(13411,13413,13417)
MODES=('native','consistent')


def train(owner,key,mapping,wave,stage,mode):
    start=int(owner.chemistry.tick);trace=Trace.empty();teacher=n4.baseline.target(key,mapping);pair=TokenizedDialogPair('decoupled-hdc-source',list(key),[teacher]);assert mode in owner.QUERY_PREPARATION_MODES
    with n7.observed_admission(owner)as(clean,imprints),n7.observed_prep(owner)as prep:
        with scoped_native_readout(owner,None,trace,enabled=False,disposable=True):
            stats=owner.train_wave_with_neuromodulator_reward([pair],wave_idx=wave,training_modules=('spiking','dendritic','hippocampus'),query_preparation_mode=mode,mesh_recovery_extra_windows=0)
    n4.baseline._check_trace(trace);ticks=int(owner.chemistry.tick)-start;assert ticks>0
    for p in imprints:
        # Observe actual route chosen for prep versus writer input. The writer
        # normalizes its memory_query, so comparison is to exact normalized prep.
        t=torch.as_tensor(prep[-1]['prep_values'],dtype=torch.float32)
        p['normalized_preparatory_exact']=p['query_sha']==n4.digest(torch.nn.functional.normalize(t,p=2,dim=0))
    return dict(wave=wave,stage=stage,key=key,expected=teacher,mode=mode,ticks=ticks,updates=int(stats.get('spiking_token_updates',0)),dendritic_updates=int(stats.get('readout_token_updates',0)),hippocampal_episodes=int(stats.get('hippocampal_episodes_trained',0)),physiology_blocked_pairs=int(stats.get('physiology_blocked_pairs',0)),physical=trace.physical,
                ca3_history=trace.ca3,queries=trace.queries,readout=trace.readout,cleanup=clean,imprints=imprints,prep=prep,bank_after=n7.bank_state(owner.dendritic_plateau_readout))


def read(owner,key,mapping,mode):
    r=n7.read(owner,key,mode,mapping);r['held']=key in n6.HELD
    return r


def evaluate_stage(owner,keys,mapping,mode,*,probe=False):
    before=capture_native_checkpoint(owner);rng=n4.n2._pin_rng();weight=n4.fixture.weight_sha(owner);bank=n7.bank_state(owner.dendritic_plateau_readout)
    rr=[read(owner,k,mapping,mode) for k in keys];ticks=sum(r['ticks']for r in rr);cross=[]
    if probe:
        # Frozen opposite-mode read-only comparator, only first original seen
        # prompt. No HELD evaluation or training selection in this contrast.
        other='consistent'if mode=='native'else 'native';cross=[read(owner,n4.baseline.A_TRAIN[0],mapping,other)];ticks+=cross[0]['ticks']
    assert capture_native_checkpoint(owner)==before and n4.n2._pin_rng()==rng and n4.fixture.weight_sha(owner)==weight and n7.bank_state(owner.dendritic_plateau_readout)==bank
    return dict(rows=rr,cross_seen=cross,bank=bank,weight=weight),ticks


def run_owner(seed,mode,root):
    owner=n4.setup(seed,root);mapping=n4.mapping_for(seed);ticks=0;training=[];stages={}
    try:
        initial=capture_native_checkpoint(owner);initial_w=n4.fixture.weight_sha(owner)
        stages['cold'],t=evaluate_stage(owner,n6.A_KEYS,mapping,mode);ticks+=t
        for wave,stage,key in n6.schedule(seed):
            x=train(owner,key,mapping,wave,stage,mode);ticks+=x['ticks'];training.append(x)
            if wave in (2,6,10):
                tag={2:'fit2',6:'A',10:'B'}[wave];keys={2:n4.baseline.A_TRAIN,6:n6.A_KEYS,10:n6.ALL_KEYS}[wave]
                stages[tag],t=evaluate_stage(owner,keys,mapping,mode,probe=True);ticks+=t
        gate=n6.stock_gate(stages['A']['rows'],stages['B']['rows'])
        return dict(seed=seed,mode=mode,mapping=mapping,initial_parent=initial.state['runtime_sha256'],initial_weight=initial_w,final_weight=n4.fixture.weight_sha(owner),training=training,stages=stages,gate=gate,physical_ticks=ticks)
    finally:owner.close()


def run(seed,mode):
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory()as td:r=run_owner(seed,mode,n4._root(td))
    return dict(source=SOURCE,n7_source=N7_SOURCE,rows=[r],physical_ticks=r['physical_ticks'])


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--mode',choices=MODES,required=True);a=p.parse_args();print(json.dumps(run(a.seed,a.mode),allow_nan=False))
